"""Original calibrated judge transport; errors never become zero-valued votes."""
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import sys
import threading
from cloud.d1000 import judge_recovery as jr, judging
from eval import semantic_judge as sj
from research_lab.backend import fingerprint, private_path

MODELS = {'groq': 'openai/gpt-oss-120b', 'gemini': 'gemini-3.5-flash-lite'}
LOCK = threading.Lock()
_LIVE_RECOVERY = None


def attach_recovery(recovery):
    """Called inside an already preflighted private VM, never by a UI checkbox."""
    from cloud.single_judge_fast.engine import writer_guard
    writer_guard(recovery)
    import asyncio
    from cloud.single_judge_fast.lifecycle import provider_threads
    try:tasks=asyncio.all_tasks()
    except RuntimeError:tasks=[]
    if provider_threads() or any(t.get_name() in ('fast-groq','fast-gemini') and not t.done() for t in tasks):
        raise RuntimeError('Drain all existing evaluation workers before demo handoff')
    if (getattr(recovery,'presentation_continuation_entered',False)
            and not getattr(recovery,'presentation_continuation_finished',False)):
        raise RuntimeError('Existing continuation has not drained')
    global _LIVE_RECOVERY
    _LIVE_RECOVERY = recovery


def task_for(record, reference=None):
    ref = reference or {}
    if reference is not None and (type(ref.get('answerable')) is not bool or
            type(ref.get('reference_complete')) is not bool or not isinstance(ref.get('evidence'),list)):
        raise ValueError('Reference answerability/completeness/evidence must be explicit')
    evidence = [{'text': c['text'], 'id': c.get('id', str(i)), 'meta':c.get('meta',{})}
                for i, c in enumerate(record['retrieved_evidence'])]
    # Missing gold is intentionally NOT guessed from the student's own answer.
    return {'evaluation_id': fingerprint({'prediction': record['prediction_id'], 'rubric': sj.VERSION})[:24],
            'question': record['question'], 'model_answer': record['answer'],
            'gold_answerable': ref.get('answerable', True),
            'reference_answer': ref.get('answer', ''), 'key_facts': ref.get('key_facts', []),
            'must_not_assert': ref.get('must_not_assert', ''),
            'reference_evidence': ref.get('evidence', []),
            'reference_complete': bool(ref.get('reference_complete', False)),
            'student_evidence': evidence, 'student_evidence_available': bool(evidence),
            'citations': [c['citation'] for c in record['citations']],
            'deterministic_abstention': record['refused'],
            'output_complete': record['output_complete']}


def validate_raw(raw, task):
    import jsonschema
    class Validators:
        @staticmethod
        def parse_json_content(text):
            return json.loads(text, object_pairs_hook=sj._unique_pairs,
                              parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite')))
        @staticmethod
        def validate_answer(value, schema):
            jsonschema.validate(value, schema)
    return jr.validate(raw, task, Validators)


class OriginalDriver:
    """Use only a privately restored transport + real inherited quota ledger.

    This does not download a checkpoint or manufacture fresh quota capacity.
    Production runtime ownership must be granted by a private session receipt.
    """
    def __init__(self, root, provider):
        self.root = private_path(root)
        self.provider = provider

    def __call__(self, task):
        root, provider = self.root, self.provider
        recovery = _LIVE_RECOVERY
        if recovery is None or Path(recovery.evaluation.ROOT).resolve()!=root:
            raise RuntimeError('Attach a live preflighted recovery with its real writer lease')
        from cloud.single_judge_fast.engine import writer_guard
        from cloud.single_judge_fast.protocol import unknown_ids
        from cloud.single_judge_fast.lifecycle import provider_threads
        writer_guard(recovery)
        if provider_threads():raise RuntimeError('An evaluation worker is still active')
        original_tasks=judging.tasks(root)
        protected=set().union(*(unknown_ids(root,original_tasks,p) for p in MODELS))
        if any(t['evaluation_id'] in protected and t['question']==task['question']
               and t['model_answer']==task['model_answer'] for t,_ in original_tasks):
            raise RuntimeError('Protected response cannot be reassigned through the demo')
        calibration = json.loads((root/'judging'/f'{provider}-calibration-v2.json').read_text())
        jr.verify_calibration(calibration)
        providers, runtime = judging.provider_runtime(root)
        from cloud.single_judge_fast.quotas import install
        install(providers)
        if not (runtime/'provider_usage'/f'{provider}.json').is_file():
            raise RuntimeError('Inherited provider quota ledger required')
        values = {k: os.environ.get(k, '') for k in ('GROQ_API_KEY', 'GEMINI_API_KEY')}
        if not values[provider.upper()+'_API_KEY']:
            raise RuntimeError('Approved server-side secret missing')
        providers.verify_receipt(runtime, provider, MODELS[provider])
        # complete() journals before send, retains reservations, recovers exact raw
        # replies, blocks unknowns and bounds known-invalid retries at three.
        with LOCK:
            writer_guard(recovery)
            try:
                result=jr.complete(values, provider, MODELS[provider], task, runtime, providers,
                    transport=lambda v,p,b: jr.observed_transport(v,p,b,runtime,providers))
            finally:
                # Retain quota reservations and failure/unknown histories too.
                recovery.evaluation.checkpoint(recovery.state)
                if not recovery.state['last_persistence']['readback_verified']:
                    raise RuntimeError('Private checkpoint readback failed')
            return result


def evaluate_answer(record, provider='groq', *, reference=None, permission=None, driver=None):
    result = {'status': 'evaluation_failed', 'verdict': 'Evaluation failed',
              'correctness': None, 'citation_support': None, 'refusal_appropriateness': None,
              'provider': provider, 'judge_model': MODELS.get(provider), 'rubric_version': sj.VERSION,
              'prediction_id': record.get('prediction_id'),
              'timestamp': datetime.now(timezone.utc).isoformat(), 'error': None}
    if record.get('error') or not record.get('answer'):
        return {**result, 'error': 'No valid prediction selected'}
    result['citation_resolution'] = (sum(c['resolves'] for c in record['citations']) / len(record['citations'])
                                     if record['citations'] else None)
    result['parse_validity'] = record.get('inherited_parse_valid')
    result['parse_definition'] = 'Inherited citation/refusal recognition; not JSON compliance'
    result['correctness_basis'] = 'gold_reference' if reference else 'not_assessable_without_gold'
    fields = set(sj.TASK_FIELDS)
    if provider not in MODELS or not sj.permission_allows(permission or {}, provider, fields, 'research_demo_judging'):
        return {**result, 'status': 'blocked', 'error': 'Field- and purpose-specific external processing permission required'}
    if driver is None and not os.environ.get('POLICY_QA_JUDGE_ROOT'):
        return {**result, 'status':'blocked', 'error':'No attached private judge runtime configured'}
    try:
        import re
        if re.search(r'(?i)\b(qwen|ministral|smollm|deepseek|llama|gemma)[\d.-]*\b',record['answer']):
            raise ValueError('Possible student self-identification needs audited blinding')
        task = task_for(record, reference)
        value = (driver or OriginalDriver(os.environ['POLICY_QA_JUDGE_ROOT'], provider))(task)
        answer = value['answer']
        # Driver returns original canonical judgement; revalidate again on load.
        citations = answer['citation_assessments']
        canonical = {k: v for k,v in answer.items() if k != 'citation_assessments'}
        sj.validate(json.dumps(canonical), task)
        expected = task['citations'] if task['student_evidence_available'] else []
        if sorted(c['citation'] for c in citations) != sorted(expected):
            raise ValueError('Citation occurrence mismatch')
        evidence = '\n'.join(c['text'] for c in task['student_evidence'])
        for c in citations:
            if (not c['answer_span'].strip() or c['answer_span'] not in task['model_answer']
                    or c['evidence_span'] not in evidence or type(c['support']) not in (int,float,type(None))
                    or c['support'] not in (0,.5,1,None)
                    or c['support'] in (.5,1) and not c['evidence_span'].strip()):
                raise ValueError('Invalid citation support grounding')
            if c['support'] in (.5,1):
                matched=[e for e in record['retrieved_evidence']
                         if judging.core.rag.verify_citations(c['citation'],[e])['n_supported']]
                if not any(c['evidence_span'] in e['text'] for e in matched):
                    raise ValueError('Positive support span must come from the cited source')
        score = answer['correctness'] if reference else None
        support = [c['support'] for c in citations if c['support'] is not None]
        result.update(status='validated', correctness=score,
                      verdict={1:'Correct',.5:'Partially correct',0:'Incorrect',None:'Not assessable'}[score],
                      citation_support=sum(support)/len(support) if support else None,
                      explanation=answer['reason'], structured_judge_valid=True,
                      refusal_appropriateness=answer['abstention_category'] if reference else None,
                      needs_human_review=answer['needs_human_review'])
        result['judgement'] = answer  # private canonical record, never a public aggregate
    except Exception as exc:
        result.update(error=type(exc).__name__, explanation='No score accepted; check private journal. Unknown outcomes must not be replayed.')
        from research_lab.reliability import category
        result['error_category']=category(str(exc))
        code=getattr(getattr(exc,'response',None),'status_code',None)
        result['http_status']=code if type(code) is int and 100<=code<=599 else None
    return result
