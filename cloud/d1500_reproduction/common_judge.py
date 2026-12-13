"""Optional current-Gemini comparison of old answers; D1500 votes stay primary."""
import json
from pathlib import Path
import statistics

from cloud.d1500_reproduction.judge_audit import D1000_ARCHIVE, RUN_ID, digest, rows, sha
from cloud.d1500_reproduction.judge_checkpoint import write
from cloud.d1500_reproduction.kelly_runtime import MODELS, PROTOCOL as RUNTIME_PROTOCOL
from cloud.d1500_reproduction.kelly_runtime import Validators
from cloud.d1000 import judge_recovery as jr
from eval.semantic_judge import paired_bootstrap

PROTOCOL = 'd1000-d1500-current-kelly-gemini-matched/1'


def plan(old, new_candidates, assigned, conditions=('sft', 'sft-rag')):
    """Never reissue a historically unknown request, even under a new namespace."""
    cohort = {meta['qid'] for task, meta in new_candidates if assigned[task['evaluation_id']] == 'gemini'}
    if len(cohort) != 38:
        raise RuntimeError('Current-Gemini question cohort differs')
    root = old['root']
    inputs = {str(path.relative_to(root)): sha(path) for path in
        [root / 'evaluation' / n for n in ('gold.jsonl', 'chunks.jsonl', 'contexts.jsonl', 'tasks.jsonl')]
        + [root / 'runs/ministral3b' / (label + '-responses.jsonl') for label in ('base', 'sft')]}
    pairs, excluded = [], []
    for task, meta in old['candidates']:
        if meta['qid'] not in cohort or meta['condition'] not in conditions:
            continue
        if task['evaluation_id'] in old['quarantined']:
            excluded.append({'qid': meta['qid'], 'condition': meta['condition'],
                             'historical_evaluation_id': task['evaluation_id'], 'reason': 'HISTORICAL_UNKNOWN_QUARANTINED'})
            continue
        identity = {'protocol': PROTOCOL, 'run_id': RUN_ID, 'historical_archive_sha256': D1000_ARCHIVE,
                    'historical_adapter_sha256': old['adapter_sha256'], 'foundation_model': old['model_id'],
                    'input_hashes': inputs, 'original_task_sha256': digest(task),
                    'judge_model': MODELS['gemini'], 'qid': meta['qid'], 'condition': meta['condition']}
        bound = {**task, 'evaluation_id': digest(identity)[:24]}
        pairs.append((bound, {**meta, 'identity': identity, 'historical_evaluation_id': task['evaluation_id'],
                             'input_sha256': digest(bound)}))
    if len({t['evaluation_id'] for t, _ in pairs}) != len(pairs):
        raise RuntimeError('Duplicate common-judge task')
    if any(t['evaluation_id'] in assigned for t, _ in pairs):
        raise RuntimeError('Common comparison collides with D1500 primary namespace')
    return pairs, {'protocol': PROTOCOL, 'conditions': list(conditions), 'cohort_question_ids': sorted(cohort),
                   'eligible_old_responses': len(pairs), 'excluded_historical_unknowns': excluded,
                   'new_D1500_judge_requests': 0, 'provider': 'gemini', 'model': MODELS['gemini']}


def run(runtime, old, new_candidates, assigned, new_votes, conditions=('sft', 'sft-rag')):
    """New old-answer requests only; shares the original total spending journal."""
    candidates, control = plan(old, new_candidates, assigned, conditions)
    # Forecast from actual current Gemini usage, with three-attempt margin.
    # This planning gate does not replace each request's hard reservation cap.
    import time
    from datetime import datetime, timezone
    from decimal import Decimal
    primary_ids=set(assigned)
    samples=[e for e in runtime.latest().values() if e['provider']=='gemini'
             and e['evaluation_id'] in primary_ids and e['status']=='success']
    if not samples:
        raise RuntimeError('Measured common-judge usage forecast unavailable')
    mean=sum(Decimal(e['cost_usd']) for e in samples)/len(samples)
    projected=runtime.exposure()+mean*len(candidates)*3
    deadline=datetime(2026,11,12,23,50,tzinfo=timezone.utc).timestamp()
    durations=[]
    for event in samples:
        history=[e for e in runtime.events if e['request_id']==event['request_id']]
        durations.append(max(e['time_epoch'] for e in history)-min(e['time_epoch'] for e in history))
    seconds_per_record=max(60,statistics.median(durations))*2
    control['planning_gate']={'forecast_total_usd_with_3x_margin':str(projected),
        'estimated_seconds_with_2x_latency_margin':seconds_per_record*len(candidates),
        'forecast_not_invoice':True}
    if projected>runtime.cap or time.time()+seconds_per_record*len(candidates)>deadline:
        control['status']='SKIPPED_RESOURCE_FORECAST'
        write(runtime.folder/'results/common_Gemini_comparison.json',control)
        return control
    with runtime.lock:
        write(runtime.folder / 'common_plan.json', {**control, 'records': [
            {'task': task, 'metadata': meta} for task, meta in candidates]})
        receipt = runtime.checkpoint('matched_common_Gemini_plan')
        if receipt.get('private') is not True or receipt.get('readback_verified') is not True:
            raise RuntimeError('Common-judge intent plan not privately saved')
    successful, failures = {}, []
    for task, meta in candidates:
        try:
            record = runtime.complete('gemini', task)
            # Complete() revalidates successful paid caches; no duplicate calls.
            successful[(meta['condition'], meta['qid'])] = record['answer']
        except RuntimeError as error:
            failures.append({'evaluation_id': task['evaluation_id'], 'qid': meta['qid'],
                             'condition': meta['condition'], 'error_type': type(error).__name__})
            if runtime.blocked or 'HTTP' in str(error) or 'transport' in str(error) or 'spending cap' in str(error):
                break
    # Independent readback-side validation of saved raw replies, not trust in
    # the worker's in-memory selected score or a historical judgement.
    successful = {}
    task_lookup = {task['evaluation_id']: (task, meta) for task, meta in candidates}
    for event in runtime.latest().values():
        if event['status'] != 'success' or event['evaluation_id'] not in task_lookup:
            continue
        task, meta = task_lookup[event['evaluation_id']]
        if event['provider'] != 'gemini' or event['model'] != MODELS['gemini'] or event['input_sha256'] != digest(task):
            raise RuntimeError('Common-judge saved identity differs')
        expected_identity = digest({'protocol': RUNTIME_PROTOCOL, 'provider': 'gemini',
                                    'model': MODELS['gemini'], 'task': task})
        if event['identity'] != expected_identity or event['request_id'] != digest({'identity': expected_identity, 'attempt': event['attempt']}):
            raise RuntimeError('Common-judge request identity differs')
        canonical = jr.validate(event['raw'], task, Validators)
        if canonical != event['answer']:
            raise RuntimeError('Common-judge saved raw/canonical values differ')
        key = (meta['condition'], meta['qid'])
        if key in successful:
            raise RuntimeError('Duplicate accepted common-judge primary')
        successful[key] = canonical
    current = {}
    for task, meta in new_candidates:
        if task['evaluation_id'] in new_votes['gemini']:
            current[(meta['condition'], meta['qid'])] = new_votes['gemini'][task['evaluation_id']]
    comparisons = []
    for condition in conditions:
        scoped = {meta['qid'] for _, meta in candidates if meta['condition'] == condition}
        matched = sorted(q for q in scoped if (condition, q) in successful and (condition, q) in current)
        fields = {}
        for field in ('correctness', 'evidence_support'):
            complete = [(q, successful[(condition, q)][field], current[(condition, q)][field])
                        for q in matched if successful[(condition, q)][field] is not None
                        and current[(condition, q)][field] is not None]
            interval = paired_bootstrap(complete, seed=20261112, iterations=4000)
            fields[field] = {'paired_scored_questions': len(complete),
                'D1000': statistics.mean(v for _, v, _ in complete) if complete else None,
                'D1500': statistics.mean(v for _, _, v in complete) if complete else None,
                'change_pp': interval['difference']*100 if interval['difference'] is not None else None,
                'ci_low_pp': interval['ci_low']*100 if interval['ci_low'] is not None else None,
                'ci_high_pp': interval['ci_high']*100 if interval['ci_high'] is not None else None}
        comparisons.append({'condition': condition, 'cohort_questions': len(scoped),
                            'both_validated_questions': len(matched), 'matched_question_ids': matched,
                            'metrics': fields})
    report = {**control, 'schema': 'd1500-common-Gemini-comparison/1',
              'old_responses_newly_validated': len(successful), 'failed_or_unavailable': len(candidates)-len(successful),
              'failures': failures, 'comparisons': comparisons,
              'cost_or_reservations_usd_conservative': str(runtime.exposure()),
              'exact_Kelly_invoice_cost_verified': False,
              'limitations': ['Same current Kelly Gemini identifier/gateway and rubric, but immutable weights unrecorded.',
                              'Fixed matched cohort and exclusions are explicit; intervals use jointly scored questions only.',
                              'No D1500 response receives a second judge call.',
                              'Historical unknown requests are excluded, not reset or retried.',
                              'Source count and generator/source composition remain confounded.']}
    with runtime.lock:
        write(runtime.folder / 'results/common_Gemini_comparison.json', report)
        if not runtime.blocked:
            receipt = runtime.checkpoint('matched_common_Gemini_results')
            if receipt.get('private') is not True or receipt.get('readback_verified') is not True:
                raise RuntimeError('Common-judge results not privately saved')
    return report
