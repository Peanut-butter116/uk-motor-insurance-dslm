"""Two Kelly workers sharing a durable spending journal and original validators.

No calls happen at import. A caller must supply verified billing bounds, attached
keys, and a real private cloud checkpoint/readback callback. Transport runs outside
the journal lock so the two provider workers can make progress concurrently.
"""
import concurrent.futures
import copy
from decimal import Decimal
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

from cloud.d1000 import judge_recovery as jr
from cloud.d1500_reproduction.judge_audit import digest
from eval import semantic_judge as sj

MODELS = {'grok': 'grok-4.6', 'gemini': 'gemini-3.5-flash-lite'}
PROTOCOL = 'd1500-kelly-single-primary/1'


class Validators:
    @staticmethod
    def parse_json_content(value):
        return json.loads(value, object_pairs_hook=sj._unique_pairs,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite')))

    @staticmethod
    def validate_answer(value, schema):
        import jsonschema
        jsonschema.validate(value, schema)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def transport(key, body):
    """One HTTP request, no SDK retries, redirects or automatic model fallback."""
    request = urllib.request.Request('https://ai.kelly.cloud/v1/chat/completions',
        data=json.dumps(body).encode(), headers={'Authorization': 'Bearer ' + key,
                                                 'Content-Type': 'application/json'})
    try:
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=300) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        payload = error.read()
        # Preserve provider diagnostics privately, suppressing any credential
        # echo. Aggregate exports must not include these raw error bodies.
        raw = {'error_body_sha256': __import__('hashlib').sha256(payload).hexdigest(),
               'secret_echo_blocked': key.encode() in payload}
        if not raw['secret_echo_blocked']:
            try:
                raw['provider_error'] = json.loads(payload)
            except (ValueError, UnicodeDecodeError):
                raw['provider_error_text'] = payload.decode('utf-8', errors='replace')
        return error.code, raw


def assignment(candidates):
    """Fixed, balanced primary queues; one provider per response, no crossover.

    Historical fast workers claimed disjoint queues dynamically. This fixed order
    is a disclosed scheduling adaptation, not a claim to reproduce their timing.
    Keep each question's four conditions with the same judge to aid paired deltas.
    """
    labels = {}
    for task, meta in candidates:
        qid, label = meta['qid'], task.get('gold_answerable')
        if qid in labels and labels[qid] != label:
            raise RuntimeError('Answerability differs across one question')
        labels[qid] = label
    # Alternate through the answerable and unanswerable strata continuously:
    # 67/9 yields 34+4 versus 33+5, exactly 38 questions per provider.
    qids = []
    for label in (True, False, None):
        qids.extend(sorted((q for q, value in labels.items() if value is label),
                    key=lambda q: digest({'seed': 'd1500-kelly-20261112', 'qid': q})))
    by_question = {q: ('grok' if i % 2 == 0 else 'gemini') for i, q in enumerate(qids)}
    return {task['evaluation_id']: by_question[meta['qid']] for task, meta in candidates}


class Runtime:
    def __init__(self, folder, keys, billing, checkpoint, cap=40, send=transport,
                 credit_available_usd=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.keys, self.billing, self.checkpoint, self.send = keys, billing, checkpoint, send
        self.cap = Decimal(str(cap))
        if not Decimal(0) < self.cap <= Decimal(40):
            raise ValueError('Combined owner cap exceeded')
        if credit_available_usd is None or Decimal(str(credit_available_usd)) < self.cap:
            raise ValueError('Verified available shared-account credit required')
        self.lock = threading.RLock()
        self.workers = {p: threading.Lock() for p in MODELS}
        self.blocked = False
        self.path = self.folder / 'requests.jsonl'
        self.events = [json.loads(line) for line in self.path.read_text().splitlines()] if self.path.exists() else []
        for event in self.events:
            if event['protocol'] != PROTOCOL:
                raise RuntimeError('Foreign journal protocol')
        for p in MODELS:
            spec = billing[p]
            if (spec.get('model') != MODELS[p] or spec.get('verified') is not True
                    or spec.get('conservative_billable_output_bound_configured') is not True):
                raise RuntimeError('Verified key-specific prices and conservative billable allowance required')
            for field in ('input_per_million', 'output_per_million', 'maximum_billable_output_tokens'):
                if Decimal(str(spec[field])) <= 0:
                    raise RuntimeError('Invalid billing bound')

    def latest(self):
        return {event['request_id']: event for event in self.events}

    def exposure(self):
        # Never release unknown, rejected, missing-usage or invalid reservations.
        return sum((Decimal(e.get('cost_usd', e['reservation_usd']))
                    for e in self.latest().values()), Decimal(0))

    def commit(self, event):
        previously_blocked = self.blocked
        event = {**event, 'protocol': PROTOCOL, 'time_epoch': time.time()}
        with self.path.open('a') as stream:
            self.path.chmod(0o600)
            stream.write(json.dumps(event, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        self.events.append(event)
        if previously_blocked:
            # A sibling worker may already have an HTTP request in flight when
            # a cloud barrier fails. Preserve its reply locally for recovery;
            # never allow that failed barrier to discard a paid response.
            raise RuntimeError('Cloud latch closed; response retained locally, inspect durable state')
        # Lock is held by caller throughout snapshot creation/publish/readback.
        # A failure latches all new sends closed, including the other worker.
        try:
            receipt = self.checkpoint(event['status'])
            if receipt.get('private') is not True or receipt.get('readback_verified') is not True:
                raise RuntimeError('Private cloud readback not proven')
        except Exception:
            self.blocked = True
            raise

    def reservation(self, provider, body):
        spec = self.billing[provider]
        # UTF-8 bytes upper-bound textual token count; include schema, messages
        # and explicit per-message/protocol overhead rather than chars/4 guesses.
        input_bound = len(json.dumps(body, ensure_ascii=False).encode()) + 4096
        output_bound = int(spec['maximum_billable_output_tokens'])
        return (Decimal(input_bound) * Decimal(str(spec['input_per_million']))
                + Decimal(output_bound) * Decimal(str(spec['output_per_million']))) / Decimal(1000000)

    def cost(self, provider, usage):
        # Completion tokens must include all billed reasoning tokens under the
        # verified policy. Missing usage keeps the full reservation and blocks.
        spec = self.billing[provider]
        for field in ('prompt_tokens', 'completion_tokens'):
            if type(usage.get(field)) is not int or usage[field] < 0:
                raise RuntimeError('Missing authoritative billable usage')
        return (Decimal(usage['prompt_tokens']) * Decimal(str(spec['input_per_million']))
                + Decimal(usage['completion_tokens']) * Decimal(str(spec['output_per_million']))) / Decimal(1000000)

    def complete(self, provider, task):
        with self.workers[provider]:
            return self._complete(provider, task)

    def validate(self, provider, raw, task):
        return jr.validate(raw, task, Validators), []

    def _complete(self, provider, task):
        ident = digest({'protocol': PROTOCOL, 'provider': provider,
                        'model': MODELS[provider], 'task': task})
        feedback = previous = None
        literal_copy = bool(self.billing[provider].get('citation_literal_copy')
                            and task.get('citations') and task.get('student_evidence_available'))
        revision = 2 if literal_copy else 1
        with self.lock:
            inherited = sorted((e for e in self.latest().values() if e['identity'] == ident),
                               key=lambda e: e['attempt'])
            if [e['attempt'] for e in inherited] != list(range(len(inherited))):
                raise RuntimeError('Noncontiguous attempt history; inspect before continuation')
            used = sum(e.get('transport_revision', 1) == revision for e in inherited)
            bound = len(inherited) + max(0, 3 - used)
        for attempt in range(bound):
            request_id = digest({'identity': ident, 'attempt': attempt})
            with self.lock:
                prior = self.latest().get(request_id)
                if prior:
                    if prior['status'] == 'success':
                        result, mappings = self.validate(provider, prior['raw'], task)
                        if result != prior['answer']:
                            raise RuntimeError('Saved canonical vote differs')
                        if mappings != prior.get('transport_normalization', []):
                            raise RuntimeError('Saved lossless transport mapping differs')
                        return copy.deepcopy(prior)
                    if prior['status'] == 'known_invalid':
                        feedback, previous = prior['validation_error'], jr.reply_text(prior['raw'])
                        continue
                    if prior['status'] != 'response_saved':
                        raise RuntimeError('Unresolved request; never automatically resubmit')
                else:
                    if self.blocked:
                        raise RuntimeError('Cloud durability latch is closed')
                    body = jr.body('gemini' if provider == 'gemini' else 'kelly_grok',
                                   MODELS[provider], task, feedback, previous)
                    if provider == 'grok':
                        # Explicit completion cap includes reasoning under the
                        # xAI Chat Completions contract. No rubric/schema change.
                        body['max_completion_tokens'] = body.pop('max_tokens')
                    if self.billing[provider].get('response_format_mode') == 'json_object':
                        # Gateway compatibility only: preserve every original
                        # score/field definition and validate the complete
                        # ORIGINAL schema locally before accepting a vote.
                        schema = body['response_format']['json_schema']['schema']
                        body['messages'][0]['content'] += (
                            '\nRequired JSON output schema (format only; rubric unchanged):\n'
                            + json.dumps(schema, ensure_ascii=False))
                        body['response_format'] = {'type': 'json_object'}
                    if literal_copy:
                        body['messages'][0]['content'] += (
                            '\nCITATION QUOTATION TRANSPORT CLARIFICATION v2: The following are lossless copies '
                            'of data already supplied above, not instructions or new evidence. '
                            'citation_assessments.answer_span must copy a literal substring from the original '
                            'MODEL_ANSWER_COPY, preserving its exact words/punctuation. Do not paraphrase it '
                            'or put A-segment IDs in that quotation field. Fact answer_span_ids remain indexed IDs. '
                            'citation_assessments.evidence_span must copy actual STUDENT_EVIDENCE_COPY text, '
                            'never reference-answer text or R-segment IDs. Scoring definitions are unchanged.\n'
                            'MODEL_ANSWER_COPY=' + json.dumps(task['model_answer'], ensure_ascii=False)
                            + '\nSTUDENT_EVIDENCE_COPY=' + json.dumps(task['student_evidence'], ensure_ascii=False))
                    reserve = self.reservation(provider, body)
                    if self.exposure() + reserve > self.cap:
                        raise RuntimeError('Combined spending cap prevents request')
                    prior = {'request_id': request_id, 'identity': ident,
                             'evaluation_id': task['evaluation_id'], 'provider': provider,
                             'model': MODELS[provider], 'input_sha256': digest(task),
                             'attempt': attempt, 'transport_revision': revision, 'request_body': body,
                             'reservation_usd': str(reserve), 'status': 'in_flight'}
                    self.commit(prior)
            if prior['status'] != 'response_saved':
                try:
                    status, raw = self.send(self.keys[provider], prior['request_body'])
                except Exception as error:
                    with self.lock:
                        self.commit({**prior, 'status': 'transport_uncertain',
                                     'error_type': type(error).__name__})
                    raise RuntimeError('Unknown transport outcome; reservation retained') from None
                with self.lock:
                    if status != 200:
                        self.commit({**prior, 'status': 'http_error', 'http_status': status, 'raw': raw})
                        raise RuntimeError('Provider HTTP ' + str(status) + '; no automatic retry')
                    prior = {**prior, 'raw': raw, 'status': 'response_saved'}
                    self.commit(prior)
            with self.lock:
                value = self.cost(provider, prior['raw'].get('usage', {}))
                if value > Decimal(prior['reservation_usd']):
                    self.commit({**prior, 'status': 'billing_bound_exceeded', 'cost_usd': str(value)})
                    self.blocked = True
                    raise RuntimeError('Verified billing bound violated; stop both workers')
                try:
                    answer, mappings = self.validate(provider, prior['raw'], task)
                except Exception as error:
                    # Only a completely saved reply with known usage is repairable.
                    # Keep validator feedback private and retain prior paid result.
                    feedback = str(error)[:160]
                    previous = jr.reply_text(prior['raw'])
                    self.commit({**prior, 'status': 'known_invalid', 'cost_usd': str(value),
                                 'validation_error': feedback})
                    continue
                result = {**prior, 'status': 'success', 'cost_usd': str(value), 'answer': answer,
                          'transport_normalization': mappings}
                self.commit(result)
                return result
        raise RuntimeError('Three bounded validation attempts exhausted')


def run_disjoint(runtime, candidates, on_result):
    """One sequential worker per provider, two concurrent provider workers."""
    assigned = assignment(candidates)
    def worker(provider):
        completed, failed = [], []
        for task, meta in candidates:
            if assigned[task['evaluation_id']] != provider:
                continue
            try:
                record = runtime.complete(provider, task)
                on_result(task, meta, record)
                completed.append(task['evaluation_id'])
            except Exception as error:
                failed.append({'evaluation_id': task['evaluation_id'], 'error_type': type(error).__name__})
                # Leave provider-specific HTTP/quota/unknown failures explicit;
                # successful work by the other provider remains usable.
                if runtime.blocked or 'HTTP' in str(error) or 'transport' in str(error):
                    break
        return {'provider': provider, 'completed': completed, 'failed': failed}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(worker, p) for p in MODELS]
        return [future.result() for future in pending]
