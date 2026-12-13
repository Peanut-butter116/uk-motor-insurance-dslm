"""Frozen-response smoke, fixed single-primary batch and independent validation."""
import json
import os
from pathlib import Path

from cloud.d1000 import judge_recovery as jr
from cloud.d1500_reproduction.judge_audit import digest, sha
from cloud.d1500_reproduction.judge_checkpoint import write
from cloud.d1500_reproduction.kelly_runtime import MODELS, PROTOCOL, Validators, assignment, run_disjoint

METHODOLOGY = (
    'Original rubric, nine-anchor calibration, strict validators and metric definitions retained. '
    'Kelly xAI grok-4.6 replaces historical Groq openai/gpt-oss-120b; Gemini identifier '
    'gemini-3.5-flash-lite retained through a different gateway. Immutable judge weights '
    'unrecorded; judge equivalence and causal dataset-size effects are not established. '
    'Citation quotation transport v2 duplicates only the original answer and actual student evidence for exact copying; '
    'no raw reply or score is edited, and the original verbatim-span validators are unchanged. '
    'Historical dynamic disjoint claims adapted to fixed seed stratified by answerability, 38 questions per provider '
    'and all four conditions per question, one primary judgement per response. '
    'Missing/failed scores remain missing. Source count and generator composition are confounded.')


def persist(runtime, label):
    receipt = runtime.checkpoint(label)
    if receipt.get('private') is not True or receipt.get('readback_verified') is not True:
        runtime.blocked = True
        raise RuntimeError('Private checkpoint readback required')
    return receipt


def independently_validate(runtime, candidates, assigned):
    tasks = {task['evaluation_id']: task for task, _ in candidates}
    votes = {p: {} for p in MODELS}
    for event in runtime.latest().values():
        ident = event['evaluation_id']
        if ident not in tasks or event['status'] != 'success':
            continue
        task, provider = tasks[ident], event['provider']
        if assigned[ident] != provider or event['model'] != MODELS[provider]:
            raise RuntimeError('Saved paid vote has wrong primary judge')
        expected_identity = digest({'protocol': PROTOCOL, 'provider': provider,
                                    'model': MODELS[provider], 'task': task})
        if (event['identity'] != expected_identity
                or event['request_id'] != digest({'identity': expected_identity, 'attempt': event['attempt']})
                or event['request_body']['model'] != MODELS[provider]):
            raise RuntimeError('Saved request identity/body differs from bound task and judge')
        if event['input_sha256'] != digest(task) or ident in votes[provider]:
            raise RuntimeError('Saved paid vote has wrong input or duplicate identity')
        canonical = jr.validate(event['raw'], task, Validators)
        if canonical != event['answer']:
            raise RuntimeError('Canonical judgement differs from independently validated raw reply')
        votes[provider][ident] = {**canonical, 'provider': provider, 'model': MODELS[provider],
            'request_sha256': event['request_id'], 'input_sha256': digest(task),
            'usage': event['raw']['usage'], 'cost_usd_conservative': event['cost_usd']}
    return votes


def evaluate(root, runtime, candidates):
    root = Path(root)
    if len(candidates) != 304 or len({t['evaluation_id'] for t, _ in candidates}) != 304:
        raise RuntimeError('Exactly 304 frozen candidates required')
    for provider in MODELS:
        calibration = json.loads((runtime.folder / (provider + '-calibration.json')).read_text())
        if calibration['model'] != MODELS[provider]:
            raise RuntimeError('Calibration model changed')
        jr.verify_calibration(calibration)
    assigned = assignment(candidates)
    manifest = {'protocol': PROTOCOL, 'assignment': assigned, 'methodology': METHODOLOGY,
                'population_sha256': digest([t for t, _ in candidates])}
    assignment_path = runtime.folder / 'assignment.json'
    if assignment_path.exists():
        prior_manifest = json.loads(assignment_path.read_text())
        if any(prior_manifest[k] != manifest[k] for k in ('protocol', 'assignment', 'population_sha256')):
            raise RuntimeError('Prior assignment/population changed; no reassignment')
        if prior_manifest.get('methodology') != manifest['methodology']:
            write(runtime.folder / 'control_history' / ('assignment-' + digest(prior_manifest) + '.json'), prior_manifest)
            manifest['previous_control_sha256'] = digest(prior_manifest)
    for task, meta in candidates:
        if meta['input_sha256'] != digest(task):
            raise RuntimeError('Task input identity mismatch')
    hashes = candidates[0][1]['identity']['input_hashes']
    if any(sha(root / name) != expected for name, expected in hashes.items()):
        raise RuntimeError('Frozen input differs from verified preparation')
    with runtime.lock:
        write(assignment_path, manifest)
        write(runtime.folder / 'tasks.json', [{'task': t, 'metadata': m} for t, m in candidates])
        persist(runtime, 'frozen304_assignment_and_tasks')

    smoke = []
    smoke_failures = []
    for provider in MODELS:
        queue = [(t, m) for t, m in candidates if assigned[t['evaluation_id']] == provider]
        # Each provider sees one evidence-bearing answerable response and one
        # unanswerable response in its own queue, preserving its primary claim.
        def smoke_call(task):
            result = runtime.complete(provider, task)
            smoke.append({'provider': provider, 'evaluation_id': task['evaluation_id'],
                          'cost_usd': result['cost_usd'], 'usage': result['raw']['usage']})
        # A bounded failure on one record stays explicitly failed; it does not
        # silently become a zero or get reassigned to the other judge.
        smoke_call(next(t for t, _ in queue if not t['gold_answerable']))
        grounded = [(t, m) for t, m in queue if t['gold_answerable']
                    and t['student_evidence_available'] and t['citations']]
        passed_grounded = False
        for task, meta in grounded[:3]:
            try:
                smoke_call(task)
                passed_grounded = True
                break
            except RuntimeError as error:
                if 'Three bounded validation attempts exhausted' not in str(error):
                    raise
                smoke_failures.append({'provider': provider, 'evaluation_id': task['evaluation_id'],
                                       'status': 'KNOWN_INVALID_LIMIT_EXHAUSTED'})
        if not passed_grounded:
            raise RuntimeError('Stored citation-bearing smoke did not pass original validators')
    # These paid smoke votes are cached for batch reuse, never requested twice.
    exposure = runtime.exposure()
    projected = float(exposure)
    for provider in MODELS:
        examples = [r for r in smoke if r['provider'] == provider]
        mean_cost = sum(float(r['cost_usd']) for r in examples) / len(examples)
        remaining = sum(v == provider for v in assigned.values()) - len(examples)
        projected += remaining * mean_cost * 3  # bounded-attempt planning margin
    smoke_report = {'passed': True, 'representative_records': smoke,
                    'failed_records_preserved': smoke_failures,
                    'conservative_cost_or_reservations_usd': str(exposure),
                    'projected_total_with_3x_smoke_margin_usd': projected,
                    'combined_cap_usd': str(runtime.cap),
                    'forecast_is_estimate_actual_calls_reserve_separately': True}
    with runtime.lock:
        write(runtime.folder / 'smoke.json', smoke_report)
        persist(runtime, 'stored_response_smoke_and_budget_forecast')
    if projected > float(runtime.cap):
        raise RuntimeError('Measured smoke forecast exceeds owner cap; full batch blocked')

    def on_result(task, meta, record):
        with runtime.lock:
            # A single lock owns the merge, and each provider has its own
            # append-only vote journal. Caches remain independent evidence.
            path = runtime.folder / (record['provider'] + '-votes.jsonl')
            existing = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
            if any(r['evaluation_id'] == task['evaluation_id'] for r in existing):
                return
            row = {**record['answer'], 'provider': record['provider'], 'model': record['model'],
                   'metadata': meta, 'request_sha256': record['request_id'],
                   'input_sha256': record['input_sha256'], 'usage': record['raw']['usage'],
                   'cost_usd_conservative': record['cost_usd'], 'parse_validation_status': 'VALIDATED'}
            with path.open('a') as stream:
                path.chmod(0o600)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush(); os.fsync(stream.fileno())

    worker_results = run_disjoint(runtime, candidates, on_result)
    votes = independently_validate(runtime, candidates, assigned)
    statuses = []
    for task, meta in candidates:
        ident, provider = task['evaluation_id'], assigned[task['evaluation_id']]
        attempts = [e for e in runtime.latest().values() if e['evaluation_id'] == ident]
        successful = ident in votes[provider]
        statuses.append({'evaluation_id': ident, 'qid': meta['qid'], 'condition': meta['condition'],
                         'assigned_judge': provider, 'model': MODELS[provider],
                         'status': 'VALIDATED' if successful else (attempts[-1]['status'] if attempts else 'PENDING'),
                         'request_attempts': len(attempts), 'retry_count': max(0, len(attempts)-1)})
    from cloud.d1500_reproduction.judge_metrics import summarise
    summary = summarise(root, candidates, votes, provider_order=('grok', 'gemini'),
                        selection_protocol=PROTOCOL, methodology=METHODOLOGY)
    import shutil
    metric_folder = root / 'd1500_judging/results'
    for path in metric_folder.iterdir():
        if path.is_file():
            destination = runtime.folder / 'results' / path.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
    summary['metrics'] = json.loads((metric_folder / 'comparison.json').read_text())
    summary.update(status='COMPLETE' if all(s['status'] == 'VALIDATED' for s in statuses) else 'PARTIAL',
                   worker_results=worker_results, per_response_status=statuses,
                   judge_coverage=sum(s['status'] == 'VALIDATED' for s in statuses)/304,
                   total_cost_or_reservations_usd_conservative=str(runtime.exposure()),
                   exact_Kelly_invoice_cost_verified=False)
    with runtime.lock:
        write(runtime.folder / 'evaluation_summary.json', summary)
        write(runtime.folder / 'response_status.json', statuses)
        persist(runtime, 'full304_independent_validation_and_metrics')
    return summary
