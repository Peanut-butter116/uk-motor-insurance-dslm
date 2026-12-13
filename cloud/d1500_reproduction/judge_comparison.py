"""Read-only D1000 historical comparison; never dispatches a judge or model."""
import csv
import json
from pathlib import Path
import statistics
import re
import tarfile
import tempfile

from cloud.d1000 import judging, judge_recovery as jr
from cloud.d1500_reproduction.judge_audit import D1000_ARCHIVE, RUN_ID, digest, rows, sha
from cloud.d1500_reproduction.judge_checkpoint import write
from cloud.d1500_reproduction.kelly_runtime import Validators
from eval.semantic_judge import paired_bootstrap

HISTORICAL_MODELS = {'groq': 'openai/gpt-oss-120b', 'gemini': 'gemini-3.5-flash-lite'}
HISTORICAL_STORE = 'scarletthe0116/uk-motor-d1000-models-results'


def historical(folder):
    """Restore only private inputs, receipts, votes and strictly checked caches."""
    from kaggle import api
    folder = Path(folder)
    if not folder.resolve().is_relative_to(Path('/kaggle/working')) or RUN_ID not in str(folder):
        raise RuntimeError('Historical research comparison is private hosted only')
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    wanted = {'config.json', 'bundle/manifest.json', 'runs/ministral3b/full/receipt.json',
              'runs/ministral3b/base-responses.jsonl', 'runs/ministral3b/sft-responses.jsonl',
              'judging/groq.jsonl', 'judging/gemini.jsonl',
              'results_single_judge_fast_v1/comparison.json',
              'results_single_judge_fast_v1/selected_votes.json'}
    wanted.update('evaluation/' + n for n in ('gold.jsonl', 'chunks.jsonl', 'contexts.jsonl', 'tasks.jsonl'))
    with tempfile.TemporaryDirectory(prefix='d1500-compare445-') as tmp:
        api.dataset_download_file(HISTORICAL_STORE + '/445', 'artifacts.bin',
                                  path=tmp, quiet=True, force=True, unzip=True)
        archive_path = Path(tmp) / 'artifacts.bin'
        if sha(archive_path) != D1000_ARCHIVE:
            raise RuntimeError('Historical445 archive differs')
        with tarfile.open(archive_path) as archive:
            members = {m.name: m for m in archive if m.isfile()}
            required = wanted - {'bundle/manifest.json', 'runs/ministral3b/full/receipt.json'}
            if not required.issubset(members):
                raise RuntimeError('Historical comparison inputs missing')
            for name in wanted.intersection(members):
                target = folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.extractfile(members[name]).read())
                target.chmod(0o600)
            original_table = json.loads((folder / 'results_single_judge_fast_v1/comparison.json').read_text())
            selected = json.loads((folder / 'results_single_judge_fast_v1/selected_votes.json').read_text())
            if len(selected) != 833:
                raise RuntimeError('Historical833 selected votes differ')
            candidates = judging.tasks(folder)
            tasks = {t['evaluation_id']: (t, m) for t, m in candidates}
            journals = {}
            for provider in HISTORICAL_MODELS:
                journal_rows = rows(folder / 'judging' / (provider + '.jsonl'))
                journals[provider] = {v['evaluation_id']: v for v in journal_rows}
                if len(journals[provider]) != len(journal_rows):
                    raise RuntimeError('Duplicate historical journal entry')
            quarantined = {}
            unknown_states = {'in_flight', 'transport_uncertain', 'response_saved'}
            for ident, (task, _) in tasks.items():
                for provider, model in HISTORICAL_MODELS.items():
                    v2 = digest({'task': task, 'provider': provider, 'model': model, 'protocol': jr.PROTOCOL})
                    legacy_body = {'model': model, 'messages': [{'role': 'user', 'content':
                        judging.indexed.prompt([task]) + judging.EXTENSION}], 'temperature': 0,
                        'max_tokens': 2048, 'stream': False, 'response_format': {'type': 'json_object'}}
                    legacy = digest({'provider': provider, 'body': legacy_body, 'schema': judging.schema(task),
                                     'stage': 'd1000-independent-dual-judge/1'})
                    names = ('judge_runtime/evaluation_cache_v2/' + provider + '/' + v2 + '.attempts.json',
                             'judge_runtime/provider_cache/' + provider + '/' + legacy + '.attempts.json')
                    for name in names:
                        if name not in members:
                            continue
                        history = json.load(archive.extractfile(members[name]))
                        if history and history[-1]['status'] in unknown_states:
                            quarantined.setdefault(ident, []).append({
                                'provider': provider, 'history': name, 'status': history[-1]['status']})
            chosen = {}
            for ident, (task, meta) in tasks.items():
                if ident not in selected:
                    continue
                primary = selected[ident]
                provider = primary['provider']
                model = HISTORICAL_MODELS[provider]
                cache_id = digest({'task': task, 'provider': provider, 'model': model, 'protocol': jr.PROTOCOL})
                name = 'judge_runtime/evaluation_cache_v2/' + provider + '/' + cache_id + '.json'
                if name not in members:
                    raise RuntimeError('Historical selected cache absent')
                record = json.load(archive.extractfile(members[name]))
                if (record['protocol'] != jr.PROTOCOL or record['input_sha256'] != digest(task)
                        or record['generation_config']['model'] != model
                        or record['request_sha256'] != primary['request_sha256']):
                    raise RuntimeError('Historical selected cache identity differs')
                raw = {'choices': [{'finish_reason': 'stop', 'message': {
                    'content': json.dumps({'evaluations': [record['indexed_answer']]})}}]}
                canonical = jr.validate(raw, task, Validators)
                journal = journals[provider][ident]
                if canonical != record['answer'] or any(journal.get(k) != v for k, v in canonical.items()):
                    raise RuntimeError('Historical journal/cache validation differs')
                chosen[(meta['condition'], meta['qid'])] = {
                    **canonical, 'provider': provider, 'model': model,
                    'request_sha256': record['request_sha256']}
    config = json.loads((folder / 'config.json').read_text())
    model_id = config['models']['ministral3b']['id']
    table = [r for r in original_table if r['model'] == model_id]
    if len(table) != 4:
        raise RuntimeError('Historical Ministral condition table differs')
    for row in table:
        values = [v['correctness'] for (condition, _), v in chosen.items()
                  if condition == row['condition'] and v['correctness'] is not None]
        if len([1 for (c, _) in chosen if c == row['condition']]) != row['judged']:
            raise RuntimeError('Historical selected coverage differs from original table')
        value = statistics.mean(values) if values else None
        if (value is None) != (row['correctness'] is None) or (value is not None and abs(value-row['correctness']) > 1e-12):
            raise RuntimeError('Historical selected mean differs from original table')
    manifest_path = folder / 'bundle/manifest.json'
    training_rows = len(json.loads(manifest_path.read_text())['train_ids']) if manifest_path.exists() else 751
    if training_rows != 751:
        raise RuntimeError('Historical actual training row count differs')
    receipt_path = folder / 'runs/ministral3b/full/receipt.json'
    receipt = json.loads(receipt_path.read_text())
    adapter = receipt.get('adapter_sha256')
    if receipt.get('passed') is not True or not isinstance(adapter, str) or not re.fullmatch('[0-9a-f]{64}', adapter):
        raise RuntimeError('Historical adapter receipt missing or invalid')
    return {'root': folder, 'candidates': candidates, 'chosen': chosen, 'table': table,
            'training_rows': training_rows, 'model_id': model_id, 'adapter_sha256': adapter,
            'quarantined': quarantined,
            'training_count_source': 'historical bundle' if manifest_path.exists() else 'owner-verified review release'}


def compare(root, runtime, candidates, new_votes):
    """Descriptive primary comparison plus paired complete-case uncertainty."""
    root = Path(root)
    old = historical(runtime.folder / 'historical445_inputs')
    current_config = json.loads((root / 'config.json').read_text())
    if current_config['models']['ministral3b']['id'] != old['model_id']:
        raise RuntimeError('Foundation model identifiers differ')
    new_gold = rows(root / 'evaluation/gold.jsonl')
    old_gold = rows(old['root'] / 'evaluation/gold.jsonl')
    if new_gold != old_gold:
        raise RuntimeError('Held-out gold question/label/reference population differs')
    same_inputs = {name: sha(root / 'evaluation' / name) == sha(old['root'] / 'evaluation' / name)
                   for name in ('chunks.jsonl', 'contexts.jsonl', 'tasks.jsonl')}
    if not all(same_inputs.values()):
        raise RuntimeError('Retrieval evidence/task definitions differ; explicit subset reconciliation required')
    current_table = json.loads((runtime.folder / 'results/comparison.json').read_text())
    new_by_question = {}
    for task, meta in candidates:
        for provider, votes in new_votes.items():
            if task['evaluation_id'] in votes:
                new_by_question[(meta['condition'], meta['qid'])] = votes[task['evaluation_id']]
    table = []
    for name, source, count in (('D1000', old['table'], old['training_rows']),
                                 ('D1500', current_table, 1221)):
        for row in source:
            record = {'experiment': name, 'condition': row['condition'],
                'fine_tuning_rows': count if row['condition'].startswith('sft') else 0,
                'questions': row['benchmark_questions'], 'judged': row['judged'],
                'correctness': row['correctness'], 'reference_support': row['reference_support'],
                'correctness_scored': row['correctness_scored'],
                'answerable_denominator': row['answerable_denominator'],
                'unanswerable_denominator': row['unanswerable_denominator'],
                'citation_denominator': row['citation_denominator'],
                'refusal_correctness': row['refusal_correctness'],
                'citation_resolution': row['citation_resolution'],
                'citation_support': row['citation_support'], 'balanced_abstention': row['balanced_abstention'],
                'correct_refusal_rate': row['appropriate_refusals']/row['unanswerable_denominator'],
                'over_refusal_rate': row['false_refusal_rate'], 'parse_rate': row['parse_rate'],
                'judge_coverage': row['judged']/row['benchmark_questions']}
            table.append(record)
    deltas = []
    for condition in ('base', 'base-rag', 'sft', 'sft-rag'):
        old_row = next(r for r in table if r['experiment'] == 'D1000' and r['condition'] == condition)
        new_row = next(r for r in table if r['experiment'] == 'D1500' and r['condition'] == condition)
        metrics = {}
        for metric in ('correctness', 'evidence_support'):
            pairs = [(qid, before.get(metric), new_by_question[(condition, qid)].get(metric))
                     for (c, qid), before in old['chosen'].items()
                     if c == condition and (condition, qid) in new_by_question]
            interval = paired_bootstrap(pairs, seed=20261112, iterations=4000)
            metrics[metric] = {k: v*100 if k in ('difference', 'ci_low', 'ci_high') and v is not None else v
                               for k, v in interval.items()}
        descriptive = {metric: (new_row[metric]-old_row[metric])*100
                       if old_row[metric] is not None and new_row[metric] is not None else None
                       for metric in ('correctness', 'reference_support', 'refusal_correctness', 'citation_resolution', 'citation_support',
                                      'balanced_abstention', 'correct_refusal_rate', 'over_refusal_rate',
                                      'parse_rate', 'judge_coverage')}
        deltas.append({'condition': condition, 'descriptive_full_population_change_pp': descriptive,
                       'paired_complete_case_95pct_bootstrap_pp': metrics,
                       'judge_change_confounded': True})
    report = {'schema': 'd1500-d1000-primary-comparison/1', 'matched_question_ids': [r['id'] for r in new_gold],
        'matched_questions': 76, 'retrieval_and_task_hashes_identical': same_inputs,
        'historical': {'responses': 912, 'uniquely_judged': 833, 'unresolved': 79,
                       'archive_sha256': D1000_ARCHIVE}, 'table': table, 'changes': deltas,
        'limitations': ['Primary judge mix changed from Groq GPT-OSS/Gemini to Kelly xAI Grok/Gemini.',
                       'Aliases do not identify immutable judge weights.',
                       'Paired intervals use only jointly scored questions and do not remove judge-model confounding.',
                       'Source count and Groq/Kelly generator/source composition changed together; no causal size claim.',
                       'Missing judgements remain missing, never zero.']}
    write(runtime.folder / 'results/d1000_d1500_primary_comparison.json', report)
    with (runtime.folder / 'results/d1000_d1500_primary_comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader(); writer.writerows(table)
    return report, old
