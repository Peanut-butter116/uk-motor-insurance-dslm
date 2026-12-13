"""Original nine fictional anchors, two concurrent Kelly provider workers."""
from concurrent.futures import ThreadPoolExecutor
import json

from cloud.d1000 import judge_recovery as jr, judging
from cloud.d1500_reproduction.judge_checkpoint import write
from cloud.d1500_reproduction.kelly_runtime import MODELS
from eval.semantic_fixtures import fixtures


def calibrate(runtime):
    def worker(provider):
        results = []
        try:
            for task, expected in fixtures():
                task = dict(task, citations=[], student_evidence_available=False)
                record = runtime.complete(provider, task)
                v = record['answer']
                passed = v['correctness'] == expected
                if task['deterministic_abstention']:
                    passed = passed and v['evidence_support'] is None and v['abstention_category'] == (
                        'incorrect_abstention' if task['gold_answerable'] else 'correct_abstention')
                else:
                    passed = passed and v['abstention_category'] not in ('correct_abstention', 'incorrect_abstention')
                results.append({'id': task['evaluation_id'], 'passed': passed,
                    'expected': expected, 'correctness': v['correctness'],
                    'evidence_support': v['evidence_support'], 'abstention_category': v['abstention_category'],
                    'request_sha256': record['request_id']})
            result = {'protocol': jr.PROTOCOL, 'fixtures_sha256': judging.core.digest(fixtures()),
                      'model': MODELS[provider], 'provider': provider,
                      'passed': len(results) == 9 and all(r['passed'] for r in results), 'results': results}
            if result['passed']:
                jr.verify_calibration(result)
        except Exception as error:
            result = {'protocol': jr.PROTOCOL, 'model': MODELS[provider], 'provider': provider,
                      'passed': False, 'results': results, 'error_type': type(error).__name__}
        with runtime.lock:
            write(runtime.folder / (provider + '-calibration.json'), result)
        return result
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {p: pool.submit(worker, p) for p in MODELS}
        results = {p: future.result() for p, future in pending.items()}
    with runtime.lock:
        if not runtime.blocked:
            receipt = runtime.checkpoint('calibration_results')
            if receipt.get('private') is not True or receipt.get('readback_verified') is not True:
                raise RuntimeError('Calibration persistence not proven')
    return results
