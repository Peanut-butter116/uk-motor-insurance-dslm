"""Namespace/quarantine safety with metadata-only synthetic inputs; no HTTP."""
from pathlib import Path
import tempfile
import unittest

from cloud.d1500_reproduction.common_judge import plan


class CommonPlanTests(unittest.TestCase):
    def test_historical_unknown_excluded_and_namespace_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('evaluation/gold.jsonl', 'evaluation/chunks.jsonl',
                         'evaluation/contexts.jsonl', 'evaluation/tasks.jsonl',
                         'runs/ministral3b/base-responses.jsonl', 'runs/ministral3b/sft-responses.jsonl'):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('synthetic metadata-only test file')
            new = [({'evaluation_id': f'new-{i}'}, {'qid': str(i), 'condition': 'sft'}) for i in range(38)]
            assigned = {t['evaluation_id']: 'gemini' for t, _ in new}
            old = {'root': root, 'adapter_sha256': 'a'*64, 'model_id': 'synthetic-foundation', 'candidates': [
                ({'evaluation_id': 'old-unknown'}, {'qid': '0', 'condition': 'sft'}),
                ({'evaluation_id': 'old-known'}, {'qid': '1', 'condition': 'sft'})],
                'quarantined': {'old-unknown': [{'status': 'in_flight'}]}}
            pairs, report = plan(old, new, assigned)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0][1]['historical_evaluation_id'], 'old-known')
            self.assertNotIn(pairs[0][0]['evaluation_id'], assigned)
            self.assertNotEqual(pairs[0][0]['evaluation_id'], 'old-known')
            self.assertEqual(report['excluded_historical_unknowns'][0]['historical_evaluation_id'], 'old-unknown')
            self.assertEqual(report['new_D1500_judge_requests'], 0)


if __name__ == '__main__':
    unittest.main()
