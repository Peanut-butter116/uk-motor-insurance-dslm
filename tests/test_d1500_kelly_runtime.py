"""Synthetic failure injection only; no credentials, research data or HTTP."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from cloud.d1500_reproduction.kelly_runtime import Runtime, MODELS, assignment


def billing():
    return {p: {'model': m, 'verified': True, 'conservative_billable_output_bound_configured': True,
                'input_per_million': 2, 'output_per_million': 6,
                'maximum_billable_output_tokens': 2048} for p, m in MODELS.items()}


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.body = patch('cloud.d1500_reproduction.kelly_runtime.jr.body',
                          side_effect=lambda p, m, t, *a: {'model': m, 'messages': [], 'max_tokens': 2048})
        self.body.start(); self.addCleanup(self.body.stop)
        self.validator = patch('cloud.d1500_reproduction.kelly_runtime.jr.validate',
                               return_value={'correctness': 1})
        self.validator.start(); self.addCleanup(self.validator.stop)

    def make(self, send, checkpoint=lambda _: {'private': True, 'readback_verified': True}, **kwargs):
        return Runtime(self.tmp.name, {'grok': 'synthetic', 'gemini': 'synthetic'},
                       billing(), checkpoint, send=send, credit_available_usd=50, **kwargs)

    def test_failed_cloud_intent_prevents_http_and_latches(self):
        sent = []
        runtime = self.make(lambda *a: sent.append(a), lambda _: {'private': True, 'readback_verified': False})
        with self.assertRaises(RuntimeError):
            runtime.complete('grok', {'evaluation_id': 'fictional'})
        self.assertEqual(sent, [])
        self.assertTrue(runtime.blocked)
        self.assertGreater(runtime.exposure(), 0)

    def test_providers_send_concurrently_and_cache_prevents_repeat(self):
        barrier, sent = threading.Barrier(2), []
        def send(key, body):
            sent.append(body['model'])
            barrier.wait(timeout=3)
            return 200, {'usage': {'prompt_tokens': 100, 'completion_tokens': 50}}
        runtime = self.make(send)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(runtime.complete, p, {'evaluation_id': p}) for p in MODELS]
            for future in futures:
                self.assertEqual(future.result()['status'], 'success')
        runtime.complete('grok', {'evaluation_id': 'grok'})
        self.assertEqual(len(sent), 2)

    def test_unknown_request_never_replayed_after_restore(self):
        calls = []
        def send(*args):
            calls.append(1)
            raise TimeoutError()
        runtime = self.make(send)
        with self.assertRaises(RuntimeError):
            runtime.complete('grok', {'evaluation_id': 'fictional'})
        restored = self.make(send)
        with self.assertRaises(RuntimeError):
            restored.complete('grok', {'evaluation_id': 'fictional'})
        self.assertEqual(len(calls), 1)
        self.assertGreater(restored.exposure(), 0)

    def test_sibling_paid_reply_retained_when_checkpoint_fails(self):
        barrier = threading.Barrier(2)
        def send(*args):
            barrier.wait(timeout=3)
            return 200, {'usage': {'prompt_tokens': 100, 'completion_tokens': 50}}
        def checkpoint(label):
            return {'private': True, 'readback_verified': label != 'response_saved'}
        runtime = self.make(send, checkpoint)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(runtime.complete, p, {'evaluation_id': p}) for p in MODELS]
            for future in futures:
                with self.assertRaises(RuntimeError):
                    future.result()
        self.assertTrue(runtime.blocked)
        self.assertEqual(len(runtime.latest()), 2)
        self.assertTrue(all(e['status'] == 'response_saved' and 'raw' in e for e in runtime.latest().values()))

    def test_budget_refuses_before_send(self):
        sent = []
        runtime = self.make(lambda *a: sent.append(a), cap='0.000001')
        with self.assertRaises(RuntimeError):
            runtime.complete('grok', {'evaluation_id': 'fictional'})
        self.assertEqual(sent, [])

    def test_json_object_profile_preserves_original_schema_and_local_validation(self):
        sent = []
        def send(key, body):
            sent.append(body)
            return 200, {'usage': {'prompt_tokens': 100, 'completion_tokens': 50}}
        runtime = self.make(send)
        runtime.billing['gemini']['response_format_mode'] = 'json_object'
        schema = {'type': 'object', 'required': ['evaluations']}
        self.body.stop()
        with patch('cloud.d1500_reproduction.kelly_runtime.jr.body', return_value={
                'model': MODELS['gemini'], 'messages': [{'role': 'user', 'content': 'Original rubric'}],
                'max_tokens': 2048, 'response_format': {'type': 'json_schema', 'json_schema': {'schema': schema}}}):
            runtime.complete('gemini', {'evaluation_id': 'fictional'})
        self.assertEqual(sent[0]['response_format'], {'type': 'json_object'})
        self.assertIn('Original rubric', sent[0]['messages'][0]['content'])
        self.assertIn('"required": ["evaluations"]', sent[0]['messages'][0]['content'])
        self.assertEqual(runtime.latest()[next(iter(runtime.latest()))]['status'], 'success')

    def test_assignment_balances_questions_without_duplicate_primary(self):
        candidates = [({'evaluation_id': f'{q}/{c}'}, {'qid': str(q), 'condition': c})
                      for q in range(76) for c in ('base', 'base-rag', 'sft', 'sft-rag')]
        assigned = assignment(candidates)
        self.assertEqual(len(assigned), 304)
        self.assertEqual(sum(v == 'grok' for v in assigned.values()), 152)
        for q in range(76):
            self.assertEqual(len({assigned[f'{q}/{c}'] for c in ('base', 'base-rag', 'sft', 'sft-rag')}), 1)

    def test_assignment_has_both_answerability_classes_in_each_worker(self):
        candidates = [({'evaluation_id': str(q), 'gold_answerable': q < 67}, {'qid': str(q)}) for q in range(76)]
        assigned = assignment(candidates)
        for provider in MODELS:
            chosen = [task for task, _ in candidates if assigned[task['evaluation_id']] == provider]
            self.assertEqual(len(chosen), 38)
            self.assertGreater(sum(t['gold_answerable'] for t in chosen), 0)
            self.assertGreater(sum(not t['gold_answerable'] for t in chosen), 0)

    def test_audited_literal_copy_revision_has_only_three_new_attempts(self):
        calls = []
        def send(*args):
            calls.append(1)
            return 200, {'usage': {'prompt_tokens': 100, 'completion_tokens': 50}}
        runtime = self.make(send)
        task = {'evaluation_id': 'fictional', 'citations': ['[fictional]'],
                'student_evidence_available': True, 'model_answer': 'Fictional saved answer.',
                'student_evidence': [{'text': 'Fictional supplied student evidence.'}]}
        self.body.stop()
        with patch('cloud.d1500_reproduction.kelly_runtime.jr.body',
                   side_effect=lambda p, m, t, *a: {'model': m, 'messages': [{'role': 'user', 'content': 'Original rubric'}], 'max_tokens': 2048}), \
             patch('cloud.d1500_reproduction.kelly_runtime.jr.validate', side_effect=ValueError('Quotation mismatch')):
            with self.assertRaises(RuntimeError):
                runtime.complete('gemini', task)
            self.assertEqual(len(calls), 3)
            runtime.billing['gemini']['citation_literal_copy'] = True
            with self.assertRaises(RuntimeError):
                runtime.complete('gemini', task)
            self.assertEqual(len(calls), 6)
            with self.assertRaises(RuntimeError):
                runtime.complete('gemini', task)
            self.assertEqual(len(calls), 6)


if __name__ == '__main__':
    unittest.main()
