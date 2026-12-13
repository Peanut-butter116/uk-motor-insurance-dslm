"""Fictional existing anchor only: losslessness and unchanged grounding checks."""
import copy
import json
import unittest

from cloud.d1000 import judge_recovery as jr
from cloud.d1500_reproduction.citation_transport import normalize
from cloud.d1500_reproduction.kelly_runtime import Validators
from eval.semantic_fixtures import fixtures


class CitationTransportTests(unittest.TestCase):
    def example(self):
        task = copy.deepcopy(fixtures()[0][0])
        task.update(student_evidence_available=True, student_evidence=task['reference_evidence'], citations=['[fictional-policy]'])
        item = {'evaluation_id': task['evaluation_id'], 'correctness': 1, 'evidence_support': 1,
            'materially_incorrect': False, 'unsupported_material_claim': False,
            'abstention_category': 'correct_answer', 'fact_scores': [2], 'answer_span_ids': ['A0'],
            'contradiction': False, 'material_conditions': [], 'contradictions': [],
            'reference_span_ids': ['R0S0'], 'reason': 'Matches the fictional reference.',
            'needs_human_review': False, 'judge_confidence': 'high', 'uncertainty_flags': [],
            'citation_assessments': [{'citation': '[fictional-policy]', 'answer_span': 'A0',
                'evidence_span': 'Windscreen replacement has a £150 excess.', 'support': 1}]}
        return task, {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps({'evaluations': [item]})}}]}

    def test_valid_supplied_id_resolves_with_original_validators_and_raw_unchanged(self):
        task, raw = self.example()
        before = copy.deepcopy(raw)
        with self.assertRaises(ValueError):
            jr.validate(raw, task, Validators)
        resolved, mappings = normalize(raw, task)
        canonical = jr.validate(resolved, task, Validators)
        self.assertEqual(canonical['correctness'], 1)
        self.assertEqual(canonical['citation_assessments'][0]['answer_span'], task['model_answer'])
        self.assertEqual(raw, before)
        self.assertEqual(len(mappings), 1)

    def test_reference_id_cannot_become_a_model_answer_claim(self):
        task, raw = self.example()
        value = json.loads(raw['choices'][0]['message']['content'])
        value['evaluations'][0]['citation_assessments'][0]['answer_span'] = 'R0S0'
        raw['choices'][0]['message']['content'] = json.dumps(value)
        resolved, mappings = normalize(raw, task)
        self.assertEqual(mappings, [])
        with self.assertRaises(ValueError):
            jr.validate(resolved, task, Validators)

    def test_reference_id_cannot_become_student_evidence(self):
        task, raw = self.example()
        value = json.loads(raw['choices'][0]['message']['content'])
        value['evaluations'][0]['citation_assessments'][0]['evidence_span'] = 'R0S0'
        raw['choices'][0]['message']['content'] = json.dumps(value)
        resolved, _ = normalize(raw, task)
        with self.assertRaises(ValueError):
            jr.validate(resolved, task, Validators)

    def test_invented_answer_segment_still_fails(self):
        task, raw = self.example()
        value = json.loads(raw['choices'][0]['message']['content'])
        value['evaluations'][0]['citation_assessments'][0]['answer_span'] = 'A9999'
        raw['choices'][0]['message']['content'] = json.dumps(value)
        with self.assertRaises(ValueError):
            normalize(raw, task)


if __name__ == '__main__':
    unittest.main()
