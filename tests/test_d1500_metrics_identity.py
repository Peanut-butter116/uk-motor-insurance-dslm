import unittest
from cloud.d1500_reproduction.judge_metrics import response_key
class MetricsIdentityTests(unittest.TestCase):
 def test_original_dictionary_model_spec_remains_hashable_and_exact(self):
  spec={'id':'fictional-model','revision':'frozen','nested':{'quantization':4}}
  copied={'nested':{'quantization':4},'revision':'frozen','id':'fictional-model'}
  mapping={response_key(spec,'sft','q1'):'original-vote'}
  self.assertEqual(mapping[response_key(copied,'sft','q1')],'original-vote')
  self.assertNotIn(response_key({**spec,'revision':'other'},'sft','q1'),mapping)
  self.assertNotIn(response_key(spec,'base','q1'),mapping)
if __name__=='__main__':unittest.main()
