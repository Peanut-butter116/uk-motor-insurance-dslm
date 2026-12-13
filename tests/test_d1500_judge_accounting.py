import unittest
from decimal import Decimal
from cloud.d1500_reproduction.judge_accounting import summarise
class AccountingTests(unittest.TestCase):
 def test_unknown_usage_retains_reservation_and_is_not_zero_invoice(self):
  event={'evaluation_id':'research','provider':'gemini','status':'in_flight','reservation_usd':'0.2'}
  class Runtime:
   cap=Decimal(40)
   def latest(self):return {'request':event}
   def exposure(self):return Decimal('0.2')
  report=summarise(Runtime(),[({'evaluation_id':'research'}, {})])
  row=report['phases']['D1500_primary']['gemini']
  self.assertEqual(row['unreconciled_reservations_usd'],'0.2')
  self.assertEqual(row['requests_with_missing_usage'],1)
  self.assertIsNone(row['judge_content_JSON_parse_rate'])
  self.assertIsNone(report['reconciled_invoice_cost_usd'])
  self.assertFalse(report['exact_Kelly_invoice_cost_verified'])
if __name__=='__main__':unittest.main()
