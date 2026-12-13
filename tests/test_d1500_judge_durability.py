"""Failure injection at the cloud barrier; no provider or research calls."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile
from unittest.mock import patch
from cloud.d1500_reproduction.judge_durability import DurableCalls
from cloud.d1500_reproduction.judge_audit import digest
from cloud.d1000 import judge_recovery as jr


def arrange(tmp_path, checkpoint):
    task = {'evaluation_id': 'synthetic-barrier-test'}
    def atomic(path, value):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(value))
    providers = SimpleNamespace(atomic_private=atomic)
    def complete(values, provider, model, current, runtime, source, transport):
        key = digest({'task':current,'provider':provider,'model':model,'protocol':jr.PROTOCOL})
        folder = runtime/'evaluation_cache_v2'/provider
        actual = {'model':model,'messages':[]}
        atomic(folder/(key+'.attempts.json'), [{'status':'in_flight',
            'task_sha256':digest(current),'generation_config':{'model':model},
            'request_sha256':'synthetic-request'}])
        return transport(values,provider,actual)[0]
    return DurableCalls(tmp_path, providers, checkpoint), task, complete


class DurableBarrierTests(unittest.TestCase):
    def test_failed_intent_readback_prevents_http_and_latches(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            driver,task,complete=arrange(root,lambda label:{'private':True,'readback_verified':False})
            with patch.object(jr,'complete',complete), patch.object(jr,'observed_transport') as http:
                with self.assertRaisesRegex(RuntimeError,'private readback'):driver.complete({},'groq',task)
                with self.assertRaisesRegex(RuntimeError,'inspection'):driver.complete({},'gemini',task)
                http.assert_not_called()
            self.assertTrue(list(root.rglob('*.attempts.json')))

    def test_raw_reply_saved_before_readback_and_final_barrier(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);events=[]
            def checkpoint(label):
                if label=='judge_raw_response_saved':
                    self.assertEqual(json.loads(next(root.rglob('*.raw.json')).read_text()),{'synthetic':'reply'})
                events.append(label)
                return {'private':True,'readback_verified':True}
            def transport(*args):
                events.append('HTTP')
                return {'synthetic':'reply'},{}
            driver,task,complete=arrange(root,checkpoint)
            with patch.object(jr,'complete',complete),patch.object(jr,'observed_transport',transport):
                self.assertEqual(driver.complete({},'groq',task),{'synthetic':'reply'})
            self.assertEqual(events,['judge_intent_reserved','HTTP','judge_raw_response_saved','judge_validated_cache_saved'])

if __name__=='__main__':unittest.main()
