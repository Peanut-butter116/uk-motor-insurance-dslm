"""Failure injection for uncertain publication; no network or research inputs."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from cloud.d1500_reproduction.judge_checkpoint import Publisher
from cloud.d1000 import storage

class ReconciliationTests(unittest.TestCase):
    def exercise(self, foreign=False, gap=False):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder=root/'state'; folder.mkdir()
            (folder/'safe.txt').write_text('fictional state')
            current=[1]; versions={}; mutations=[]
            def create(stage, **kwargs):
                mutations.append(1)
                for version in (2,3):
                    destination=root/str(version);shutil.copytree(stage,destination)
                    versions[version]=destination
                if foreign:
                    (versions[2]/'progress.json').write_text('{}')
                current[0]=3
                raise TypeError('fictional SDK response failure after server write')
            def download(slug,name,path,**kwargs):
                shutil.copyfile(versions[int(slug.rsplit('/',1)[1])]/name,Path(path)/name)
            api=types.SimpleNamespace(dataset_create_version=create,dataset_download_file=download,
                                      dataset_status=lambda _: 'ready')
            pub=Publisher.__new__(Publisher);pub.folder=folder;pub.version=1;pub.blocked=False
            def info(*_):
                values=[types.SimpleNamespace(version_number=v) for v in (1,3)] if gap and current[0]==3 else None
                return types.SimpleNamespace(is_private=True,current_version_number=current[0],versions=values)
            with patch.dict(sys.modules,{'kaggle':types.SimpleNamespace(api=api)}),patch('cloud.d1000.storage.info',info):
                if foreign:
                    with self.assertRaisesRegex(RuntimeError,'Foreign or differing'):
                        pub('fictional')
                    self.assertTrue(pub.blocked)
                    self.assertEqual(pub.version,1)
                    initiating=(folder/'publication_diagnostic.json').read_bytes()
                    with self.assertRaisesRegex(RuntimeError,'Unresolved cloud publication'):
                        pub('secondary-latch')
                    self.assertEqual((folder/'publication_diagnostic.json').read_bytes(),initiating)
                else:
                    receipt=pub('fictional')
                    self.assertEqual(receipt['duplicate_versions_verified'],0 if gap else 1)
                    self.assertEqual(receipt['absent_unpublished_version_numbers'],[2] if gap else [])
                    self.assertEqual(receipt['reconciled_publication_error_type'],'TypeError')
                    self.assertEqual(pub.version,3)
                    self.assertTrue(receipt['readback_verified'])
                    self.assertFalse(pub.blocked)
            self.assertEqual(len(mutations),1)
    def test_same_bytes_after_sdk_failure_adopted_without_repeat(self):self.exercise()
    def test_differing_intermediate_write_quarantined(self):self.exercise(True)
    def test_metadata_proven_unpublished_gap_does_not_repeat_mutation(self):self.exercise(gap=True)

if __name__=='__main__':unittest.main()
