"""Hosted-only immutable restore and metadata preflight; zero completion calls."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import urllib.error
import urllib.request


def main():
    from kaggle_secrets import UserSecretsClient
    from cloud.d1000.storage import info
    from cloud.d1000.export import HASHES, sha
    from cloud.d2000.checkpoint import inventory
    from cloud.d2000.generate import download, rows, encoded
    from cloud.d2000.kelly_quarantine import verify
    import runner
    assert Path('/kaggle/working').is_dir() and os.environ.get('KAGGLE_KERNEL_RUN_TYPE')
    root=Path('/kaggle/working/resume1988');root.mkdir(exist_ok=False)
    out=Path('/kaggle/working/resume1988_audit.json')
    report={'schema':'d1988-resume-audit/1','completion_calls':0,'ledger_writes':0,'requested_target':1988}
    def save():out.write_text(json.dumps(report,indent=2))
    try:
        secrets=UserSecretsClient()
        os.environ['KAGGLE_API_TOKEN']=secrets.get_secret('KAGGLE_API_TOKEN')
        from kaggle import api
        store='scarletthe0116/uk-motor-qa-d2000-checkpoints'
        d=info(api,store);assert d.is_private and d.current_version_number==447
        report['checkpoint']=447
        incoming=root/'incoming'
        progress_path=download(api,store,447,'progress.json',incoming)
        assert sha(progress_path)=='c1f2206e29983858ea4ad18018cac44a2d71a1add5667ab301f261456e50ac9a'
        progress=json.loads(progress_path.read_text())
        assert progress['status']=='target_reached' and progress['records']==1500
        mpath=download(api,store,447,'migration_manifest.json',incoming)
        manifest=json.loads(mpath.read_text());assert manifest['format']==1
        archive=download(api,store,447,'checkpoint.bin',incoming)
        session=root/'session';session.mkdir()
        runner.load_archive(archive,manifest,session)
        assert inventory(session)==manifest['files']
        report.update(inventory_files_verified=len(manifest['files']),archive_sha256=manifest['archive_sha256'],manifest_sha256=sha(mpath))
        run=session/'uk-insurance-QA-data-local/production-v1'
        baseline=rows(run/'data/final/train.jsonl')+rows(run/'fast_unverified_v1/train.jsonl')
        assert sha(run/'data/final/train.jsonl')==HASHES['verified']
        assert sha(run/'fast_unverified_v1/train.jsonl')==HASHES['fast']
        assert sha(session/'uk-insurance-dslm-data/data/gold/gold_v2.jsonl')==HASHES['gold']
        folder=run/'d2000_v1';state=json.loads((folder/'state.json').read_text())
        budget=json.loads((folder/'kelly_credit.json').read_text())
        assert not state.get('active') and not state.get('kelly_active') and not state['blocked_providers']
        assert verify(state,budget,json.loads((run/'provider_usage/kelly.json').read_text()),run/'provider_cache/kelly')==1
        added=rows(folder/'train.jsonl');assert len(baseline)==1000 and len(added)==500
        frozen=folder/'milestones/D1500/train.jsonl'
        assert sha(frozen)==hashlib.sha256(encoded(baseline+added).encode()).hexdigest()
        report.update(records=1500,permanent_unknown_hold_usd='6',baseline_gold_and_d1500_verified=True)
        sys.path.insert(0,str(session/'uk-insurance-QA-data'))
        spec=importlib.util.spec_from_file_location('original_generation',session/'uk-insurance-QA-data/scripts/generate_motor.py')
        generation=importlib.util.module_from_spec(spec);spec.loader.exec_module(generation)
        packages=generation.packages(SimpleNamespace(run=run,docs={}))
        old=json.loads((run/'state.json').read_text());fast=json.loads((run/'fast_unverified_v1/state.json').read_text())
        occupied={j['package_id'] for j in old['generation']}|set(fast['jobs'])|set(state['jobs'])
        remaining=[p for p in packages if p['document']['insurer']=='Hastings Direct' and p['id'] not in occupied]
        report.update(remaining_approved_packages=len(remaining),maximum_total_before_exclusions=1500+4*len(remaining))
        save()
        key=secrets.get_secret('KELLY_API')
        report['kelly_secret_available']=bool(key)
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self,*args,**kwargs):return None
        opener=urllib.request.build_opener(NoRedirect())
        def get(path,authenticated=True):
            req=urllib.request.Request('https://ai.kelly.cloud'+path,headers={'Authorization':'Bearer '+key} if authenticated else {})
            with opener.open(req,timeout=30) as response:return json.load(response)
        catalogue=get('/v1/models');report['original_model_available']=any(m.get('id')=='grok-4.6' for m in catalogue['data'])
        pricing=get('/api/pricing',False)
        p=next(p for p in pricing['data'] if p.get('model_name')=='grok-4.6')
        assert pricing['success'] and p['quota_type']==0 and p['enable_groups']
        assert all(pricing['group_ratio'][g]==1 for g in p['enable_groups'])
        assert abs(p['model_ratio']*2-2)<1e-9 and abs(p['model_ratio']*2*p['completion_ratio']-6)<1e-9
        report['original_rates_verified']=True
        report['billing_probes']=[]
        for path,field in [('/v1/dashboard/billing/credit_grants','total_available'),('/dashboard/billing/credit_grants','total_available')]:
            item={'endpoint':path}
            try:
                value=get(path)
                if type(value.get(field)) in (float,int) and value[field]>=0:item['available_usd']=value[field]
                else:item['credit_field_available']=False
            except urllib.error.HTTPError as error:item['http_status']=error.code
            report['billing_probes'].append(item)
        report['status']='READ_ONLY_PREFLIGHT_PASSED'
    except Exception as error:
        report.update(status='READ_ONLY_PREFLIGHT_BLOCKED',error_type=type(error).__name__)
        import traceback
        report['frames']=[{'function':f.name,'line':f.lineno} for f in traceback.extract_tb(error.__traceback__)[-6:]]
    finally:
        save()
    print(json.dumps(report))
