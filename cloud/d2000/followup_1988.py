"""One bounded, separately labelled distinct-question pass on existing full pages.

Called only after the original queue is verifiably terminal and exhausted.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
import uuid
from types import SimpleNamespace


def main(pins):
    from kaggle_secrets import UserSecretsClient
    os.environ['KAGGLE_API_TOKEN']=UserSecretsClient().get_secret('KAGGLE_API_TOKEN')
    os.environ['D2000_CLOUD_PLATFORM']='kaggle'
    from kaggle import api
    import requests
    import cloud.d1000.storage as oldstorage
    import cloud.d2000.storage as storage
    original_info=oldstorage.info
    def info(*a,**kw):
        for attempt in range(3):
            try:return original_info(*a,**kw)
            except (requests.exceptions.ConnectionError,requests.exceptions.Timeout):
                if attempt==2:raise
                time.sleep(2*(attempt+1))
    oldstorage.info=storage.info=info
    original_verify_file=storage.verify_file
    def verify_file(*a,**kw):
        # verify_file only downloads existing bytes. Never retry a publication POST.
        for attempt in range(3):
            try:return original_verify_file(*a,**kw)
            except (requests.exceptions.ConnectionError,requests.exceptions.Timeout):
                if attempt==2:raise
                time.sleep(2*(attempt+1))
    storage.verify_file=verify_file
    from cloud.d1000.export import HASHES,sha
    from cloud.d2000.generate import download,rows,encoded,write
    from cloud.d2000.checkpoint import inventory
    from cloud.d2000.kelly_quarantine import verify
    from cloud.d2000.kelly_generation import run,continuation_envelope
    from cloud.d2000.distinct_followup import plan,verify_plan,MODE
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    import runner
    base=Path('/kaggle/working');assert os.environ.get('KAGGLE_KERNEL_RUN_TYPE')
    work=base/'distinct1988';work.mkdir(exist_ok=False)
    report={'schema':'same-document-distinct-followup/1','status':'preflight','target':1988,'gpu':False,
            'new_documents':0,'training_calls':0,'judging_calls':0,'unknowns_replayed':0,
            'method':MODE,'human_review_required':True,'semantic_novelty_verified':False}
    def save():write(base/'000_distinct1988_run.json',report)
    save()
    try:
        store='scarletthe0116/uk-motor-qa-d2000-checkpoints';lease='scarletthe0116/uk-motor-qa-d2000-writer-v1'
        assert info(api,store).is_private and info(api,store).current_version_number==pins['checkpoint']
        assert info(api,lease).is_private and info(api,lease).current_version_number==6
        for notebook in ('uk-motor-qa-d2000','uk-motor-d1000-train-eval','uk-motor-qa-resume'):
            assert api.kernels_status('scarletthe0116/'+notebook).status.name in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED')
        # The exact predecessor output, not this runtime's latest status, proves v51 terminal.
        req=ApiListKernelSessionOutputRequest();req.user_name='scarletthe0116';req.kernel_slug='d1500-reviewed-training-20261111';req.version_label='v51';req.page_size=100
        with api.build_kaggle_client() as client:
            listing=client.kernels.kernels_api_client.list_kernel_session_output(req)
        f=next(f for f in listing.files if f.file_name=='000_recovery48_run.json')
        response=requests.get(f.url,timeout=45);response.raise_for_status();previous=response.json()
        assert previous['status']=='source_exhausted' and previous['checkpoint']==pins['checkpoint']
        assert previous['final_private_readback']['verified'] and previous['final_private_readback']['archive_sha256']==pins['archive_sha256']
        assert previous['records']==pins['records']<1988
        import urllib.request
        from cloud.d2000.kelly_http import NoRedirect
        with urllib.request.build_opener(NoRedirect()).open('https://ai.kelly.cloud/api/pricing',timeout=30) as response:pricing=json.load(response)
        rate=next(x for x in pricing['data'] if x.get('model_name')=='grok-4.6')
        assert pricing['success'] and rate['quota_type']==0 and rate['enable_groups']
        assert all(pricing['group_ratio'][g]==1 for g in rate['enable_groups'])
        assert abs(rate['model_ratio']*2-2)<1e-9 and abs(rate['model_ratio']*2*rate['completion_ratio']-6)<1e-9
        mp=download(api,store,pins['checkpoint'],'migration_manifest.json',work/'input')
        manifest=json.loads(mp.read_text());assert manifest['format']==1 and manifest['archive_sha256']==pins['archive_sha256']
        archive=download(api,store,pins['checkpoint'],'checkpoint.bin',work/'input')
        session=work/'session';session.mkdir();runner.load_archive(archive,manifest,session);assert inventory(session)==manifest['files']
        progress=json.loads(download(api,store,pins['checkpoint'],'progress.json',work/'input').read_text())
        assert progress['status']=='source_exhausted' and progress['eligible_unassigned_packages']==0 and progress['writer']['version']==6
        runfolder=session/'uk-insurance-QA-data-local/production-v1';folder=runfolder/'d2000_v1'
        state=json.loads((folder/'state.json').read_text());budget=json.loads((folder/'kelly_credit.json').read_text())
        quota=json.loads((runfolder/'provider_usage/kelly.json').read_text())
        assert verify(state,budget,quota,runfolder/'provider_cache/kelly')==2
        assert state['generation_requests']==state['http_success_responses']+state.get('kelly_known_http_rejections',0)+2
        continuation_envelope(budget,'20')
        baseline=rows(runfolder/'data/final/train.jsonl')+rows(runfolder/'fast_unverified_v1/train.jsonl')
        added=rows(folder/'train.jsonl');initial=encoded(added);assert len(baseline)==1000 and len(baseline)+len(added)==pins['records']
        assert sha(runfolder/'data/final/train.jsonl')==HASHES['verified'] and sha(runfolder/'fast_unverified_v1/train.jsonl')==HASHES['fast']
        frozen=folder/'milestones/D1500/train.jsonl';frozen_sha=sha(frozen)
        assert frozen_sha=='15bf087fe912519e36228da0d946881302eefc64a55fb6a6781f6eb63350abf2'
        gold=session/'uk-insurance-dslm-data/data/gold/gold_v2.jsonl';assert sha(gold)==HASHES['gold']
        sys.path.insert(0,str(session/'uk-insurance-QA-data'))
        spec=importlib.util.spec_from_file_location('followup_original_generator',session/'uk-insurance-QA-data/scripts/generate_motor.py')
        generation=importlib.util.module_from_spec(spec);spec.loader.exec_module(generation)
        docs={};packages=generation.packages(SimpleNamespace(run=runfolder,docs=docs))
        protected={(c['doc_file'],n) for g in rows(gold) for c in g['gold_citations'] for n in re.findall(r'\d+',str(c.get('page','')))}
        # These three old candidates failed only the original1500 capacity, not a quality gate.
        # Revalidate exact saved paid replies and all current checks; never replay or edit them.
        assert not state.get('d1500_cap_only_recovery')
        from src import providers
        from fast_campaign import SYSTEM
        from cloud.d2000.cap_only_recovery import recover as recover_cap
        excluded=rows(folder/'excluded.jsonl')
        cap= recover_cap(generation,providers,SYSTEM,runfolder,session,baseline,added,excluded,docs,protected,budget,quota)
        state['d1500_cap_only_recovery']=cap
        write(folder/'d1500_cap_only_recovery.json',cap);write(folder/'state.json',state)
        (folder/'train.jsonl').write_text(encoded(added))
        paid_start_records=1000+len(added)
        report.update(historical_cap_only_recovery=cap,initial_paid_phase_records=paid_start_records)
        value=plan(packages,state,json.loads((runfolder/'fast_unverified_v1/state.json').read_text()),baseline+added,
                   excluded,protected,original_remaining=0)
        verify_plan(value,packages)
        if not value['packages']:
            report['no_eligible_distinct_followup_packages']=True
        write(folder/'distinct_followup_v1_plan.json',value)
        source_hashes={}
        for name in ('followup_1988.py','distinct_followup.py','cap_only_recovery.py','saved_completion.py','kelly_generation.py'):
            source=Path(__file__).parent/name
            target=session/'cloud-adapter'/name
            if target.exists():
                prior=session/'cloud-adapter/source_before_distinct_followup'/name
                prior.parent.mkdir(parents=True,exist_ok=True);prior.write_bytes(target.read_bytes())
            target.write_bytes(source.read_bytes());source_hashes[name]=sha(source)
        report['method_source_sha256']=source_hashes
        predecessor=download(api,lease,6,'owner.json',work/'predecessor').read_bytes()
        assert hashlib.sha256(predecessor).hexdigest()==progress['writer']['owner_sha256']
        assert info(api,store).current_version_number==pins['checkpoint'] and info(api,lease).current_version_number==6
        claim=work/'claim';claim.mkdir();(claim/'predecessor_v6_owner.json').write_bytes(predecessor)
        write(claim/'handoff.json',{'predecessor_version':51,'terminal_status':'source_exhausted','checkpoint':pins['checkpoint'],
            'archive_sha256':pins['archive_sha256'],'prior_records':pins['records'],'plan_sha256':value['sha256'],
            'scope':'owner target1988 using only current approved documents; separately labelled new distinct-question tasks, no failed replay'})
        write(claim/'owner.json',{'authority':'owner_d2000_generation_20261109','platform':'kaggle','session':str(uuid.uuid4()),
            'predecessor_version':6,'predecessor_sha256':hashlib.sha256(predecessor).hexdigest(),'continuation_authority':'owner_target1988_existing_documents'})
        owner=storage.publish(claim,lease);assert owner['version']==7
        owner['owner_sha256']=sha(claim/'owner.json');write(base/'writer_receipt.json',owner)
        progress.update(writer=owner,distinct_followup={'mode':MODE,'plan_sha256':value['sha256'],'new_documents':0,
            'semantic_novelty_verified':False,'human_review_required':True})
        ctx={'base':base,'session':session,'run':runfolder,'manifest':manifest,'manifest_sha256':sha(mp),
            'progress':progress,'credit_available_usd':'20','resume_after_502_owner_authorized':True,
            'anchor':{'dataset':store,'version':pins['checkpoint'],'archive_sha256':manifest['archive_sha256'],'manifest_sha256':sha(mp)},
            'distinct_followup_plan':value,'distinct_followup_authorized_same_documents':True}
        expected=pins['checkpoint'];initial_successes=state['http_success_responses'];initial_requests=state['generation_requests']
        report.update(status='small_followup_start',writer_epoch=7,planned_packages=len(value['packages']),plan_sha256=value['sha256'],records=paid_start_records);save()
        for batch in range(3):
            run(ctx,max_packages=3 if batch==0 else 20,smoke=False,expected_version=expected,target_count=1988,platform='kaggle',self_imposed_rpd=150)
            saved=json.loads((base/'generation_receipt.json').read_text());expected=saved['checkpoint']['version']
            report.update(status=saved['status'],records=saved['records'],checkpoint=expected,remaining_packages=saved['eligible_unassigned_packages'],
                completed_batches=batch+1,kelly_credit=saved['kelly_credit']);save()
            assert sha(frozen)==frozen_sha and encoded(rows(folder/'train.jsonl')).startswith(initial)
            if saved['status']!='batch_complete':break
            if batch==0:
                latest=json.loads((folder/'state.json').read_text())
                if latest['http_success_responses']-initial_successes<3 or saved['records']<paid_start_records+3:
                    report['status']='FOLLOWUP_YIELD_GATE_STOPPED';save();break
                report['small_followup_gate_passed']=True;save()
        if (base/'export_receipt.json').exists():report['export']=json.loads((base/'export_receipt.json').read_text())
        # Every terminal state is reported truthfully; no target claim from a notebook status.
        fm=download(api,store,expected,'migration_manifest.json',work/'final');final=json.loads(fm.read_text());assert final['format']==1
        fa=download(api,store,expected,'checkpoint.bin',work/'final');restored=work/'restored';restored.mkdir();runner.load_archive(fa,final,restored)
        assert inventory(restored)==final['files']
        rf=restored/'uk-insurance-QA-data-local/production-v1/d2000_v1'
        assert sha(rf/'milestones/D1500/train.jsonl')==frozen_sha and encoded(rows(rf/'train.jsonl')).startswith(initial)
        from decimal import Decimal
        finalbudget=json.loads((rf/'kelly_credit.json').read_text())
        finalstate=json.loads((rf/'state.json').read_text())
        report.update(final_private_readback={'verified':True,'version':expected,'archive_sha256':final['archive_sha256'],'inventory_files':len(final['files'])},
            phase_requests=finalstate['generation_requests']-initial_requests,
            phase_saved_http_successes=finalstate['http_success_responses']-initial_successes,
            new_usage_cost_usd_conservative=str(sum((Decimal(e['charged_upper_usd']) for e in finalbudget['entries'][86:] if e['status']=='usage_recorded'),Decimal('0'))),
            outstanding_generation_reservations_usd=str(sum((Decimal(e['charged_upper_usd']) for e in finalbudget['entries'] if e['status']!='usage_recorded'),Decimal('0'))),
            actual_invoice_verified=False,target_reached=report['records']==1988)
        save()
    except Exception as e:
        report.update(status='STOPPED_SAFE',error_type=type(e).__name__,frames=[{'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)[-6:]])
        save()
    print(json.dumps(report))
