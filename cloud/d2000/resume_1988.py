"""Private CPU continuation of the exact completed D1500 source campaign.

No evaluation, GPU, new sources or training. Unknown sends are never replayed.
"""
import json
import os
from pathlib import Path
import time
import traceback
import uuid


def main(pins):
    from kaggle_secrets import UserSecretsClient
    secrets=UserSecretsClient()
    os.environ['KAGGLE_API_TOKEN']=secrets.get_secret('KAGGLE_API_TOKEN')
    os.environ['D2000_CLOUD_PLATFORM']='kaggle'
    from kaggle import api
    from cloud.d1000.export import HASHES, sha
    from cloud.d1000.storage import info
    from cloud.d2000.generate import download, rows, write, encoded
    from cloud.d2000.checkpoint import inventory
    from cloud.d2000.storage import cloud_root, publish
    from cloud.d2000.kelly_quarantine import verify
    from cloud.d2000.kelly_generation import run, continuation_envelope
    from cloud.d2000.recovery import validate_completed_kelly_handoff
    import runner
    base=cloud_root('kaggle');work=base/'resume1988';work.mkdir(exist_ok=False)
    report={'schema':'d1988-continuation/1','target':1988,'initial_records':1500,
            'owner_credit_ceiling_usd':'20','existing_credit_only':True,
            'gpu':False,'training_calls':0,'judging_calls':0,'new_sources':0,'status':'preflight'}
    receipt_path=base/'000_resume1988_run.json'
    def save():write(receipt_path,report)
    save()
    try:
        for slug in ('uk-motor-qa-d2000','uk-motor-d1000-train-eval','uk-motor-qa-resume'):
            assert api.kernels_status('scarletthe0116/'+slug).status.name in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED')
        store='scarletthe0116/uk-motor-qa-d2000-checkpoints'
        exports='scarletthe0116/uk-motor-qa-d2000-training'
        lease='scarletthe0116/uk-motor-qa-d2000-writer-v1'
        for ds,version in ((store,447),(exports,1),(lease,3)):
            meta=info(api,ds);assert meta.is_private and meta.current_version_number==version
        incoming=work/'incoming'
        pp=download(api,store,447,'progress.json',incoming);assert sha(pp)==pins['progress_sha256']
        progress=json.loads(pp.read_text())
        mp=download(api,store,447,'migration_manifest.json',incoming);assert sha(mp)==pins['manifest_sha256']
        manifest=json.loads(mp.read_text());assert manifest['format']==1 and manifest['archive_sha256']==pins['archive_sha256']
        archive=download(api,store,447,'checkpoint.bin',incoming)
        session=work/'session';session.mkdir();runner.load_archive(archive,manifest,session)
        assert inventory(session)==manifest['files']
        runfolder=session/'uk-insurance-QA-data-local/production-v1'
        folder=runfolder/'d2000_v1'
        state=json.loads((folder/'state.json').read_text());budget=json.loads((folder/'kelly_credit.json').read_text())
        quota=json.loads((runfolder/'provider_usage/kelly.json').read_text())
        assert verify(state,budget,quota,runfolder/'provider_cache/kelly')==1
        assert sha(runfolder/'data/final/train.jsonl')==HASHES['verified']
        assert sha(runfolder/'fast_unverified_v1/train.jsonl')==HASHES['fast']
        assert sha(session/'uk-insurance-dslm-data/data/gold/gold_v2.jsonl')==HASHES['gold']
        baseline=rows(runfolder/'data/final/train.jsonl')+rows(runfolder/'fast_unverified_v1/train.jsonl')
        added=rows(folder/'train.jsonl');assert len(baseline)==1000 and len(added)==500
        frozen=folder/'milestones/D1500/train.jsonl';frozen_sha=sha(frozen)
        assert frozen_sha==__import__('hashlib').sha256(encoded(baseline+added).encode()).hexdigest()
        continuation_envelope(budget,'20')  # No dispatch if retained holds do not fit.
        # Live catalogue/prices must still match the original approved model/rates.
        import urllib.request
        from cloud.d2000.kelly_http import NoRedirect
        opener=urllib.request.build_opener(NoRedirect());key=secrets.get_secret('KELLY_API')
        def get(path,auth=True):
            req=urllib.request.Request('https://ai.kelly.cloud'+path,headers={'Authorization':'Bearer '+key} if auth else {})
            with opener.open(req,timeout=30) as response:return json.load(response)
        catalogue=get('/v1/models');assert any(p['id']=='grok-4.6' for p in catalogue['data'])
        pricing=get('/api/pricing',False)
        price=next(p for p in pricing['data'] if p.get('model_name')=='grok-4.6')
        assert pricing['success'] and price['quota_type']==0 and price['enable_groups']
        assert all(pricing['group_ratio'][g]==1 for g in price['enable_groups'])
        assert abs(price['model_ratio']*2-2)<1e-9 and abs(price['model_ratio']*2*price['completion_ratio']-6)<1e-9
        owner_path=download(api,lease,3,'owner.json',work/'predecessor')
        predecessor=owner_path.read_bytes()
        proof=validate_completed_kelly_handoff(progress,state,budget,predecessor,3,447)
        assert info(api,store).current_version_number==447 and info(api,lease).current_version_number==3
        claim=work/'writer_claim';claim.mkdir()
        (claim/'predecessor_v3_owner.json').write_bytes(predecessor)
        write(claim/'handoff_receipt.json',proof)
        write(claim/'owner.json',{'authority':'owner_d2000_generation_20261109','platform':'kaggle',
            'session':str(uuid.uuid4()),'continuation_authority':'owner_resume_1988_20261118',
            'predecessor_version':3,'predecessor_sha256':proof['predecessor_sha256']})
        report['status']='writer_handoff_intent';save()
        writer=publish(claim,lease)
        assert writer['version']==4
        writer['owner_sha256']=sha(claim/'owner.json');write(base/'writer_receipt.json',writer)
        report.update(status='small_batch_start',writer_epoch=4,full_inventory_verified=len(manifest['files']),
                      new_calls=0,records=1500);save()
        ctx={'base':base,'session':session,'run':runfolder,'manifest':manifest,'manifest_sha256':sha(mp),
             'progress':progress,'credit_available_usd':'20','anchor':{'dataset':store,'version':447,
                'archive_sha256':manifest['archive_sha256'],'manifest_sha256':sha(mp)}}
        expected=447;initial_successes=state['http_success_responses'];initial_requests=state['generation_requests']
        for batch in range(8):
            before=json.loads((folder/'state.json').read_text())
            run(ctx,max_packages=3 if batch==0 else 20,smoke=False,expected_version=expected,target_count=1988,platform='kaggle')
            saved=json.loads((base/'generation_receipt.json').read_text())
            expected=saved['checkpoint']['version']
            after=json.loads((folder/'state.json').read_text())
            assert sha(frozen)==frozen_sha
            assert verify(after,json.loads((folder/'kelly_credit.json').read_text()),json.loads((runfolder/'provider_usage/kelly.json').read_text()),runfolder/'provider_cache/kelly')==1
            report.update(status=saved['status'],records=saved['records'],checkpoint=expected,
                completed_batches=batch+1,new_calls=after['generation_requests']-initial_requests,
                new_http_successes=after['http_success_responses']-initial_successes,
                kelly_credit=saved['kelly_credit'],continuation_credit=json.loads((folder/'kelly_credit.json').read_text()).get('continuation_20261118'),
                retained_unknown_hold_usd='6',frozen_d1500_sha256=frozen_sha,remaining_packages=saved['eligible_unassigned_packages'])
            save()
            if after.get('active') or after.get('kelly_active') or after.get('blocked_providers'):
                break
            if saved['status'] in ('target_reached','source_exhausted','kelly_quota_wait','kelly_blocked'):
                break
            assert saved['status']=='batch_complete'
            if batch==0:
                assert 3 <= after['http_success_responses']-before['http_success_responses'] <= 9 and saved['records']>=1505
                assert after['generation_requests']-before['generation_requests']==after['http_success_responses']-before['http_success_responses']
                report['small_live_recovery_passed']=True;save()
            assert info(api,store).current_version_number==expected
        if (base/'export_receipt.json').exists():report['export']=json.loads((base/'export_receipt.json').read_text())
        report['final_generation_status']=report['status'];save()
        if report['status'] in ('target_reached','source_exhausted','kelly_quota_wait','batch_complete'):
            # Separate immutable readback, not a count-only completion claim.
            verification=work/'final_readback';verification.mkdir()
            last=download(api,store,expected,'migration_manifest.json',verification)
            final_manifest=json.loads(last.read_text());assert final_manifest['format']==1
            last_archive=download(api,store,expected,'checkpoint.bin',verification)
            restored=verification/'session';restored.mkdir()
            runner.load_archive(last_archive,final_manifest,restored)
            assert inventory(restored)==final_manifest['files']
            restored_run=restored/'uk-insurance-QA-data-local/production-v1'
            restored_folder=restored_run/'d2000_v1'
            final_added=rows(restored_folder/'train.jsonl')
            assert len(final_added)+1000==report['records'] and encoded(final_added).startswith(encoded(added))
            assert sha(restored_folder/'milestones/D1500/train.jsonl')==frozen_sha
            assert verify(json.loads((restored_folder/'state.json').read_text()),
                json.loads((restored_folder/'kelly_credit.json').read_text()),
                json.loads((restored_run/'provider_usage/kelly.json').read_text()),restored_run/'provider_cache/kelly')==1
            report['final_private_readback']={'version':expected,'inventory_files':len(final_manifest['files']),
                'archive_sha256':final_manifest['archive_sha256'],'verified':True,'frozen_d1500_preserved':True}
            save()
    except Exception as error:
        if 'folder' in locals() and (folder/'state.json').exists():
            latest=json.loads((folder/'state.json').read_text())
            report['new_calls']=latest.get('generation_requests',167)-167
            report['new_http_successes']=latest.get('http_success_responses',166)-166
            report['records']=1000+len(rows(folder/'train.jsonl'))
            report['active_or_uncertain']=bool(latest.get('active') or latest.get('kelly_active') or latest.get('blocked_providers'))
        report.update(status='STOPPED_SAFE',error_type=type(error).__name__,
            frames=[{'function':f.name,'line':f.lineno} for f in traceback.extract_tb(error.__traceback__)[-6:]])
        save()
    print(json.dumps(report))
