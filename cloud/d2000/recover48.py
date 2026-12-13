"""Recover one saved v48 reply privately, then continue untouched approved packages."""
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


def main():
    from kaggle_secrets import UserSecretsClient
    os.environ['KAGGLE_API_TOKEN']=UserSecretsClient().get_secret('KAGGLE_API_TOKEN')
    os.environ['D2000_CLOUD_PLATFORM']='kaggle'
    from kaggle import api
    import requests
    # Retry only idempotent metadata GETs. Publication and model sends are NEVER retried here.
    import cloud.d1000.storage as oldstorage
    import cloud.d2000.storage as storage
    original_info=oldstorage.info
    def read_info(*args,**kwargs):
        for attempt in range(3):
            try:return original_info(*args,**kwargs)
            except (requests.exceptions.ConnectionError,requests.exceptions.Timeout):
                if attempt==2:raise
                time.sleep(2*(attempt+1))
    oldstorage.info=storage.info=read_info
    from cloud.d1000.export import HASHES,sha
    from cloud.d2000.generate import download,rows,encoded,write,preserved,duplicate
    from cloud.d2000.checkpoint import inventory,apply_delta
    from cloud.d2000.kelly_quarantine import verify
    from cloud.d2000.kelly_generation import settle_credit,continuation_envelope,run
    from cloud.d2000.saved_completion import validate_saved_completion
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    import runner
    base=Path('/kaggle/working');assert os.environ.get('KAGGLE_KERNEL_RUN_TYPE')
    work=base/'recover48';work.mkdir(exist_ok=False)
    report={'schema':'d1988-saved-v48-recovery/1','status':'preflight','target':1988,'gpu':False,
            'recovery_model_calls':0,'training_calls':0,'judging_calls':0,'unknowns_replayed':0}
    def save():write(base/'000_recovery48_run.json',report)
    save()
    try:
        store='scarletthe0116/uk-motor-qa-d2000-checkpoints';lease='scarletthe0116/uk-motor-qa-d2000-writer-v1'
        # Fresh public price guard; no provider generation or credential transfer.
        import urllib.request
        from cloud.d2000.kelly_http import NoRedirect
        with urllib.request.build_opener(NoRedirect()).open('https://ai.kelly.cloud/api/pricing',timeout=30) as response:pricing=json.load(response)
        rate=next(x for x in pricing['data'] if x.get('model_name')=='grok-4.6')
        assert pricing['success'] and rate['quota_type']==0 and rate['enable_groups']
        assert all(pricing['group_ratio'][g]==1 for g in rate['enable_groups'])
        assert abs(rate['model_ratio']*2-2)<1e-9 and abs(rate['model_ratio']*2*rate['completion_ratio']-6)<1e-9
        assert read_info(api,store).is_private and read_info(api,store).current_version_number==598
        assert read_info(api,lease).current_version_number==5 and read_info(api,lease).is_private
        assert read_info(api,'scarletthe0116/uk-motor-qa-d2000-training').current_version_number==2
        for notebook in ('uk-motor-qa-d2000','uk-motor-d1000-train-eval','uk-motor-qa-resume'):
            assert api.kernels_status('scarletthe0116/'+notebook).status.name in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED')
        mp=download(api,store,542,'migration_manifest.json',work/'anchor')
        assert sha(mp)=='71aad7594489143296f7c5f5a673ad99760102ac74caf76d017103b790018353'
        full=json.loads(mp.read_text());archive=download(api,store,542,'checkpoint.bin',work/'anchor')
        session=work/'session';session.mkdir();runner.load_archive(archive,full,session)
        dm=download(api,store,598,'migration_manifest.json',work/'latest');delta=json.loads(dm.read_text())
        assert delta['format']==2 and delta['base']['version']==542
        da=download(api,store,598,'checkpoint.bin',work/'latest');apply_delta(da,delta,full,session)
        progress=json.loads(download(api,store,598,'progress.json',work/'latest').read_text())
        assert progress['records']==1748 and progress['generation_requests']==237 and progress['http_success_responses']==234
        assert progress['writer']['version']==5 and progress['status']=='running'
        folder=session/'uk-insurance-QA-data-local/production-v1/d2000_v1';runfolder=folder.parent
        state=json.loads((folder/'state.json').read_text());budget=json.loads((folder/'kelly_credit.json').read_text())
        quota_path=runfolder/'provider_usage/kelly.json';quota=json.loads(quota_path.read_text())
        assert sha(folder/'state.json')=='cb3b3e9db6227b23b0a3bfbb3562097457b25b60a787841ef4cae824cdd680f5'
        assert sha(folder/'kelly_credit.json')=='4542e1e25bdce2ca343cc50ac7804b4928150efed03fd781ae5a3c8a04d24e6e'
        active=state['kelly_active'];assert active=={'request_sha256':'6dae67c68905b38539595341b28c83a79bbaa73076c64743bafa9b24f3ee9f05','budget_index':155,'quota_index':155}
        assert state['active']['package_id'] in state['jobs'] and not state['blocked_providers']
        assert len(budget['entries'])==156 and verify(state,budget,quota,runfolder/'provider_cache/kelly')==2
        baseline=rows(runfolder/'data/final/train.jsonl')+rows(runfolder/'fast_unverified_v1/train.jsonl')
        added=rows(folder/'train.jsonl');excluded=rows(folder/'excluded.jsonl');initial=encoded(added)
        assert len(baseline)==1000 and len(added)==748
        assert sha(runfolder/'data/final/train.jsonl')==HASHES['verified'] and sha(runfolder/'fast_unverified_v1/train.jsonl')==HASHES['fast']
        frozen=folder/'milestones/D1500/train.jsonl';frozen_sha=sha(frozen)
        assert frozen_sha=='15bf087fe912519e36228da0d946881302eefc64a55fb6a6781f6eb63350abf2'
        goldfile=session/'uk-insurance-dslm-data/data/gold/gold_v2.jsonl';assert sha(goldfile)==HASHES['gold']
        sys.path[:0]=[str(session/'uk-insurance-QA-data')]
        from src import providers
        from src.common import norm
        from src.response_contracts import contract
        from fast_campaign import SYSTEM,technical_reasons
        def forbidden(*a,**kw):raise RuntimeError('No provider calls during recovery')
        original_transport=providers.transport;providers.transport=forbidden
        spec=importlib.util.spec_from_file_location('recovery48_original_generator',session/'uk-insurance-QA-data/scripts/generate_motor.py')
        generation=importlib.util.module_from_spec(spec);spec.loader.exec_module(generation)
        docs={};packages=generation.packages(SimpleNamespace(run=runfolder,docs=docs))
        package=next(p for p in packages if p['id']==state['active']['package_id'])
        assert package['document']['insurer']=='Hastings Direct'
        _,schema=contract('teacher',generation.TEACHER_PROMPT)
        messages=[{'role':'system','content':SYSTEM},{'role':'user','content':generation.TEACHER_PROMPT+package['context']}]
        body={'model':'grok-4.6','messages':messages,'temperature':0,'max_tokens':4096,'stream':False,'response_format':{'type':'json_object'}}
        ident=providers.digest({'provider':'kelly','body':body,'schema':schema,'stage':'fast_generation_unverified_v1'})
        req=ApiListKernelSessionOutputRequest();req.user_name='scarletthe0116';req.kernel_slug='d1500-reviewed-training-20261111';req.version_label='v48';req.page_size=100
        prefix='resume1988_after502/session/uk-insurance-QA-data-local/production-v1/'
        wanted={'terminal':'000_resume1988_run.json','quota':prefix+'provider_usage/kelly.json',
                'raw':prefix+'provider_cache/kelly/'+active['request_sha256']+'.raw.json',
                'canonical':prefix+'provider_cache/kelly/'+ident+'.json',
                'attempts':prefix+'provider_cache/kelly/'+ident+'.attempts.json'}
        fetched={}
        with api.build_kaggle_client() as client:
            for _ in range(300):
                page=client.kernels.kernels_api_client.list_kernel_session_output(req)
                for f in page.files or []:
                    for key,name in wanted.items():
                        if f.file_name==name:
                            response=requests.get(f.url,timeout=45);response.raise_for_status()
                            target=work/'v48_saved'/key;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(response.content)
                            fetched[key]=target
                if len(fetched)==len(wanted):break
                if not page.next_page_token:break
                req.page_token=page.next_page_token;time.sleep(1)
        assert set(fetched)==set(wanted)
        assert json.loads(fetched['terminal'].read_text())['status']=='STOPPED_SAFE'
        raw=json.loads(fetched['raw'].read_text());canonical=json.loads(fetched['canonical'].read_text())
        history=json.loads(fetched['attempts'].read_text());localquota=json.loads(fetched['quota'].read_text())
        assert sha(fetched['quota'])=='5c7037c92f11f2b351695c40a112ffde857c83bd46c1cdac591723a7ab42484d'
        assert sha(fetched['raw'])=='6834ffdf9071aa7bc90d5e2dbf3afbfef41cc408bf5b0a8709abd5a571fde728'
        assert localquota['entries'][:155]==quota['entries'][:155] and len(localquota['entries'])==156
        assert localquota['blocked_until']==quota['blocked_until']
        proof=validate_saved_completion(providers,body,raw,canonical,history,localquota['entries'][155],budget['entries'][155],schema,active)
        # Preserve the old intent and reservation as an immutable recovery receipt.
        write(folder/'recovery48_before.json',{'state':state,'budget':budget,'quota':quota,'proof':proof,
            'source_version':48,'source_checkpoint':598,'raw_file_sha256':sha(fetched['raw'])})
        cache=runfolder/'provider_cache/kelly'
        for key,name in [('raw',active['request_sha256']+'.raw.json'),('canonical',ident+'.json'),('attempts',ident+'.attempts.json')]:
            target=cache/name
            if target.exists() and key!='attempts':assert target.read_bytes()==fetched[key].read_bytes()
            if key=='attempts' and target.exists():
                prior=json.loads(target.read_text());assert prior[:-1]==history[:-1] and prior[-1]['request_sha256']==history[-1]['request_sha256'] and prior[-1]['status']=='in_flight'
            target.write_bytes(fetched[key].read_bytes())
        write(quota_path,localquota)
        settle_credit(budget['entries'][155],raw['usage'])
        state['http_success_responses']+=1
        total=state['usage']['kelly']
        for k in ('prompt_tokens','completion_tokens','total_tokens'):total[k]+=raw['usage'][k]
        total['reasoning_tokens']+=raw['usage'].get('completion_tokens_details',{}).get('reasoning_tokens',0)
        import jsonschema
        dataset_schema=json.loads((session/'uk-insurance-QA-data/config/dataset_schema.json').read_text())
        protected={(c['doc_file'],n) for g in rows(goldfile) for c in g['gold_citations'] for n in re.findall(r'\d+',str(c.get('page','')))}
        accepted=0
        for item in canonical['answer']['records']:
            row=None;state['raw_examples']+=1
            try:
                row=generation.candidate(package,item,canonical)
                row.update(validation_status='schema_checked',validation_method='deterministic_only_no_independent_verification')
                row['provenance'].update(verification_status='unverified',generation_campaign='d1988_kelly_v1',generator_worker='kelly_grok_46')
                jsonschema.validate(row,dataset_schema);state['schema_compliant_examples']+=1
                combined=preserved(baseline,added)
                reasons=technical_reasons(row,docs,session/'uk-insurance-dslm-data',{norm(r['question']) for r in combined},protected)
                if duplicate(row['question'],combined):reasons.append('near_duplicate_question')
                if row['example_id'] in {r['example_id'] for r in combined}:reasons.append('duplicate_id')
                if len(combined)>=1988:reasons.append('target_capacity')
            except (ValueError,KeyError,TypeError,jsonschema.ValidationError):reasons=['candidate_schema_failure']
            if reasons:excluded.append({'package_id':package['id'],'row':row,'item':item,'reasons':sorted(set(reasons))})
            else:added.append(row);accepted+=1
        state['jobs'][package['id']].update(status='completed',request_sha256=canonical['request_sha256'],response_sha256=canonical['response_sha256'])
        state.pop('active');state.pop('kelly_active');state['status']='batch_complete'
        assert state['generation_requests']==237 and state['http_success_responses']==235 and verify(state,budget,localquota,cache)==2
        assert encoded(added).startswith(initial) and sha(frozen)==frozen_sha
        continuation_envelope(budget,'20')
        for row in baseline+added:jsonschema.validate(row,dataset_schema)
        write(folder/'state.json',state);write(folder/'kelly_credit.json',budget)
        (folder/'train.jsonl').write_text(encoded(added));(folder/'excluded.jsonl').write_text(encoded(excluded))
        report.update(status='saved_reply_validated',records=len(baseline)+len(added),recovered_candidates=proof['records'],recovered_records=accepted,
                      saved_completion_proof=proof,retained_unknown_holds_usd='12');save()
        predecessor=download(api,lease,5,'owner.json',work/'predecessor').read_bytes()
        assert hashlib.sha256(predecessor).hexdigest()==progress['writer']['owner_sha256']
        assert read_info(api,store).current_version_number==598 and read_info(api,lease).current_version_number==5
        claim=work/'claim';claim.mkdir();(claim/'predecessor_v5_owner.json').write_bytes(predecessor)
        write(claim/'recovery48_handoff.json',report)
        write(claim/'owner.json',{'authority':'owner_d2000_generation_20261109','platform':'kaggle','session':str(uuid.uuid4()),
            'predecessor_version':5,'predecessor_sha256':hashlib.sha256(predecessor).hexdigest(),'continuation_authority':'owner_resume_1988_saved_reply_recovery'})
        owner=storage.publish(claim,lease);assert owner['version']==6
        owner['owner_sha256']=sha(claim/'owner.json');write(base/'writer_receipt.json',owner)
        for name in ('recover48.py','saved_completion.py'):
            (session/'cloud-adapter'/name).write_text((Path(__file__).parent/name).read_text())
        fullstage=work/'recovered_full';fullstage.mkdir();newmanifest=runner.snapshot(session,fullstage)
        progress.update(status='batch_complete',writer=owner,records=1000+len(added),new_records=len(added),
            generation_requests=237,http_success_responses=235,checkpoint_format=1,
            kelly_credit={'ceiling_usd':'33','committed_upper_usd':str(sum(__import__('decimal').Decimal(e['charged_upper_usd']) for e in budget['entries'])),
                          'requests':len(budget['entries']),'unknown_requests':2},recovery48=proof)
        write(fullstage/'progress.json',progress)
        cp=storage.publish(fullstage,store);expected=cp['version'];assert expected==599
        ctx={'base':base,'session':session,'run':runfolder,'manifest':newmanifest,'manifest_sha256':sha(fullstage/'migration_manifest.json'),
            'progress':progress,'credit_available_usd':'20','resume_after_502_owner_authorized':True,
            'anchor':{'dataset':store,'version':599,'archive_sha256':newmanifest['archive_sha256'],'manifest_sha256':sha(fullstage/'migration_manifest.json')}}
        providers.transport=original_transport
        report.update(status='recovered_private_readback_verified',checkpoint=expected,writer_epoch=6);save()
        for batch in range(3):
            run(ctx,max_packages=20,smoke=False,expected_version=expected,target_count=1988,platform='kaggle',self_imposed_rpd=150)
            saved=json.loads((base/'generation_receipt.json').read_text());expected=saved['checkpoint']['version']
            report.update(status=saved['status'],checkpoint=expected,records=saved['records'],remaining_packages=saved['eligible_unassigned_packages'],
                          kelly_credit=saved['kelly_credit'],completed_batches=batch+1);save()
            assert sha(frozen)==frozen_sha
            if saved['status']!='batch_complete':break
        if (base/'export_receipt.json').exists():report['export']=json.loads((base/'export_receipt.json').read_text())
        if report['status'] in ('target_reached','source_exhausted','batch_complete','kelly_quota_wait'):
            m=download(api,store,expected,'migration_manifest.json',work/'final_readback');value=json.loads(m.read_text());assert value['format']==1
            a=download(api,store,expected,'checkpoint.bin',work/'final_readback');restored=work/'restored';restored.mkdir();runner.load_archive(a,value,restored)
            assert inventory(restored)==value['files']
            rf=restored/'uk-insurance-QA-data-local/production-v1/d2000_v1'
            assert sha(rf/'milestones/D1500/train.jsonl')==frozen_sha
            assert encoded(rows(rf/'train.jsonl')).startswith(initial)
            report['final_private_readback']={'verified':True,'version':expected,'inventory_files':len(value['files']),'archive_sha256':value['archive_sha256']}
            save()
    except Exception as e:
        report.update(status='STOPPED_SAFE',error_type=type(e).__name__,frames=[{'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)[-6:]])
        save()
    print(json.dumps(report))
