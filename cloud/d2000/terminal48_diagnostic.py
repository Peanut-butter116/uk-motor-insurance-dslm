"""Metadata and private hosted-file diagnostic only. Never dispatch generation."""
import hashlib
import json
import os
from pathlib import Path
import time
import traceback


def main():
    from kaggle_secrets import UserSecretsClient
    os.environ['KAGGLE_API_TOKEN']=UserSecretsClient().get_secret('KAGGLE_API_TOKEN')
    from kaggle import api
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    import requests
    out=Path('/kaggle/working/000_terminal48_diagnostic.json')
    work=Path('/kaggle/working/terminal48_private_diagnostic');work.mkdir(exist_ok=False)
    report={'schema':'terminal48-private-diagnostic/1','generation_calls':0,'ledger_writes':0,'gpu':False,'source_notebook_version':48}
    def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    try:
        # CLI terminal status for v48 was observed before this diagnostic was submitted.
        # The latest notebook-status endpoint now describes this diagnostic, not v48.
        req=ApiListKernelSessionOutputRequest();req.user_name='scarletthe0116';req.kernel_slug='d1500-reviewed-training-20261111';req.version_label='v48';req.page_size=100
        index={};pages=0
        with api.build_kaggle_client() as client:
            while True:
                page=client.kernels.kernels_api_client.list_kernel_session_output(req);pages+=1
                for f in page.files or []:index[f.file_name]=f
                if not page.next_page_token:break
                assert pages<300
                req.page_token=page.next_page_token;time.sleep(1)
        report['output_files_indexed']=len(index)
        prefix='resume1988_after502/session/uk-insurance-QA-data-local/production-v1/'
        def read(name):
            assert name in index
            response=requests.get(index[name].url,timeout=45);response.raise_for_status()
            target=work/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(response.content)
            return response.json()
        predecessor=read('000_resume1988_run.json')
        assert predecessor['status']=='STOPPED_SAFE' and predecessor['initial_records']==1656 and predecessor['target']==1988
        report['predecessor_terminal_receipt_verified']=True
        required=[prefix+'d2000_v1/state.json',prefix+'d2000_v1/kelly_credit.json',prefix+'provider_usage/kelly.json']
        if not all(n in index for n in required):
            report.update(status='PATH_REVIEW_REQUIRED',matching_state_paths=[n for n in index if n.endswith('/d2000_v1/state.json')])
        else:
            state,budget,quota=(read(n) for n in required)
            report['local_file_sha256']={n:hashlib.sha256((work/n).read_bytes()).hexdigest() for n in required}
            train_response=requests.get(index[prefix+'d2000_v1/train.jsonl'].url,timeout=45);train_response.raise_for_status()
            report.update(local_status=state.get('status'),requests=state['generation_requests'],saved_http_successes=state['http_success_responses'],
                          local_rows=sum(bool(x.strip()) for x in train_response.text.splitlines())+1000,
                          active_assignment_present=bool(state.get('active')),blocked_providers=state.get('blocked_providers',{}))
            active=state.get('kelly_active');report['active_request_present']=bool(active)
            if active:
                ident=active['request_sha256'];entry=budget['entries'][active['budget_index']]
                assert entry['request_sha256']==ident and quota['entries'][active['quota_index']]['request_sha256']==ident
                rawname=prefix+'provider_cache/kelly/'+ident+'.raw.json'
                errorname=prefix+'provider_cache/kelly/'+ident+'.http_error.json'
                report['pending']={'request_sha256':ident,'budget_index':active['budget_index'],'quota_index':active['quota_index'],
                    'budget_status':entry['status'],'reservation_upper_usd':entry['charged_upper_usd'],
                    'raw_response_present':rawname in index,'http_error_present':errorname in index}
                if rawname in index:
                    raw=read(rawname);choice=raw.get('choices',[{}])[0];message=choice.get('message',{})
                    report['pending'].update(raw_file_sha256=hashlib.sha256((work/rawname).read_bytes()).hexdigest(),
                        response_model=raw.get('model'),finish_reason=choice.get('finish_reason'),refusal_present=bool(message.get('refusal')),
                        usage=raw.get('usage'),response_digest=digest(raw))
                    try:
                        answer=json.loads(message.get('content',''));report['pending']['records_in_raw']=len(answer['records'])
                    except (ValueError,KeyError,TypeError):report['pending']['records_in_raw']=None
                if errorname in index:
                    err=read(errorname);report['pending']['http_error']={k:err[k] for k in ('http_status','raw_response_sha256','raw_response_bytes','raw_response_saved') if k in err}
            report.update(status='HOSTED_READ_ONLY_DIAGNOSTIC_COMPLETE',retained_reservations_unchanged=True,unknowns_replayed=0)
    except Exception as e:
        report.update(status='DIAGNOSTIC_BLOCKED',error_type=type(e).__name__,frames=[{'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)[-5:]])
    out.write_text(json.dumps(report,indent=2));print(json.dumps(report))
