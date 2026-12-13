"""Code-only notebook for supported editor Import Notebook + SaveRun.

Missing current account evidence fails closed before completion requests.
"""
import argparse
import hashlib
import json
from pathlib import Path


def stage(output, account_evidence=None, platform='kaggle', enabled_workers=None, target_count=2000):
    from cloud.d2000.generate import milestone_target
    milestone_target(target_count)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    names=['cloud/d2000/generate.py','cloud/d2000/storage.py','cloud/d2000/checkpoint.py','cloud/d2000/recovery.py','cloud/d2000/policy.py','cloud/d1000/export.py','cloud/d1000/storage.py',
           'cloud/qa/state.py','cloud/qa/runner.py','cloud/qa/quality.py','cloud/qa/fast_campaign.py']
    files={name:Path(name).read_text() for name in names}
    for name,source in files.items():compile(source,name,'exec')
    root='/content/d2000_code' if platform=='colab' else '/kaggle/working/d2000_code'
    code="from pathlib import Path\nimport sys,json\np=Path("+repr(root)+");p.mkdir(exist_ok=True)\n"
    code+='files='+repr(files)+'\n'
    code+="for name,source in files.items():\n    dest=p/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(source)\nsys.path[:0]=[str(p),str(p/'cloud/qa')]\n"
    code+='account_evidence='+repr(account_evidence or {})+'\n'
    call='main(account_evidence=account_evidence, platform='+repr(platform)+', enabled_workers='+repr(enabled_workers)+', max_packages=5, smoke_only=True, target_count='+repr(target_count)+')'
    receipt_path='/content/d2000/generation_receipt.json' if platform=='colab' else '/kaggle/working/generation_receipt.json'
    code+="from cloud.d2000.generate import main\ntry:\n    "+call+"\nexcept Exception as error:\n    previous=Path("+repr(receipt_path)+")\n    saved=json.loads(previous.read_text()) if previous.exists() else {}\n    failure={'status':'generation_blocked','error_type':type(error).__name__,'reason':str(error) if isinstance(error,RuntimeError) else 'Preflight or preservation check failed; inspect only in private cloud runtime','persisted_progress':{k:saved[k] for k in ('records','new_records','generation_requests','http_success_responses','checkpoint') if k in saved}}\n    (p/'generation_failure.json').write_text(json.dumps(failure,indent=2))\n    print(json.dumps(failure))\n"
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},'cells':[
        {'cell_type':'markdown','metadata':{},'source':[f'# Isolated source generation: D{target_count}\nOwner stopped evaluation on 9 November 2026. CPU/private only; immediate source target {target_count}, campaign target 2000, original 1000 immutable. Existing secrets; no judging. Current account evidence and live catalogue/ledger preflight required.']},
        {'cell_type':'code','execution_count':None,'outputs':[],'metadata':{},'source':['%pip install -q kaggle==2.2.5 six groq==1.7.0 tiktoken==0.14.0 jsonschema\n']},
        {'cell_type':'code','execution_count':None,'outputs':[],'metadata':{},'source':code.splitlines(True)}]}
    (output/'generation.ipynb').write_text(json.dumps(nb,indent=2)+'\n')
    (output/'bootstrap.py').write_text(code)
    meta={'id':'scarletthe0116/uk-motor-qa-d2000','title':'uk-motor-qa-d2000','code_file':'generation.ipynb',
          'language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':False,'enable_internet':True,
          'dataset_sources':[],'competition_sources':[],'kernel_sources':[],'model_sources':[]}
    (output/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    receipt={'source_sha256':hashlib.sha256(code.encode()).hexdigest(),'files':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in files.items()},
             'target':target_count,'campaign_target':2000,'production_writes':False,'evaluation_writes':False,
             'account_evidence_supplied':bool(account_evidence),'cloud_launched':False}
    (output/'stage_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    parser.add_argument('--target-count',type=int,default=2000)
    print(json.dumps(stage(**vars(parser.parse_args())),indent=2))
