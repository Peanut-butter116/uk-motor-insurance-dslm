"""Read-only approved-evidence coverage audit. No provider or writer access."""
import collections
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import traceback
from types import SimpleNamespace


def main():
    assert Path('/kaggle/working').is_dir() and os.environ.get('KAGGLE_KERNEL_RUN_TYPE')
    out=Path('/kaggle/working/000_uncovered_evidence_audit.json')
    report={'schema':'approved-uncovered-evidence-audit/1','generation_calls':0,'ledger_writes':0,'new_documents':0}
    def sha(path):
        h=hashlib.sha256()
        with Path(path).open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
        return h.hexdigest()
    def rows(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    try:
        matches=[]
        for path in Path('/kaggle/input').rglob('migration_manifest.json'):
            value=json.loads(path.read_text())
            if value.get('archive_sha256')=='53c7b5ef2dcdd4896f7ce3a8af19e27ec5f52096cccb722bb6215ce175139085':matches.append((path,value))
        report['mounted_matching_manifests']=len(matches)
        if not matches:
            report['mounted_manifest_shapes']=[{'format':json.loads(p.read_text()).get('format'),'archive_sha256':json.loads(p.read_text()).get('archive_sha256'),'base_version':json.loads(p.read_text()).get('base',{}).get('version')} for p in Path('/kaggle/input').rglob('migration_manifest.json')]
            # Dataset attachment did not preserve the requested version. Never use it as542.
            from kaggle_secrets import UserSecretsClient
            try:
                key=UserSecretsClient().get_secret('KAGGLE_API_TOKEN')
            except Exception as missing:
                report['metadata_credential_available']=False
                report['metadata_credential_error_type']=type(missing).__name__
                raise RuntimeError('Exact-version read requires an existing attached metadata secret') from None
            os.environ['KAGGLE_API_TOKEN']=key
            from kaggle import api
            folder=Path('/kaggle/working/authenticated_coverage_input');folder.mkdir(exist_ok=False)
            for name in ('migration_manifest.json','checkpoint.bin'):
                api.dataset_download_file('scarletthe0116/uk-motor-qa-d2000-checkpoints/542',name,path=str(folder),quiet=True,force=True,unzip=True)
            exact=folder/'migration_manifest.json';value=json.loads(exact.read_text())
            assert sha(exact)=='71aad7594489143296f7c5f5a673ad99760102ac74caf76d017103b790018353'
            assert value['archive_sha256']=='53c7b5ef2dcdd4896f7ce3a8af19e27ec5f52096cccb722bb6215ce175139085'
            matches=[(exact,value)]
            report['snapshot_source']='authenticated_exact_version542_api'
            report['metadata_credential_available']=True
        assert all(sha(p)=='71aad7594489143296f7c5f5a673ad99760102ac74caf76d017103b790018353' for p,_ in matches)
        mp,manifest=matches[0]
        assert sha(mp)=='71aad7594489143296f7c5f5a673ad99760102ac74caf76d017103b790018353'
        archive=mp.parent/'checkpoint.bin';assert sha(archive)==manifest['archive_sha256']
        root=Path('/kaggle/working/coverage_source');root.mkdir(exist_ok=False)
        with tarfile.open(archive) as tar:tar.extractall(root,filter='data')
        for name,pin in manifest['files'].items():assert sha(root/name)==pin
        source=root/'uk-insurance-QA-data';run=root/'uk-insurance-QA-data-local/production-v1'
        sys.path.insert(0,str(source))
        from src import providers
        def forbidden(*args,**kwargs):raise RuntimeError('Coverage audit has no provider-call authority')
        providers.complete=forbidden;providers.transport=forbidden
        spec=importlib.util.spec_from_file_location('original_generation_coverage',source/'scripts/generate_motor.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        docs={};packages=[p for p in module.packages(SimpleNamespace(run=run,docs=docs)) if p['document']['insurer']=='Hastings Direct']
        code={name:inspect.getsource(getattr(module,name)) for name in ('packages','candidate')}
        folder=run/'d2000_v1';state=json.loads((folder/'state.json').read_text())
        data=rows(run/'data/final/train.jsonl')+rows(run/'fast_unverified_v1/train.jsonl')+rows(folder/'train.jsonl')
        assert len(data)==1656
        excluded=rows(folder/'excluded.jsonl')
        used={str(e['evidence_id']) for row in data for e in row.get('evidence_text',[]) if e.get('evidence_id')}
        used_texts={' '.join(e['text'].casefold().split()) for row in data for e in row.get('evidence_text',[]) if e.get('text')}
        gold=rows(root/'uk-insurance-dslm-data/data/gold/gold_v2.jsonl')
        protected={(c['doc_file'],n) for row in gold for c in row['gold_citations'] for n in re.findall(r'\d+',str(c.get('page','')))}
        example=packages[0]['evidence']
        report.update(source_records=1656,checkpoint=542,approved_packages=len(packages),
            evidence_container_type=type(example).__name__,used_evidence_ids=len(used),
            cap_only_exclusion_candidates=sum(e.get('reasons')==['target_capacity'] for e in excluded),
            code_functions=code)
        def units(p):
            ev=p['evidence']
            return list(ev.values()) if isinstance(ev,dict) else list(ev)
        first=units(packages[0])[0]
        report['evidence_item_type']=type(first).__name__
        if isinstance(first,dict):report['evidence_item_fields']=sorted(first)
        def uid(u):return str(u.get('evidence_id',u.get('id','')))
        if not isinstance(first,dict) or not uid(first):
            report['status']='STRUCTURE_ONLY_REVIEW_REQUIRED'
        else:
            old=json.loads((run/'state.json').read_text());fast=json.loads((run/'fast_unverified_v1/state.json').read_text())
            occupied={j['package_id'] for j in old['generation']}|set(fast['jobs'])
            remaining=[p for p in packages if p['id'] not in occupied and p['id'] not in state['jobs']]
            future_ids={uid(u) for p in remaining for u in units(p)}
            blocked={k for k,v in state['jobs'].items() if v.get('status') not in ('completed','excluded')}
            blocked.update(k for k,v in fast['jobs'].items() if v.get('status') not in ('completed','excluded'))
            blocked_pages={(p['document']['filename'],str(u['page'])) for p in packages if p['id'] in blocked for u in units(p)}
            completed={k for k,v in state['jobs'].items() if v.get('status')=='completed' and v.get('request_sha256')}
            excluded_json=json.dumps(excluded,ensure_ascii=False)
            candidates={}
            rejections=collections.Counter()
            for p in packages:
                if p['id'] not in completed:continue
                for u in units(p):
                    ident=uid(u);text=' '.join(str(u.get('text','')).casefold().split())
                    page=(p['document']['filename'],str(u.get('page','')))
                    reason=None
                    if not ident or len(ident)<12:reason='unstable_unit_id'
                    elif ident in used:reason='already_cited'
                    elif ident in future_ids:reason='belongs_to_remaining_queue'
                    elif ident in excluded_json:reason='already_attempted_evidence'
                    elif page in protected:reason='protected_benchmark_page'
                    elif page in blocked_pages:reason='uncertain_source_page'
                    elif len(text)<100 or len(text.split())<20:reason='too_short'
                    elif text in used_texts:reason='duplicate_evidence_text'
                    if reason:rejections[reason]+=1;continue
                    candidates[ident]={'source_id':p['document']['source_id'],'page':str(u['page']),
                                       'text_sha256':hashlib.sha256(text.encode()).hexdigest()}
            report.update(status='READ_ONLY_COVERAGE_AUDIT_PASSED',remaining_packages=len(remaining),
                unused_uncited_paragraph_units=len(candidates),unused_distinct_pages=len({(v['source_id'],v['page']) for v in candidates.values()}),
                unused_source_documents=len({v['source_id'] for v in candidates.values()}),
                rejections=dict(rejections),candidate_reference_sha256=hashlib.sha256(json.dumps(candidates,sort_keys=True).encode()).hexdigest(),
                limitation='Provisional at checkpoint542; recompute against latest data before generation. No semantic novelty or factual approval claimed.')
    except Exception as error:
        report.update(status='AUDIT_BLOCKED',error_type=type(error).__name__,frames=[{'function':f.name,'line':f.lineno} for f in traceback.extract_tb(error.__traceback__)[-5:]])
    out.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='code_functions'}))
