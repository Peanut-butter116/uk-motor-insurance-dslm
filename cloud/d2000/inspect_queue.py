"""Kaggle-only D2000 queue preparation. Contains no completion API dispatch.

Production/evaluation mounts are read-only. Output manifests, reservation unions
and IDs stay in private cloud output; only audit_receipt.json may be fetched.
"""
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time
from types import SimpleNamespace

from cloud.d2000.policy import MODELS, merge_ledgers, priority_policy
from cloud.d1000.export import ARCHIVE, HASHES, sha


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def main():
    assert Path('/kaggle/working').is_dir() and os.environ.get('KAGGLE_KERNEL_RUN_TYPE'), 'Cloud only'
    out = Path('/kaggle/working/d2000_queue'); out.mkdir(exist_ok=True)
    inputs = Path('/kaggle/input')
    manifest_path = next(p for p in inputs.rglob('migration_manifest.json')
                         if json.loads(p.read_text())['archive_sha256'] == ARCHIVE)
    manifest = json.loads(manifest_path.read_text())
    archive = manifest_path.parent/'checkpoint.bin'
    assert sha(archive) == ARCHIVE
    session = Path('/kaggle/working/d2000_source')
    session.mkdir(exist_ok=False)
    with tarfile.open(archive) as tar:
        tar.extractall(session, filter='data')
    for name, expected in manifest['files'].items():
        assert sha(session/name) == expected, 'Production checkpoint file changed'
    source = session/'uk-insurance-QA-data'
    run = session/'uk-insurance-QA-data-local/production-v1'
    sys.path.insert(0, str(source))
    def by_hash(key):
        name = next(n for n,h in manifest['files'].items() if h == HASHES[key])
        return [json.loads(x) for x in (session/name).read_text().splitlines() if x.strip()]
    verified, fast, gold = (by_hash(k) for k in ('verified','fast','gold'))
    assert (len(verified),len(fast)) == (462,538)
    rows = verified+fast
    assert len({r['example_id'] for r in rows}) == 1000
    assert all(r['provenance']['verification_status'] == 'unverified' for r in fast)
    original = by_hash('original')
    lookup = {r['example_id']:r for r in rows}
    assert all(lookup[r['example_id']] == r for r in original)
    spec = importlib.util.spec_from_file_location('original_generation',source/'scripts/generate_motor.py')
    generation = importlib.util.module_from_spec(spec); spec.loader.exec_module(generation)
    packages = generation.packages(SimpleNamespace(run=run, docs={}))
    old = json.loads((run/'state.json').read_text())
    accelerated = json.loads((run/'fast_unverified_v1/state.json').read_text())
    completed = {v['package_id'] for v in old['generation']}
    occupied = set(accelerated['jobs'])
    queue = [p for p in packages if p['document']['insurer']=='Hastings Direct'
             and p['id'] not in completed and p['id'] not in occupied]
    # New documents/other inherited insurer queues are not implicitly authorised.
    write(out/'source_queue.json', [{'package_id':p['id'],'source_id':p['document']['source_id'],
           'policy_id':p['document']['filename'],'insurer':p['document']['insurer']} for p in queue])
    eval_archive = next(inputs.rglob('artifacts.bin'))
    progress = json.loads((eval_archive.parent/'progress.json').read_text())
    assert sha(eval_archive) == progress['artifacts_sha256']
    reservation_summary = {}
    with tarfile.open(eval_archive) as tar:
        for provider in ('groq','gemini'):
            eval_ledger = json.loads(tar.extractfile('judge_runtime/provider_usage/'+provider+'.json').read())
            gen_ledger = json.loads((run/'provider_usage'/(provider+'.json')).read_text())
            try:
                merged = merge_ledgers(gen_ledger,eval_ledger)
                merge_status = 'exact_union'
            except ValueError:
                # Do not choose between differing historical reservations.
                # Preserve both sources and overcount for a read-only audit.
                # This conflicted audit MUST NOT become a dispatch ledger.
                write(out/'private_quota_audit'/(provider+'-generation-original.json'),gen_ledger)
                write(out/'private_quota_audit'/(provider+'-evaluation-original.json'),eval_ledger)
                merged = {'entries':gen_ledger['entries']+eval_ledger['entries'],
                          'blocked_until':max(gen_ledger.get('blocked_until',0),eval_ledger.get('blocked_until',0)),
                          'dispatch_ledger_usable':False}
                merge_status = 'conflicting_identities_both_originals_retained_generation_blocked'
            write(out/'private_quota_audit'/(provider+'.json'), merged)
            recent = [e for e in merged['entries'] if e['time'] > time.time()-86400]
            reservation_summary[provider] = {'generation_ledger_sha256':sha(run/'provider_usage'/(provider+'.json')),
                'merge_status':merge_status,
                'evaluation_ledger_sha256':hashlib.sha256(json.dumps(eval_ledger,sort_keys=True).encode()).hexdigest(),
                'blocked_until':merged['blocked_until'], 'requests_reserved_24h':len(recent),
                'conservative_reserved_tokens_24h':sum(e['quota_tokens'] for e in recent),
                'ledger_reset':False}
    policy = priority_policy(progress,'terminal_at_authenticated_prelaunch_check')
    write(out/'provider_priority_policy.json',policy)
    prompt_hash = hashlib.sha256(generation.TEACHER_PROMPT.encode()).hexdigest()
    baseline = {'schema':'d2000-nested-milestone/1','milestone':'D1000','records':1000,
        'source_version':319,'source_archive_sha256':ARCHIVE,'source_hashes':HASHES,
        'record_ids':[r['example_id'] for r in rows],
        'record_sha256':{r['example_id']:hashlib.sha256(json.dumps(r,sort_keys=True,ensure_ascii=False).encode()).hexdigest() for r in rows},
        'verification_counts':{'verified':462,'unverified':538},
        'generator_distribution':dict(collections.Counter(r['generation_model'] for r in rows)),
        'source_document_distribution':dict(collections.Counter(r['policy_id'] for r in rows)),
        'benchmark_sha256':HASHES['gold']}
    write(out/'milestones/D1000/manifest.json',baseline)
    pending = [j for j in accelerated['jobs'].values() if j['status'] not in
               ('completed','failed_structured_output')]
    completed_count = sum(j['status']=='completed' for j in accelerated['jobs'].values())
    observed_yield = len(fast)/max(1,completed_count)
    config = {'schema':'d2000-campaign/1','target':2000,'baseline_records':1000,
        'status':'waiting_evaluation_priority','models':MODELS,
        'milestones':[1000,1250,1500,1750,2000], 'generation_prompt_sha256':prompt_hash,
        'canonical_schema_sha256':sha(source/'config/dataset_schema.json'),
        'production_dataset':'scarletthe0116/uk-motor-qa-production-v1/319',
        'checkpoint_dataset':'scarletthe0116/uk-motor-qa-d2000-checkpoints',
        'final_dataset':'scarletthe0116/uk-motor-qa-d2000-training',
        'new_records_verification_status':'unverified','independent_llm_verification':False,
        'new_sources_allowed':False,'evaluation_mutations_allowed':False,
        'generation_enabled':False,'release_requires':'fresh evaluation completion, ledger and free-capacity audit; audited target-2000 dispatcher',
        'pending_assignments_replay_allowed':False,
        'batch_contract':'one coordinator; exclusive packages; durable reservation before dispatch; quiescent checkpoint/readback before next batch',
        'admission_contract':'original schema/source/citation/benchmark checks and full D1000 duplicate comparison; preserve every original field',
        'export_files':['uk_motor_qa_d2000.csv','uk_motor_qa_d2000.jsonl',
                        'uk_motor_qa_d2000_manifest.json','uk_motor_qa_d2000_quality_report.json']}
    write(out/'campaign_config.json',config)
    # Authentication/catalogue GETs may be unavailable on API-created versions.
    # Never claim a listing is current when secrets were not attached.
    catalogue = {'status':'not_checked_secrets_not_attached','completion_calls':0}
    try:
        from kaggle_secrets import UserSecretsClient
        import urllib.request
        result={}
        for provider,base in [('groq','https://api.groq.com/openai/v1'),
                              ('gemini','https://generativelanguage.googleapis.com/v1beta/openai')]:
            key=UserSecretsClient().get_secret(provider.upper()+'_API_KEY')
            req=urllib.request.Request(base+'/models',headers={'Authorization':'Bearer '+key})
            with urllib.request.urlopen(req,timeout=60) as response: data=json.load(response)
            names={v['id'].removeprefix('models/') for v in data.get('data',[])}
            result[provider]={m:m in names for p,m in MODELS.values() if p==provider}
        catalogue={'status':'authenticated_catalogues_checked','models':result,'completion_calls':0}
    except Exception as error:
        catalogue['error_type']=type(error).__name__
    write(out/'model_catalogue.json',catalogue)
    summary={'schema':'d2000-queue-audit/1','status':'waiting_evaluation_priority',
        'production_archive_sha256':ARCHIVE,'production_files_verified':len(manifest['files']),
        'starting_accepted':1000,'new_by_model':{m:0 for _,m in MODELS.values()},
        'combined_total':1000,'remaining_to_2000':1000,'generation_requests':0,
        'evaluation_judge_counts':progress['judge_counts'],'evaluation_archive_sha256':progress['artifacts_sha256'],
        'evaluation_responses':progress['responses_completed'],'shared_quota_policy':policy,
        'quota_audit':reservation_summary,'source_packages_remaining':len(queue),
        'source_queue_by_document':dict(collections.Counter(p['document']['filename'] for p in queue)),
        'source_queue_by_insurer':dict(collections.Counter(p['document']['insurer'] for p in queue)),
        'source_hard_max_candidates':4*len(queue),
        'historical_fast_accepted_per_completed_package':observed_yield,
        'descriptive_remaining_yield':len(queue)*observed_yield,
        'yield_warning':'Overlapping packages, deterministic exclusions and historical target cap make this a descriptive estimate, not guaranteed capacity.',
        'pending_or_unresolved_assignments_retained':len(pending),
        'generator_cache_files_preserved':sum(p.is_file() for p in (run/'provider_cache').rglob('*')),
        'd1000_unchanged':True,'frozen_gold_unchanged':True,'new_duplicate_exclusions':0,
        'manifest_version':'d2000-nested-milestone/1',
        'measured_new_generation_records_per_hour':None,'model_catalogue':catalogue,
        'new_source_documents_introduced':0,'production_dataset_writes':0,'evaluation_dataset_writes':0}
    write(out/'audit_receipt.json',summary)
    # Record all private queue file checksums; IDs and quota entries stay in cloud.
    write(out/'queue_checksums.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()})
    # Only temporary extracted copies are removed. Immutable input mounts and
    # original checkpoints are never modified; cloud output retains the queue.
    shutil.rmtree(session)
    print(json.dumps(summary))
