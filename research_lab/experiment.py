"""Freeze existing private evaluation and stage the unchanged CUDA worker."""
import argparse
import json
from pathlib import Path
import shutil
from experiments import core
from research_lab.backend import private_path, fingerprint
from research_lab.datasets import SIZES, D1500_SIZES, validate_sizes, build_nested

EVALUATION_FILES = ('gold.jsonl','tasks.jsonl','contexts.jsonl','chunks.jsonl')


def baseline():
    return json.loads((core.ROOT/'reports/d1000_final/run_receipt.json').read_text())


def freeze(root, output, sizes=SIZES):
    sizes = validate_sizes(sizes)
    root = private_path(root)
    gold = core.rows(root/'evaluation/gold.jsonl'); tasks = core.rows(root/'evaluation/tasks.jsonl')
    if len(gold) != 76 or sum(g['answerable'] for g in gold) != 67: raise ValueError('Frozen motor population differs')
    if len(tasks) != 152 or {t['qid'] for t in tasks} != {g['id'] for g in gold}: raise ValueError('Unmatched test tasks')
    if any({t['mode'] for t in tasks if t['qid']==g['id']} != {'closedbook','openbook'} for g in gold):
        raise ValueError('Every question requires the same two evidence conditions')
    config = json.loads((core.ROOT/'cloud/d1000/config.json').read_text())
    provenance = baseline()
    # Latest checkpoint readback must independently bind this exact restore.
    receipt = json.loads((root/'november_restore_receipt.json').read_text())
    files = {name:core.sha(root/'evaluation'/name) for name in EVALUATION_FILES}
    if (receipt.get('readback_verified') is not True or not receipt.get('private')
            or receipt.get('checkpoint',0) < provenance['latest_verified_kaggle_checkpoint']
            or receipt.get('evaluation_files') != files or receipt.get('writer_active') is not False):
        raise ValueError('Verified latest private restore/no-writer receipt required')
    contexts=core.rows(root/'evaluation/contexts.jsonl')
    if len(contexts)!=76 or {c['qid'] for c in contexts}!={g['id'] for g in gold}:
        raise ValueError('Frozen retrieval population differs')
    from cloud.d1000.export import sha as streaming_sha
    import tarfile
    archive=private_path(receipt['archive_path'])
    archive_sha=streaming_sha(archive)
    if archive_sha!=receipt['archive_sha256']:
        raise ValueError('Restored archive hash mismatch')
    if (receipt['checkpoint']==provenance['latest_verified_kaggle_checkpoint']
            and archive_sha!=provenance['latest_archive_sha256']):
        raise ValueError('Archive differs from last independently verified checkpoint')
    with tarfile.open(archive) as snapshot:
        for name,digest in files.items():
            stream=snapshot.extractfile('evaluation/'+name)
            if stream is None or __import__('hashlib').sha256(stream.read()).hexdigest()!=digest:
                raise ValueError('Mounted evaluation differs from verified archive')
    payload = {'protocol':'november-nested-sft-v1', 'model_key':'ministral3b',
        'model':config['models']['ministral3b'], 'config_sha256':fingerprint(config),
        'evaluation_files':files, 'questions':76, 'source_checkpoint':receipt['checkpoint'],
        'source_archive_sha256':archive_sha,
        'seed':0, 'selection_permitted':False, 'prompt_and_contexts':'unchanged D1000 saved tasks',
        'training_sizes':list(sizes), 'comparison_status':'PENDING'}
    payload['code_hashes']={p:core.sha(core.ROOT/p) for p in ('cloud/d1000/train_worker.py',
        'experiments/core.py','experiments/train.py','experiments/reload_check.py','experiments/prepare_milestone_sft.py',
        'research_lab/datasets.py','research_lab/experiment.py','research_lab/review_import.py','research_lab/batch.py')}
    p = private_path(output)
    if p.exists(): raise FileExistsError('Freeze already exists; never overwrite')
    p.write_text(json.dumps(payload,indent=2)+'\n'); p.chmod(0o600)
    return payload


def stage(nested, evaluation_root, frozen, output, size):
    import hashlib
    nested, source = private_path(nested), private_path(evaluation_root)
    m=json.loads((nested/'manifest.json').read_text()); f=json.loads(private_path(frozen).read_text())
    sizes = validate_sizes(f['training_sizes'])
    if size not in sizes or list(sizes) != m['train_sizes']:
        raise ValueError('Training size differs from the frozen nested population')
    cfg=json.loads((core.ROOT/'cloud/d1000/config.json').read_text())
    if f['config_sha256'] != fingerprint(cfg) or m['protocol']!=f['protocol'] or not m['nested']:
        raise ValueError('Frozen config/nesting differs')
    if m.get('tokenizer')!=f['model'] or m.get('max_length')!=2048:
        raise ValueError('Tokenizer or token budget mismatch')
    if any(core.sha(core.ROOT/p)!=h for p,h in f['code_hashes'].items()):raise ValueError('Frozen training code changed')
    sets=[set(m['subsets'][str(n)]['record_ids']) for n in sizes]
    if not (sets[0] < sets[1] < sets[2]) or [len(s) for s in sets]!=list(sizes): raise ValueError('Not exact nested sizes')
    train = core.rows(nested/f'train_{size}.jsonl')
    if core.sha(nested/f'train_{size}.jsonl')!=m['subsets'][str(size)]['sha256'] or len(train)!=size:
        raise ValueError('Training subset changed')
    if [r['source_record_id'] for r in train]!=m['subsets'][str(size)]['record_ids']:
        raise ValueError('Encoded training IDs differ from nested manifest')
    if core.sha(nested/'validation.jsonl')!=m['validation_encoded_sha256']: raise ValueError('Validation changed')
    if {name:core.sha(source/'evaluation'/name) for name in EVALUATION_FILES}!=f['evaluation_files']:
        raise ValueError('Frozen evaluation changed')
    out=core.private_output(private_path(output)); out.chmod(0o700); (out/'bundle').mkdir(); (out/'evaluation').mkdir()
    for split,src in [('train',nested/f'train_{size}.jsonl'),('validation',nested/'validation.jsonl')]:
        shutil.copyfile(src,out/'bundle'/f'ministral3b-{split}.jsonl')
    core.write_json(out/'bundle/manifest.json',{**m,'selected_training_size':size,'freeze_sha256':core.sha(frozen)})
    core.write_json(out/'bundle/bundle_hashes.json',{p.name:core.sha(p) for p in (out/'bundle').glob('*.jsonl')})
    core.write_json(out/'config.json',cfg)
    for name in EVALUATION_FILES: shutil.copyfile(source/'evaluation'/name,out/'evaluation'/name)
    core.write_json(out/'november_protocol.json',f)
    return {'status':'STAGED_NOT_TRAINED','size':size,'base':cfg['models']['ministral3b'],
            'expected_nominal_optimizer_steps':__import__('math').ceil(size/8)*2,
            'worker':'cloud.d1000.train_worker','fixed_epochs_change_updates':True}


def run(root, smoke_only=False):
    try:import torch
    except ImportError as exc:raise RuntimeError('CUDA training dependencies unavailable; no training executed') from exc
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable: no training executed')
    root=private_path(root)
    f=json.loads((root/'november_protocol.json').read_text())
    if fingerprint(json.loads((root/'config.json').read_text()))!=f['config_sha256']:
        raise ValueError('Frozen config changed')
    if any(core.sha(core.ROOT/p)!=h for p,h in f['code_hashes'].items()):raise ValueError('Frozen training code changed')
    if {n:core.sha(root/'evaluation'/n) for n in EVALUATION_FILES}!=f['evaluation_files']:
        raise ValueError('Frozen test/evidence changed')
    # Refuse running over an existing output. Resume must be a separately audited
    # operation rather than accepting the worker's opportunistic receipt reuse.
    if (root/'runs').exists(): raise FileExistsError('Existing run preserved; audit before resume')
    from cloud.d1000.train_worker import run as original_worker
    original_worker(root,'ministral3b',smoke_only=smoke_only)
    if not smoke_only:
        size=json.loads((root/'bundle/manifest.json').read_text())['selected_training_size']
        p=root/'runs/ministral3b/full';r=json.loads((p/'receipt.json').read_text())
        if not r['passed'] or r['adapter_sha256']!=core.sha(p/'adapter/adapter_model.safetensors'):
            raise ValueError('Completed training adapter failed serving receipt audit')
        core.write_json(p/'lab_serving_receipt.json',{**r,'train_rows':size,
            'frozen_protocol_sha256':core.sha(root/'november_protocol.json')})


def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('freeze');p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--sizes',type=int,nargs=3,default=SIZES,metavar=('SMALL','MEDIUM','LARGE'))
    p=sub.add_parser('datasets')
    for key in ('records','schema','reviews','validation','gold','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--sizes',type=int,nargs=3,default=SIZES,metavar=('SMALL','MEDIUM','LARGE'))
    p=sub.add_parser('stage')
    for key in ('nested','evaluation-root','frozen','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--size',type=int,choices=sorted(set(SIZES+D1500_SIZES)),required=True)
    p=sub.add_parser('run');p.add_argument('--root',required=True);p.add_argument('--smoke-only',action='store_true')
    args=vars(ap.parse_args());cmd=args.pop('command')
    if cmd=='datasets':
        cfg=json.loads((core.ROOT/'cloud/d1000/config.json').read_text());core.config=lambda:cfg
        result=build_nested(core.rows(private_path(args['records'])),json.loads(private_path(args['schema']).read_text()),
            {r['record_id']:r for r in core.rows(private_path(args['reviews']))},core.rows(private_path(args['validation'])),
            core.rows(private_path(args['gold'])),core.load_tokenizer('ministral3b'),args['output'],sizes=args['sizes'])
    else:result=globals()[cmd](**args)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
