"""Controlled scoring uses the same per-answer judge service as the app."""
import json
from pathlib import Path
from research_lab.judge import evaluate_answer, OriginalDriver
from research_lab.backend import private_path
from experiments import core
from research_lab.datasets import validate_sizes


def predictions(root):
    """Adapt saved CUDA-worker predictions, never run inference during scoring."""
    from scripts.run_semantic_judge import reference_package
    from eval.abstention import is_abstention_assertion
    from research_lab.backend import fingerprint
    root=private_path(root)
    protocol=json.loads((root/'november_protocol.json').read_text())
    manifest=json.loads((root/'bundle/manifest.json').read_text())
    size=manifest['selected_training_size']
    spec=protocol['model']
    adapter=root/'runs/ministral3b/full/adapter/adapter_model.safetensors'
    receipt=json.loads((root/'runs/ministral3b/full/receipt.json').read_text())
    if not receipt['passed'] or core.sha(adapter)!=receipt['adapter_sha256']:
        raise ValueError('Saved adapter/reload receipt differs')
    gold={g['id']:g for g in core.rows(root/'evaluation/gold.jsonl')}
    contexts={c['qid']:c for c in core.rows(root/'evaluation/contexts.jsonl')}
    chunks=core.rows(root/'evaluation/chunks.jsonl');out=[]
    source=core.rows(root/'runs/ministral3b/sft-responses.jsonl')
    if len(source)!=152 or len({(r['qid'],r['condition']) for r in source})!=152:
        raise ValueError('Need all 152 matched SFT/SFT+RAG predictions')
    if any(r['model']!=spec or r['condition'] not in ('sft','sft-rag') or r['qid'] not in gold for r in source):
        raise ValueError('Prediction model/condition/QID differs from frozen run')
    for r in source:
        g=gold[r['qid']];rag=r['condition'].endswith('-rag');evidence=contexts[r['qid']]['chunks'] if rag else []
        package,complete=reference_package(g,chunks,contexts[r['qid']]['chunks'])
        check=core.rag.verify_citations(r['answer'],evidence)
        refused=is_abstention_assertion(r['answer'],abstain_sentence=core.common.ABSTAIN_SENTENCE,citation_re=core.common.CITATION_RE)
        item={'question_id':r['qid'],'model_id':'ministral3b','base_model':spec,'training_size':size,
              'training_checkpoint':receipt['adapter_sha256'],'training_manifest_sha256':core.sha(root/'bundle/manifest.json'),
              'rag':{'enabled':rag},'condition':r['condition'],'question':g['question'],'answer':r['answer'],
              'refused':refused,'retrieved_evidence':evidence,
              'citations':[{'citation':c['citation'],'resolves':c['supported']} for c in check['citations']],
              'latency_seconds':r['seconds'],'inherited_parse_valid':bool(refused or check['n_total']),
              'output_complete':r['final_answer_present'] and r['output_tokens']<700,'error':None,'source':'saved_cuda_prediction',
              'reference':{'question':g['question'],'answer':g['gold_answer'],'answerable':g['answerable'],
                  'key_facts':g['key_facts'],'evidence':package,'reference_complete':complete}}
        item['prediction_id']=fingerprint(item);out.append(item)
    return out


def aggregate(root, scored):
    """Reuse the original D1000 deterministic metric definitions unchanged."""
    from cloud.single_judge_fast.metrics import summarise
    from research_lab.backend import fingerprint
    root=private_path(root);records={r['prediction_id']:r for r in predictions(root)}
    votes={'groq':{},'gemini':{}};seen=set();raw=[]
    for r in core.rows(private_path(scored)):
        if r['prediction_id'] not in records:raise ValueError('Score belongs to another training run')
        if (r['prediction_id'],r['provider']) in seen:raise ValueError('Duplicate provider vote')
        seen.add((r['prediction_id'],r['provider']))
        if r['status']!='validated':continue
        p=records[r['prediction_id']];j=r['judgement']
        from research_lab.judge import task_for, MODELS
        from eval import semantic_judge as sj
        checked=evaluate_answer(p,r['provider'],reference=p['reference'],
            permission={'authorised':True,'provider':r['provider'],'purpose':'research_demo_judging','allowed_fields':list(sj.TASK_FIELDS)},
            driver=lambda task:{'answer':j})
        if checked['status']!='validated' or r['judge_model']!=MODELS[r['provider']]:
            raise ValueError('Saved judgement no longer validates')
        t=task_for(p,p['reference']);sj.validate(json.dumps({k:v for k,v in j.items() if k!='citation_assessments'}),t)
        # Compatibility keys only for the existing deterministic aggregator;
        # request identities/caches/journals remain size/adapter-specific.
        old_id=core.digest({'model':p['base_model'],'condition':p['condition'],'qid':p['question_id']})[:24]
        votes[r['provider']][old_id]={**j,'request_sha256':fingerprint(j)}
        raw.append(r)
    summarise(root,votes)
    return json.loads((root/'results_single_judge_fast_v1/comparison.json').read_text())


def export_comparison(roots, output):
    """Six arms, safe aggregates only; prove nesting and matched runtime first."""
    from research_lab.backend import fingerprint
    from research_lab.results import paired_difference
    from cloud.single_judge_fast.reporting import bootstrap_mean
    from eval import semantic_judge as sj
    entries={int(n):private_path(p) for n,p in roots.items()}
    sizes=validate_sizes(sorted(entries))
    common=None;rows=[];per_question={}
    for size,root in sorted(entries.items()):
        m=json.loads((root/'bundle/manifest.json').read_text());f=json.loads((root/'november_protocol.json').read_text())
        if list(sizes)!=m['train_sizes'] or list(sizes)!=f['training_sizes']:
            raise ValueError('Comparison sizes differ from the frozen nested population')
        runtime=json.loads((root/'runs/ministral3b/configuration.json').read_text())
        base_manifest={k:v for k,v in m.items() if k not in ('selected_training_size','freeze_sha256')}
        ids=[set(m['subsets'][str(n)]['record_ids']) for n in sizes]
        if not ids[0]<ids[1]<ids[2] or m['selected_training_size']!=size:raise ValueError('Nesting mismatch')
        equivalent={'base_revision':f['model']['revision'],'training_config_sha256':f['config_sha256'],
            'test_sha256':f['evaluation_files']['gold.jsonl'],'contexts_sha256':f['evaluation_files']['contexts.jsonl'],
            'prompt_sha256':f['evaluation_files']['tasks.jsonl'],'rubric_sha256':fingerprint(sj.PROMPT),
            'dataset_manifest_sha256':fingerprint(base_manifest),'nested_verified':True,
            'runtime_sha256':fingerprint({'gpu':runtime['gpu'],'versions':runtime['versions'],'quantisation':runtime['quantisation']})}
        if common is None:common=equivalent
        if common!=equivalent:raise ValueError('Different corpus/base/prompt/recipe/runtime; do not pool')
        scored=root/'november_judgements.jsonl';wide=aggregate(root,scored)
        inputs={r['prediction_id']:r for r in predictions(root)};selected={}
        # Historical Groq-first rule, even if imported records contain both votes.
        saved=core.rows(scored)
        for provider in ('gemini','groq'):
            for r in saved:
                if r['provider']==provider and r['status']=='validated':selected[r['prediction_id']]=r['judgement']
        for condition in ('sft','sft-rag'):
            r=next(r for r in wide if r['model']==f['model']['id'] and r['condition']==condition)
            values={p['question_id']:selected[ident]['correctness'] for ident,p in inputs.items()
                    if p['condition']==condition and ident in selected}
            per_question[size,condition]=values;non_null=[v for v in values.values() if v is not None];lo,hi=bootstrap_mean(non_null)
            rows.append({**r,'training_size':size,'equivalence_sha256':fingerprint(equivalent),
                'correctness_numerator':sum(non_null),'correctness_denominator':len(non_null),
                'correctness_ci_low':lo,'correctness_ci_high':hi,
                'appropriate_refusal_rate':r['appropriate_refusals']/9,
                'judged':len(values)})
    paired=[{'condition':c,'from':a,'to':b,**paired_difference(per_question[a,c],per_question[b,c])}
            for c in ('sft','sft-rag') for a,b in zip(sizes,sizes[1:])]
    public={'training_sizes':list(sizes),'equivalence':common,'rows':rows,'paired_changes':paired}
    # Contains no question IDs, texts, per-row scores, requests or secrets.
    out=Path(output)
    if out.exists():raise FileExistsError('Choose a new aggregate export version')
    core.write_json(out,public);return public


def score(records, output, provider, permission, driver=None):
    """Private append-only results; includes failed evaluations, never zeros.

    Model predictions are supplied unchanged. OriginalDriver owns the durable
    request cache; an interrupted append can recover the exact cached answer.
    Unknown outcomes stay blocked in complete(), including across app reruns.
    """
    dest=private_path(output);dest.parent.mkdir(parents=True,exist_ok=True)
    previous=core.rows(dest) if dest.exists() else []
    done={(r['prediction_id'],r['provider']) for r in previous}
    with dest.open('a') as stream:
        for record in records:
            if (record['prediction_id'],provider) in done:continue
            result=evaluate_answer(record,provider,reference=record.get('reference'),permission=permission,driver=driver)
            stream.write(json.dumps(result)+'\n');stream.flush();__import__('os').fsync(stream.fileno())
            if result['status']!='validated':break  # inspect before any further request
    dest.chmod(0o600)
    return {'records_saved':len(core.rows(dest)),'new_generation_calls':0}


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--root',required=True);a.add_argument('--output',required=True)
    a=sub.add_parser('score');a.add_argument('--records',required=True);a.add_argument('--output',required=True);a.add_argument('--provider',choices=['groq','gemini'],required=True);a.add_argument('--permission',required=True)
    a=sub.add_parser('aggregate');a.add_argument('--root',required=True);a.add_argument('--scored',required=True)
    a=sub.add_parser('export');a.add_argument('--roots',required=True);a.add_argument('--output',required=True)
    args=vars(p.parse_args());cmd=args.pop('command')
    if cmd=='prepare':
        dest=private_path(args['output'])
        if dest.exists():raise FileExistsError('Predictions export already exists')
        core.write_rows(dest,predictions(args['root']));dest.chmod(0o600);print('152 existing predictions adapted; zero inference calls')
    elif cmd=='export':
        public=export_comparison(json.loads(private_path(args['roots']).read_text()),args['output'])
        print(json.dumps({'rows':len(public['rows']),'private_rows_exported':False}))
    elif cmd=='aggregate':
        print(json.dumps({'rows':len(aggregate(**args)),'new_calls':0}))
    else:
        records=core.rows(private_path(args.pop('records')));permission=json.loads(private_path(args.pop('permission')).read_text())
        print(json.dumps(score(records,permission=permission,**args)))
