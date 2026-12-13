"""Read actual aggregates; never relabel D1000's 751 training rows as 1,000."""
import json
from pathlib import Path
from experiments import core
from research_lab.backend import fingerprint
from research_lab.datasets import D1500_SIZES, validate_sizes


def historical_results():
    from scripts.build_d1000_results import validate
    p=validate(json.loads((core.ROOT/'reports/d1000_final/metrics_summary.json').read_text()))
    return [{**r,'experiment':'D1000 descriptive (751 training rows)',
             'training_size':751 if r['condition'].startswith('sft') else 0,
             'checkpoint':p['provenance']['checkpoint']} for r in p['comparison'] if r['available']]


def controlled_results(path=None, sizes=D1500_SIZES):
    """Require equivalence receipts; unverified files never become working results."""
    value=json.loads(Path(path).read_text()) if path is not None else None
    # New exports bind their exact arm sizes. Legacy exports keep the historic
    # 500/1000/2000 interpretation rather than silently becoming a D1500 result.
    sizes=validate_sizes(value.get('training_sizes',(500,1000,2000)) if value is not None else sizes)
    pending=[{'training_size':n,'condition':c,'status':'Pending','correctness':None,
              'citation_resolution':None,'citation_support':None,'balanced_abstention':None,
              'appropriate_refusal_rate':None,'false_refusal_rate':None,'parse_rate':None,
              'judged':0,'benchmark_questions':76,'correctness_ci_low':None,'correctness_ci_high':None}
             for n in sizes for c in ('sft','sft-rag')]
    if path is None:return pending
    receipt=value['equivalence']
    required=('base_revision','training_config_sha256','test_sha256','contexts_sha256',
              'prompt_sha256','rubric_sha256','dataset_manifest_sha256')
    if not all(receipt.get(k) for k in required) or receipt.get('nested_verified') is not True:
        raise ValueError('Controlled-comparison equivalence evidence missing')
    seen=set()
    for r in value['rows']:
        key=(r['training_size'],r['condition'])
        if key in seen or key not in {(p['training_size'],p['condition']) for p in pending}:
            raise ValueError('Unexpected/duplicate controlled result')
        seen.add(key)
        if r.get('equivalence_sha256')!=fingerprint(receipt) or r['benchmark_questions']!=76:
            raise ValueError('Result provenance mismatch')
        if not 0<=r['judged']<=76:raise ValueError('Invalid coverage')
        if r['correctness'] is not None:
            if r['correctness_denominator']<=0 or r['correctness_denominator']>r['judged']:
                raise ValueError('Invalid semantic denominator')
            if abs(r['correctness']-r['correctness_numerator']/r['correctness_denominator'])>1e-12:
                raise ValueError('Incorrect score ratio')
        i=next(i for i,p in enumerate(pending) if (p['training_size'],p['condition'])==key)
        pending[i]={**pending[i],**r,'status':'Complete' if r['judged']==76 else 'Partial'}
    return pending


def paired_difference(before, after):
    """Exact shared QIDs only; conditional question bootstrap, no new LLM calls."""
    from cloud.single_judge_fast.reporting import bootstrap_mean
    common=sorted(q for q in before.keys() & after.keys() if before[q] is not None and after[q] is not None)
    deltas=[after[q]-before[q] for q in common]
    lo,hi=bootstrap_mean(deltas)
    return {'paired_n':len(common),'mean_delta':sum(deltas)/len(deltas) if deltas else None,
            'ci_low':lo,'ci_high':hi,'unit':'fraction; multiply by100 for percentage points',
            'limitation':'Conditional on matched judged questions; does not model judge error or missingness'}
