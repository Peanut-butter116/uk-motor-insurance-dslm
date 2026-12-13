"""D1500 actual-row staging stays distinct from source-count milestones."""
import hashlib
import json

import pytest

from experiments import core
from research_lab import datasets, experiment


def fictional_rows(n):
    return [{'example_id':f'fictional-{i}',
             'question':hashlib.sha256(str(i).encode()).hexdigest(),
             'answer':'Fictional answer [E]', 'context':'Fictional evidence [E]',
             'answerability':'answerable','insurer':f'Insurer{i%3}',
             'category':f'Category{i%4}','complexity':str(i%2),'policy_id':f'policy{i%5}.pdf',
             'evidence_text':[{'policy_id':'fictional.pdf','page':i+1,'text':'Fictional evidence','citation_id':'[E]'}],
             'citation_ids':['[E]'],'unresolved_citations':[]} for i in range(n)]


def test_d1500_source_records_without_reviews_cannot_become_training_rows(tmp_path):
    # No encoding or model access occurs: every candidate lacks bound human review.
    rows=fictional_rows(3)
    out=tmp_path/'not-created'
    result=datasets.build_nested(rows,{'type':'object'},{},[],[],None,out,
                                 sizes=datasets.D1500_SIZES)
    assert result['status']=='BLOCKED'
    assert result['validated_training_rows']==0 and result['needed']==1500
    assert result['rejection_counts']['independent_verified_review_missing']==3
    assert result['training_sizes']==[500,1000,1500] and not out.exists()


def test_exact_d1500_nested_artifacts_preserve_validation_and_legacy_default(tmp_path,monkeypatch):
    # Isolate actual-row artifact construction; authentic review checks are tested above.
    rows=fictional_rows(1500)
    validation=fictional_rows(1);validation[0].update(example_id='fictional-validation',question='Separate fictional validation')
    gold=[{'id':'fictional-test','question':'Separate fictional held-out test'}]
    monkeypatch.setattr(datasets,'validate_records',lambda rows,*args:(rows,[]))
    monkeypatch.setattr(datasets,'similar',lambda *args:False)
    monkeypatch.setattr(core,'encode_training',lambda *args:{'input_ids':[1,2],'labels':[-100,2],'attention_mask':[1,1]})
    out=tmp_path/'nested1500'
    result=datasets.build_nested(rows,{'type':'object'},{},validation,gold,None,out,
                                 sizes=datasets.D1500_SIZES)
    m=json.loads((out/'manifest.json').read_text())
    assert result['train_rows']==1500 and m['train_sizes']==[500,1000,1500]
    assert datasets.SIZES==(500,1000,2000)
    assert m['stratification_fields']==['answerability','insurer','category','complexity','policy_id']
    selected=[]
    for size in m['train_sizes']:
        path=out/f'train_{size}.jsonl';items=core.rows(path)
        assert len(items)==size and core.sha(path)==m['subsets'][str(size)]['sha256']
        assert path.stat().st_mode&0o777==0o600
        source_counts=m['subsets'][str(size)]['source_distribution']
        assert len(source_counts)==5 and sum(source_counts.values())==size
        assert max(abs(n-size/5) for n in source_counts.values())<=12
        selected.append({r['source_record_id'] for r in items})
    assert selected[0]<selected[1]<selected[2]
    assert all('fictional-validation' not in ids for ids in selected)
    assert m['validation_rows']==1 and m['test_questions']==1
    assert not (out/'train_2000.jsonl').exists()


@pytest.mark.parametrize('sizes',[(500,1500,1000),(500,500,1500),(500,1000),(False,1000,1500),(500,1000,0)])
def test_size_configuration_rejects_ambiguous_populations(sizes):
    with pytest.raises(ValueError):datasets.validate_sizes(sizes)


def test_stage_rejects_d2000_manifest_under_d1500_freeze_before_writing(tmp_path):
    nested=tmp_path/'nested';nested.mkdir()
    (nested/'manifest.json').write_text(json.dumps({'train_sizes':[500,1000,2000]}))
    freeze=tmp_path/'freeze.json';freeze.write_text(json.dumps({'training_sizes':[500,1000,1500]}))
    out=tmp_path/'not-created'
    with pytest.raises(ValueError,match='frozen nested population'):
        experiment.stage(nested,tmp_path/'evaluation',freeze,out,1500)
    assert not out.exists()


def test_meeting_scaling_placeholders_remain_missing_and_historical_rows_are751():
    folder=core.ROOT/'reports/d1500_meeting_20261110'
    value=json.loads((folder/'scaling_results.json').read_text())
    assert value['training_sizes']==[500,1000,1500] and len(value['rows'])==6
    assert all(r['status']=='Pending' and r['correctness'] is None and not r['training_completed'] for r in value['rows'])
    reference=json.loads((folder/'historical_ministral_reference.json').read_text())
    assert reference['actual_training_rows']==751 and reference['source_records']==1000
    assert len(reference['rows'])==4
    original=json.loads((core.ROOT/'reports/d1000_final/metrics_summary.json').read_text())
    assert reference['rows']==[r for r in original['comparison'] if r['model_key']=='ministral3b' and r['available']]
