from copy import deepcopy
import pytest
from cloud.d1500_reproduction.release import require_reviews
from research_lab.backend import fingerprint


def fixture():
    records=[{'example_id':str(i),'answerability':'answerable'} for i in range(500)]
    held=[{'id':'protected'}]
    manifest={'pending_reviews':499,'accepted_reviews':1,'rejected_reviews':0,'needs_revision_reviews':0,'source_sha256':fingerprint(records),'protected_population_sha256':fingerprint(held)}
    review={'record_id':'0','record_sha256':fingerprint(records[0]),'decision':'accepted','reviewer':'synthetic-test-reviewer','reviewed_at':'2026-11-10','reason':'synthetic test fixture only','citation_entailment_checked':True,'source_processing_permitted':True,'protected_semantic_screen_passed':True,'protected_population_sha256':fingerprint(held)}
    return records,manifest,[review],held


def test_pending_reviews_block_even_when_one_record_is_approved():
    args=fixture();before=deepcopy(args)
    with pytest.raises(RuntimeError,match='incomplete'):require_reviews(*args)
    assert args==before


def test_complete_reviews_keep_rejected_rows_out():
    r,m,v,h=fixture();m.update(pending_reviews=0,rejected_reviews=499)
    assert require_reviews(r,m,v,h)=={'0'}


@pytest.mark.parametrize('change',['source','holdout','record','entailment','absent_reviewer','duplicate','absence'])
def test_changed_or_incomplete_review_evidence_cannot_release_data(change):
    r,m,v,h=fixture();m.update(pending_reviews=0,rejected_reviews=499)
    if change=='source':r[0]['answerability']='changed'
    if change=='holdout':h.append({'id':'another'})
    if change=='record':v[0]['record_sha256']='wrong'
    if change=='entailment':v[0]['citation_entailment_checked']=False
    if change=='absent_reviewer':v[0]['reviewer']=''
    if change=='duplicate':v.append(deepcopy(v[0]))
    if change=='absence':
        r[0]['answerability']='unanswerable';m['source_sha256']=fingerprint(r);v[0]['record_sha256']=fingerprint(r[0])
    with pytest.raises(RuntimeError):require_reviews(r,m,v,h)


def test_executor_rejects_historical_root_before_model_or_persistence(tmp_path):
    from cloud.d1500_reproduction.release import execute
    calls=[]
    with pytest.raises(RuntimeError,match='never historical D1000'):
        execute(tmp_path/'d1000',{},lambda *args:calls.append(args))
    assert calls==[]
