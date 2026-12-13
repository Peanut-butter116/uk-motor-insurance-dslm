"""Fictional review fixtures only; no model, provider or private source calls."""
import json
import pytest
from research_lab.backend import fingerprint
from research_lab.review_import import import_training_reviews


def fixture(tmp_path):
    r = {'example_id':'fiction', 'question':'Fictional question?', 'answer':'Claim [E]',
         'context':'Source [E]', 'answerability':'answerable', 'citation_ids':['[E]'],
         'evidence_text':[{'text':'Source', 'citation_id':'[E]', 'policy_id':'fiction', 'page':1}]}
    review = {'record_id':'fiction', 'input':r, 'record_sha256':fingerprint(r),
              'protected_population_sha256':fingerprint([]), 'decision':None}
    p = tmp_path/'review.json'; p.write_text(json.dumps([review]))
    return r, review, p


def approve(review):
    review.update(decision='accepted', reviewer='Fictional reviewer', reviewed_at='2026-11-09',
                  reason='Fictional source and protected population checked', citation_entailment_checked=True,
                  source_processing_permitted=True, protected_semantic_screen_passed=True)


def test_blank_queue_stays_pending(tmp_path):
    r, review, p = fixture(tmp_path)
    out=tmp_path/'out'; result=import_training_reviews([r],p,{'type':'object'},[],out)
    assert result['pending_reviews']==1 and result['accepted_reviews']==0
    assert (out/'reviews.jsonl').read_text()=='' and not result['tokenisation_run']
    with pytest.raises(FileExistsError):import_training_reviews([r],p,{},[],out)


def test_completed_bound_review_exports_without_source_text(tmp_path):
    r, review, p = fixture(tmp_path);approve(review);p.write_text(json.dumps([review]))
    result=import_training_reviews([r],p,{'type':'object'},[],tmp_path/'out')
    export=json.loads((tmp_path/'out/reviews.jsonl').read_text())
    assert result['accepted_reviews']==1 and 'input' not in export
    assert 'Fictional question' not in json.dumps(result)


@pytest.mark.parametrize('bad', ['binding','source','boolean','reason','population','duplicate'])
def test_bad_reviews_fail_before_output(tmp_path,bad):
    r, review, p = fixture(tmp_path);approve(review)
    heldout=[]
    if bad=='binding':review['protected_population_sha256']='old'
    if bad=='source':review['record_sha256']='changed'
    if bad=='boolean':review['citation_entailment_checked']='true'
    if bad=='reason':review['reason']=''
    if bad=='population':heldout=[{'question':'Different protected question'}]
    p.write_text(json.dumps([review,review] if bad=='duplicate' else [review]))
    out=tmp_path/'out'
    with pytest.raises(ValueError):import_training_reviews([r],p,{},heldout,out)
    assert not out.exists()
