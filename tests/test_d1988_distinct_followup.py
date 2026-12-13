from copy import deepcopy
import pytest
from cloud.d2000.distinct_followup import MODE,plan,verify_plan,extra_reasons,digest


def fixture():
    packages=[{'id':'p'+str(i),'context':'full synthetic neighbouring pages '+str(i),
        'document':{'filename':'synthetic.pdf','insurer':'Hastings Direct'},
        'evidence':[{'page':i,'text':'synthetic evidence','evidence_id':'e'+str(i)}]} for i in range(1,5)]
    state={'status':'source_exhausted','jobs':{p['id']:{'status':'completed','request_sha256':'known'} for p in packages},'blocked_providers':{}}
    rows=[{'example_id':'r'+str(i),'policy_id':'synthetic.pdf','question':'existing synthetic '+str(i),
           'answer':'existing synthetic answer '+str(i),'evidence_text':[{'page':i}]} for i in range(1,5)]
    return packages,state,rows


def test_plan_excludes_protected_and_uncertain_pages_preserves_context():
    ps,state,rows=fixture();state['jobs']['p2']={'status':'blocked'}
    original=deepcopy(ps);value=plan(ps,state,{'jobs':{}},rows,[],{('synthetic.pdf','3')},original_remaining=0)
    assert [p['source_package_id'] for p in value['packages']]==['p1','p4']
    assert ps==original and verify_plan(value,ps)==value['packages']
    assert all(p['id']!=p['source_package_id'] for p in value['packages'])


def test_cannot_start_while_original_queue_remains_or_repeat_pass():
    ps,state,rows=fixture()
    with pytest.raises(RuntimeError):plan(ps,state,{},rows,[],set(),original_remaining=1)
    state['jobs']['other']={'distinct_followup_mode':MODE,'status':'completed'}
    with pytest.raises(RuntimeError):plan(ps,state,{},rows,[],set(),original_remaining=0)


def test_source_changes_and_plan_tampering_rejected():
    ps,state,rows=fixture();value=plan(ps,state,{},rows,[],set(),original_remaining=0)
    value['packages'][0]['context']='clipped or changed context'
    with pytest.raises(RuntimeError):verify_plan(value,ps)
    value['sha256']=digest({k:v for k,v in value.items() if k!='sha256'})
    with pytest.raises(RuntimeError):verify_plan(value,ps)


def test_additional_filters_reject_refusals_and_repeated_answers():
    r={'source_id':'synthetic','question':'What does this synthetic clause cover?', 'answerability':'answerable','answer':'This synthetic clause covers glass subject to the same stated excess.'}
    assert extra_reasons(r,[])==[]
    assert extra_reasons(r,[r])
    assert extra_reasons({**r,'answerability':'unanswerable'},[])==['followup_requires_positive_supported_answer']


def test_excluded_questions_cannot_be_resurrected_as_new_predictions():
    row={'source_id':'synthetic','question':'Can a hypothetical excluded claim be paid?',
         'answerability':'answerable','answer':'Distinct synthetic answer.'}
    assert extra_reasons(row,[],[{'question':row['question'],'answer':'Previously excluded answer'}])==['followup_repeats_prior_or_excluded_question']
