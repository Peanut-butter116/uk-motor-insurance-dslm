import hashlib
import json
from types import SimpleNamespace

import pytest

from cloud.d2000.checkpoint import inventory
from cloud.d2000.recovery import schema_failure_evidence, validate_writer_handoff


class StructuredError(Exception):
    def __init__(self,kind):self.kind=kind


def fixture(tmp_path):
    digest=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
    def validate(answer,schema):
        if answer.get('valid'):return answer
        raise StructuredError('schema_validation_failed')
    provider=SimpleNamespace(digest=digest,token_reservation=lambda *args:100,
        parse_json_content=json.loads,validate_answer=validate,StructuredOutputError=StructuredError,
        transport=lambda *args:pytest.fail('Recovery must not call a provider'))
    messages=[{'role':'user','content':'fictional source'}];schema={'fictional':True}
    body={'model':'fixture','messages':messages,'temperature':0,'max_tokens':4096,
          'stream':False,'response_format':{'type':'json_object'}}
    ident=digest({'provider':'groq','body':body,'schema':schema,'stage':'fast_generation_unverified_v1'})
    cache=tmp_path/'provider_cache/groq';cache.mkdir(parents=True)
    history=[];ledger={'entries':[],'blocked_until':0}
    for i in range(3):
        actual=json.loads(json.dumps(body))
        if i:actual['messages'].append({'role':'user','content':'Return one complete JSON document. Keep facts unchanged and explanations concise.'})
        request=digest({'provider':'groq','body':actual,'attempt':i})
        raw={'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'records':[{'fictional':i}]})}}],
             'usage':{'prompt_tokens':10,'completion_tokens':5}}
        (cache/(request+'.raw.json')).write_text(json.dumps(raw))
        history.append({'request_sha256':request,'reservation':i,'status':'structured_failure','kind':'schema_validation_failed'})
        ledger['entries'].append({'request_sha256':request,'status':'usage_recorded','usage':raw['usage'],'quota_tokens':100})
    h=cache/(ident+'.attempts.json');h.write_text(json.dumps(history))
    l=tmp_path/'provider_usage/groq.json';l.parent.mkdir();l.write_text(json.dumps(ledger))
    return provider,messages,schema,cache,h,l,history,ledger


def test_exact_three_failures_are_classified_without_mutation_or_calls(tmp_path):
    provider,messages,schema,cache,h,l,history,ledger=fixture(tmp_path)
    before=inventory(tmp_path)
    result=schema_failure_evidence(provider,tmp_path,'groq','fixture',messages,schema)
    assert result['reason']=='original_three_schema_retries_exhausted'
    assert len(result['attempts'])==3 and result['candidate_occurrences']==3
    assert result['candidate_counts_unknown']==0
    assert inventory(tmp_path)==before


@pytest.mark.parametrize('change',['unknown','missing_raw','valid_answer','truncated','refusal',
    'usage_mismatch','identity_mismatch','reservation_duplicate','reservation_reduced','only_two','success_cache','malformed_history'])
def test_any_uncertain_or_inconsistent_evidence_stays_blocked(tmp_path,change):
    provider,messages,schema,cache,h,l,history,ledger=fixture(tmp_path)
    rawpath=cache/(history[0]['request_sha256']+'.raw.json')
    raw=json.loads(rawpath.read_text())
    if change=='unknown':history[-1]['status']='transport_uncertain'
    elif change=='missing_raw':rawpath.unlink()
    elif change=='valid_answer':raw['choices'][0]['message']['content']='{"valid":true}'
    elif change=='truncated':raw['choices'][0]['finish_reason']='length'
    elif change=='refusal':raw['choices'][0]['message']['refusal']='declined'
    elif change=='usage_mismatch':ledger['entries'][0]['usage']={'prompt_tokens':1,'completion_tokens':1}
    elif change=='identity_mismatch':ledger['entries'][0]['request_sha256']='different'
    elif change=='reservation_duplicate':history[1]['reservation']=0
    elif change=='reservation_reduced':ledger['entries'][0]['quota_tokens']=1
    elif change=='only_two':history.pop()
    elif change=='success_cache':(cache/h.name.replace('.attempts.json','.json')).write_text('{}')
    elif change=='malformed_history':history=[None,None,None]
    if rawpath.exists():rawpath.write_text(json.dumps(raw))
    h.write_text(json.dumps(history));l.write_text(json.dumps(ledger))
    before=inventory(tmp_path)
    assert schema_failure_evidence(provider,tmp_path,'groq','fixture',messages,schema) is None
    assert inventory(tmp_path)==before


def handoff_fixture():
    owner=json.dumps({'authority':'owner_d2000_generation_20261109','platform':'colab','session':'known-old-session'}).encode()
    progress={'writer':{'dataset':'scarletthe0116/uk-motor-qa-d2000-writer-v1','version':1,
        'private':True,'readback_verified':True,'owner_sha256':hashlib.sha256(owner).hexdigest()},
        'status':'blocked_or_quota_wait','baseline_preserved':True,'smoke_passed':True,
        'blocked_providers':{},'quota_wait_until':50,'generation_requests':47,'http_success_responses':47}
    state={'blocked_providers':{},'generation_requests':47,'http_success_responses':47,
           'jobs':{'valid':{'status':'completed'},'terminal':{'status':'excluded'}}}
    return progress,state,owner


def test_known_terminal_writer_handoff_does_not_mutate_state_or_old_claim():
    progress,state,owner=handoff_fixture();before=json.dumps([progress,state],sort_keys=True)
    result=validate_writer_handoff(progress,state,owner,1,165,True,now=60)
    assert result['accounted_requests']==47 and result['deleted_claims']==0
    assert result['predecessor_sha256']==hashlib.sha256(owner).hexdigest()
    assert json.dumps([progress,state],sort_keys=True)==before


@pytest.mark.parametrize('change',['active_runtime','unknown_reply','active_job','blocked_provider',
    'pending_assignment','wrong_owner','wrong_epoch','missing_readback','quota','running','state_mismatch'])
def test_writer_handoff_rejects_uncertainty_and_changed_ownership(change):
    progress,state,owner=handoff_fixture();absent=True;version=1
    if change=='active_runtime':absent=False
    elif change=='unknown_reply':progress['http_success_responses']=46
    elif change=='active_job':state['active']={'request':'unknown'}
    elif change=='blocked_provider':state['blocked_providers']={'groq':'uncertain'}
    elif change=='pending_assignment':state['jobs']['pending']={'status':'assigned'}
    elif change=='wrong_owner':owner=b'{}'
    elif change=='wrong_epoch':version=2
    elif change=='missing_readback':progress['writer']['readback_verified']=False
    elif change=='quota':progress['quota_wait_until']=100
    elif change=='running':progress['status']='running'
    elif change=='state_mismatch':state['generation_requests']=48
    with pytest.raises(RuntimeError):validate_writer_handoff(progress,state,owner,version,165,absent,now=60)
