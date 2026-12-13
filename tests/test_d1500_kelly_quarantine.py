from copy import deepcopy
import hashlib,json
import pytest
from cloud.d2000 import kelly_quarantine as q
from cloud.d2000.kelly_generation import reserve_credit,settle_credit

def fixture(tmp_path,monkeypatch):
    raw=b'[{"request_sha256":"'+q.REQUEST.encode()+b'","reservation":45,"status":"transport_uncertain"}]'
    (tmp_path/q.HISTORY).write_bytes(raw);monkeypatch.setattr(q,'HISTORY_SHA',hashlib.sha256(raw).hexdigest())
    credit={'ceiling_usd':'33','promo_expiry':'never','entries':[{'request_sha256':str(i),'status':'usage_recorded','charged_upper_usd':'0.01'} for i in range(45)]+[{'charged_upper_usd':'6','request_sha256':q.REQUEST,'reserved_usd':'6','status':'unknown','time':1794337145.5183861}]}
    quota={'entries':[{} for _ in range(45)]+[{'request_sha256':q.REQUEST,'status':'reserved','quota_tokens':16505}]}
    state={'generation_requests':127,'http_success_responses':126,'blocked_providers':{'kelly':'SafeAPIError'},'kelly_active':{'budget_index':45,'quota_index':45,'request_sha256':q.REQUEST},'jobs':{q.PACKAGE:{'status':'blocked','error_type':'SafeAPIError'}}}
    return state,credit,quota

def test_exception_preserves_history_and_six_dollars_and_never_replays(tmp_path,monkeypatch):
    s,b,l=fixture(tmp_path,monkeypatch);before=deepcopy((b['entries'],l,s['jobs']))
    q.install(s,b,l,tmp_path,q.APPROVAL)
    assert before==(b['entries'],l,s['jobs']) and not s['blocked_providers']
    assert q.verify(s,b,l,tmp_path)==1
    with pytest.raises(RuntimeError):reserve_credit(b,q.REQUEST)
    e=reserve_credit(b,'new');settle_credit(e,{'prompt_tokens':1,'completion_tokens':1,'total_tokens':2})
    assert b['entries'][45]['charged_upper_usd']=='6'
    assert q.verify(s,b,l,tmp_path)==1
    e=reserve_credit(b,'another');e['status']='unknown'
    with pytest.raises(RuntimeError):reserve_credit(b,'next')

@pytest.mark.parametrize('mutation',['permission','reserve','hash','quota','job','raw','history'])
def test_narrow_exception_fails_closed_on_changed_evidence(tmp_path,monkeypatch,mutation):
    s,b,l=fixture(tmp_path,monkeypatch);q.install(s,b,l,tmp_path,q.APPROVAL)
    if mutation=='permission':b['owner_quarantine']['approval']='yes'
    if mutation=='reserve':b['entries'][45]['charged_upper_usd']='0'
    if mutation=='hash':b['entries'][45]['request_sha256']='other'
    if mutation=='quota':l['entries'][45]['status']='released'
    if mutation=='job':s['jobs'][q.PACKAGE]['status']='completed'
    if mutation=='raw':(tmp_path/(q.REQUEST+'.raw.json')).write_text('{}')
    if mutation=='history':(tmp_path/q.HISTORY).write_text('[]')
    with pytest.raises(RuntimeError):q.verify(s,b,l,tmp_path)

def test_no_install_without_exact_consent_or_when_another_unknown_exists(tmp_path,monkeypatch):
    s,b,l=fixture(tmp_path,monkeypatch)
    with pytest.raises(RuntimeError):q.install(s,b,l,tmp_path,'continue')
    b['entries'].append({'request_sha256':'other','status':'unknown','charged_upper_usd':'6'})
    with pytest.raises(RuntimeError):q.install(s,b,l,tmp_path,q.APPROVAL)
