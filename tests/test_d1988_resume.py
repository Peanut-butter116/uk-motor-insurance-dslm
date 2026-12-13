"""Synthetic-only finance separation and exact failed-request quarantine checks."""
from copy import deepcopy
import hashlib
import json

import pytest

from cloud.d2000 import kelly_quarantine as q
from cloud.d2000.kelly_generation import continuation_envelope, reserve_credit
from cloud.d2000 import resume_accounting as account
from test_d1500_kelly_quarantine import fixture


def stopped(tmp_path,monkeypatch):
    state,budget,quota=fixture(tmp_path,monkeypatch)
    q.install(state,budget,quota,tmp_path,q.APPROVAL)
    for i in range(46,130):
        budget['entries'].append({'request_sha256':str(i),'status':'usage_recorded','charged_upper_usd':'0'})
        quota['entries'].append({'request_sha256':str(i),'status':'usage_recorded'})
    budget['entries'][86]['charged_upper_usd']='2.177598'
    budget['entries'][129]={'request_sha256':q.RESUME_REQUEST,'status':'unknown','charged_upper_usd':'6','reserved_usd':'6','time':123}
    quota['entries'][129]={'request_sha256':q.RESUME_REQUEST,'status':'reserved','quota_tokens':10000}
    budget['continuation_20261118']={'entry_start':86,'available_usd':'20','prefix_sha256':account.digest(budget['entries'][:86])}
    state.update(status='kelly_blocked',generation_requests=211,http_success_responses=209,
                 blocked_providers={'kelly':'SafeAPIError'},kelly_active={'budget_index':129,'quota_index':129,'request_sha256':q.RESUME_REQUEST})
    state['jobs']['new-source:p100']={'package_id':'new-source:p100','provider':'kelly','model':'grok-4.6','status':'blocked','error_type':'SafeAPIError'}
    raw=b'{"error":"synthetic"}';raw+=b' '*(131-len(raw))
    monkeypatch.setattr(q,'RESUME_ERROR_SHA',hashlib.sha256(raw).hexdigest())
    (tmp_path/(q.RESUME_REQUEST+'.http_error.bin')).write_bytes(raw)
    (tmp_path/(q.RESUME_REQUEST+'.http_error.json')).write_text(json.dumps({'http_status':502,'raw_response_sha256':q.RESUME_ERROR_SHA,'raw_response_bytes':131,'secret_echo_blocked':False,'raw_response_saved':True}))
    (tmp_path/('e'*64+'.attempts.json')).write_text(json.dumps([{'request_sha256':q.RESUME_REQUEST,'status':'transport_uncertain','reservation':129}]))
    return state,budget,quota


def test_scoped_resume_preserves_both_holds_jobs_and_histories(tmp_path,monkeypatch):
    s,b,quota=stopped(tmp_path,monkeypatch)
    before=deepcopy((b['entries'],quota,s['jobs']))
    original_files={p.name:p.read_bytes() for p in tmp_path.iterdir()}
    q.install_reported_502(s,b,quota,tmp_path,q.RESUME_AUTHORITY)
    assert (b['entries'],quota,s['jobs'])==before
    assert {p.name:p.read_bytes() for p in tmp_path.iterdir()}==original_files
    assert q.verify(s,b,quota,tmp_path)==2
    assert not s.get('kelly_active') and s['blocked_providers']=={}
    assert q.approved_unknowns(b)=={q.REQUEST,q.RESUME_REQUEST}
    with pytest.raises(RuntimeError):reserve_credit(b,q.RESUME_REQUEST)
    assert reserve_credit(b,'fresh-request')['reserved_usd']=='6'
    b['entries'][-1]['status']='unknown'
    with pytest.raises(RuntimeError):reserve_credit(b,'another-fresh-request')


@pytest.mark.parametrize('change',['wrong_authority','wrong_status','changed_hold','raw_reply'])
def test_new_exception_fails_closed(tmp_path,monkeypatch,change):
    s,b,quota=stopped(tmp_path,monkeypatch);authority=q.RESUME_AUTHORITY
    if change=='wrong_authority':authority='unspecific consent'
    elif change=='wrong_status':s['generation_requests']=212
    elif change=='changed_hold':b['entries'][129]['charged_upper_usd']='0'
    elif change=='raw_reply':(tmp_path/(q.RESUME_REQUEST+'.raw.json')).write_text('{}')
    before=deepcopy((s,b,quota))
    with pytest.raises(RuntimeError):q.install_reported_502(s,b,quota,tmp_path,authority)
    assert (s,b,quota)==before


def test_old_holds_stay_in_wallet_not_new_spend_cap(tmp_path,monkeypatch):
    s,b,quota=stopped(tmp_path,monkeypatch)
    with pytest.raises(RuntimeError):continuation_envelope(b,'20')
    before=deepcopy(b['entries'])
    account.install(b,'58.86',account.AUTHORITY)
    scope=continuation_envelope(b,'20')
    result=account.check(b,scope)
    assert result['new_commitments_upper_usd']=='8.177598'
    assert result['wallet_required_upper_usd']=='20.9948326'
    assert b['entries']==before
    assert b['entries'][45]['charged_upper_usd']=='6' and b['entries'][129]['charged_upper_usd']=='6'
    b['entries'].append({'request_sha256':'future','status':'reserved','charged_upper_usd':'6'})
    with pytest.raises(RuntimeError,match='New-spend'):continuation_envelope(b,'20')


def test_insufficient_actual_wallet_still_blocks_without_mutation(tmp_path,monkeypatch):
    s,b,quota=stopped(tmp_path,monkeypatch);before=deepcopy(b)
    with pytest.raises(RuntimeError,match='Wallet collateral'):
        account.install(b,'20',account.AUTHORITY)
    assert b==before


def test_reconciliation_does_not_reset_costs_between_batches(tmp_path,monkeypatch):
    s,b,quota=stopped(tmp_path,monkeypatch)
    account.install(b,'58.86',account.AUTHORITY)
    original=deepcopy(b['continuation_budget_reconciliations'])
    b['entries'].append({'request_sha256':'fresh','status':'usage_recorded','charged_upper_usd':'0.05'})
    continuation_envelope(b,'20')
    assert b['continuation_budget_reconciliations']==original
    assert account.check(b,b['continuation_20261118'])['new_commitments_upper_usd']=='8.227598'
    with pytest.raises(RuntimeError):account.install(b,'58.86',account.AUTHORITY)
    with pytest.raises(RuntimeError):continuation_envelope(b,'21')


def handoff_ready(tmp_path,monkeypatch):
    s,b,quota=stopped(tmp_path,monkeypatch)
    q.install_reported_502(s,b,quota,tmp_path,q.RESUME_AUTHORITY)
    account.install(b,'58.86',account.AUTHORITY)
    owner=json.dumps({'authority':'owner_d2000_generation_20261109','platform':'kaggle','session':'old-terminal'}).encode()
    progress={'writer':{'dataset':'scarletthe0116/uk-motor-qa-d2000-writer-v1','version':4,'private':True,'readback_verified':True,'owner_sha256':hashlib.sha256(owner).hexdigest()},
              'status':'kelly_blocked','records':1656,'target':1988,'baseline_preserved':True,
              'generation_requests':211,'http_success_responses':209}
    return progress,s,b,owner


def test_reported_failure_handoff_is_narrow_and_does_not_mutate(tmp_path,monkeypatch):
    from cloud.d2000.recovery import validate_reported_502_handoff
    args=handoff_ready(tmp_path,monkeypatch);before=deepcopy(args)
    result=validate_reported_502_handoff(*args,4,542)
    assert args==before and result['permanent_unknowns']==2 and result['unknown_replay_authorized'] is False


@pytest.mark.parametrize('change',['owner','epoch','active','other_blocker','wrong_count','unknown_hold'])
def test_reported_failure_handoff_rejects_other_conditions(tmp_path,monkeypatch,change):
    from cloud.d2000.recovery import validate_reported_502_handoff
    p,s,b,owner=handoff_ready(tmp_path,monkeypatch)
    if change=='owner':owner=b'{}'
    elif change=='epoch':p['writer']['version']=5
    elif change=='active':s['active']={'request':'in-flight'}
    elif change=='other_blocker':s['blocked_providers']={'kelly':'another failure'}
    elif change=='wrong_count':s['generation_requests']=212
    elif change=='unknown_hold':b['entries'][129]['charged_upper_usd']='0'
    with pytest.raises(RuntimeError):validate_reported_502_handoff(p,s,b,owner,4,542)


def test_local_daily_allowance_keeps_minute_limit_and_needs_current_authority():
    from cloud.d2000.kelly_generation import generation_limits
    assert generation_limits()['rpd']==100
    assert generation_limits(150,True)['rpm']==1
    with pytest.raises(RuntimeError):generation_limits(150,False)
    with pytest.raises(ValueError):generation_limits(200,True)
