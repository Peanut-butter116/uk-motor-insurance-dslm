from copy import deepcopy
from decimal import Decimal
import pytest
from cloud.d2000.kelly_generation import reserve_credit,settle_credit,measured_cost
from cloud.d2000.recovery import validate_writer_handoff
from test_d2000_recovery import handoff_fixture


def ledger():return {'ceiling_usd':'33','promo_expiry':'never','entries':[]}


def test_reasoning_not_lost_when_total_exceeds_visible_usage():
    assert measured_cost({'prompt_tokens':32,'completion_tokens':9,'total_tokens':135,
        'completion_tokens_details':{'reasoning_tokens':94}})==Decimal('0.000682')


def test_ambiguous_reasoning_is_counted_conservatively():
    assert measured_cost({'prompt_tokens':10,'completion_tokens':100,'total_tokens':110,
        'completion_tokens_details':{'reasoning_tokens':90}})==Decimal('.00116')


@pytest.mark.parametrize('usage',[{}, {'prompt_tokens':10,'completion_tokens':3},
    {'prompt_tokens':10,'completion_tokens':3,'total_tokens':13,'completion_tokens_details':{'reasoning_tokens':-1}}])
def test_missing_usage_never_releases_reservation(usage):
    l=ledger();e=reserve_credit(l,'a')
    with pytest.raises(ValueError):settle_credit(e,usage)
    assert e['charged_upper_usd']=='6' and e['status']=='reserved'
    with pytest.raises(RuntimeError):reserve_credit(l,'b')


def test_no_replay_and_budget_margin_before_dispatch():
    l=ledger();e=reserve_credit(l,'a');settle_credit(e,{'prompt_tokens':100,'completion_tokens':100,'total_tokens':200})
    with pytest.raises(RuntimeError):reserve_credit(l,'a')
    l['entries'][0]['charged_upper_usd']='27'
    with pytest.raises(RuntimeError):reserve_credit(l,'b')


def test_usage_above_reservation_stays_unknown():
    e=reserve_credit(ledger(),'a')
    with pytest.raises(RuntimeError):settle_credit(e,{'prompt_tokens':0,'completion_tokens':2000000,'total_tokens':2000000})
    assert e['status']=='unknown' and e['charged_upper_usd']=='6'


def test_explicit_kelly_handoff_preserves_groq_pause_and_all_state():
    p,s,o=handoff_fixture();p.update(status='quota_wait',quota_wait_until=100)
    s['quota_wait_until']=100;before=deepcopy((p,s))
    proof=validate_writer_handoff(p,s,o,1,256,True,now=60,preserve_quota_pause_for_provider='kelly')
    assert proof['quota_pause_preserved_until']==100 and proof['groq_dispatch_authorised'] is False
    assert before==(p,s)
    with pytest.raises(RuntimeError):validate_writer_handoff(p,s,o,1,256,True,now=60)
    s['active']={'unknown':'request'}
    with pytest.raises(RuntimeError):validate_writer_handoff(p,s,o,1,256,True,now=60,preserve_quota_pause_for_provider='kelly')
