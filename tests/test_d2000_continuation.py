"""Offline continuation checks: no credentials, cloud writes or provider calls."""
import json

import pytest

from cloud.d2000.generate import export, freeze
from cloud.d2000.kelly_generation import run
from test_d2000_generation import records


@pytest.mark.parametrize('target', [999, 2001, True, 2000.0])
def test_invalid_continuation_target_fails_before_cloud_access(target):
    with pytest.raises(ValueError):
        run({}, target_count=target)


def test_later_generation_preserves_frozen_d1500_and_labels_partial(tmp_path):
    baseline = records(1000)
    added = records(1500)[1000:]
    freeze(tmp_path, baseline, added)
    milestone = tmp_path / 'milestones' / 'D1500'
    original = {p.name: p.read_bytes() for p in milestone.iterdir()}
    later = records(1504)[1000:]
    freeze(tmp_path, baseline, later)
    assert {p.name: p.read_bytes() for p in milestone.iterdir()} == original
    dest = tmp_path / 'd2000_export'
    export(dest, baseline, later, {'properties': {k: {} for k in baseline[0]}}, target_count=2000)
    manifest = json.loads((dest / 'uk_motor_qa_d2000_manifest.json').read_text())
    assert manifest['records'] == 1504
    assert manifest['target'] == 2000 and manifest['partial'] is True
    assert manifest['training_ready'] is False
    result = [json.loads(s) for s in (dest / 'uk_motor_qa_d2000.jsonl').read_text().splitlines()]
    assert result[:1500] == baseline + added


def test_fresh_ten_dollars_cannot_discard_legacy_hold():
    from copy import deepcopy
    from cloud.d2000.kelly_generation import require_continuation_credit
    ledger = {'entries': [{'status': 'unknown', 'charged_upper_usd': '6'},
                          {'status': 'usage_recorded', 'charged_upper_usd': '4.131658'}]}
    before = deepcopy(ledger)
    with pytest.raises(RuntimeError, match='13 required'):
        require_continuation_credit(ledger, '10')
    assert ledger == before
    assert require_continuation_credit(ledger, '13')['retained_holds_usd'] == '6'
    with pytest.raises(RuntimeError):
        require_continuation_credit(ledger, '13', '0.01')


def test_current_balance_is_not_charged_again_for_known_historical_usage():
    from cloud.d2000.kelly_generation import require_continuation_credit
    ledger = {'entries': [{'status': 'usage_recorded', 'charged_upper_usd': '26'}]}
    assert require_continuation_credit(ledger, '10')['retained_holds_usd'] == '0'
    with pytest.raises(RuntimeError):
        require_continuation_credit(ledger, None)


def test_twenty_dollar_credit_retains_hold_and_stops_at_new_budget_boundary():
    from cloud.d2000.kelly_generation import require_continuation_credit
    ledger = {'entries': [{'status': 'unknown', 'charged_upper_usd': '6'}]}
    assert require_continuation_credit(ledger, '20', '7')['new_committed_usd'] == '7'
    with pytest.raises(RuntimeError):
        require_continuation_credit(ledger, '20', '7.000001')


def test_selected_1988_target_does_not_change_campaign_or_frozen_d1500(tmp_path):
    baseline = records(1000)
    added = records(1500)[1000:]
    export(tmp_path, baseline, added, {'properties': {k: {} for k in baseline[0]}}, target_count=1988)
    report = json.loads((tmp_path / 'uk_motor_qa_d1988_manifest.json').read_text())
    assert report['target'] == 1988 and report['campaign_target'] == 2000
    assert report['records'] == 1500 and report['partial'] is True


def test_new_batch_does_not_reset_continuation_spending():
    from cloud.d2000.kelly_generation import continuation_envelope
    ledger = {'entries': [{'status': 'unknown', 'charged_upper_usd': '6'}]}
    initial = dict(continuation_envelope(ledger, '20'))
    ledger['entries'].append({'status': 'usage_recorded', 'charged_upper_usd': '7'})
    assert continuation_envelope(ledger, '20') == initial
    ledger['entries'].append({'status': 'usage_recorded', 'charged_upper_usd': '0.01'})
    with pytest.raises(RuntimeError):
        continuation_envelope(ledger, '20')
    assert ledger['continuation_20261118'] == initial


def test_continuation_refuses_removed_or_altered_legacy_history():
    from cloud.d2000.kelly_generation import continuation_envelope
    ledger = {'entries': [{'status': 'unknown', 'charged_upper_usd': '6'}]}
    continuation_envelope(ledger, '20')
    ledger['entries'][0]['charged_upper_usd'] = '0'
    with pytest.raises(RuntimeError):
        continuation_envelope(ledger, '20')


def terminal_handoff_fixture(tmp_path, monkeypatch):
    from copy import deepcopy
    import hashlib
    from cloud.d2000 import kelly_quarantine as q
    from test_d1500_kelly_quarantine import fixture
    state,budget,quota=fixture(tmp_path,monkeypatch)
    q.install(state,budget,quota,tmp_path,q.APPROVAL)
    state['status']='target_reached'
    owner=json.dumps({'authority':'owner_d2000_generation_20261109','platform':'colab','session':'terminal-fixture'}).encode()
    progress={'writer':{'dataset':'scarletthe0116/uk-motor-qa-d2000-writer-v1','version':3,'private':True,'readback_verified':True,'owner_sha256':hashlib.sha256(owner).hexdigest()},
              'status':'target_reached','target':1500,'records':1500,'baseline_preserved':True,'blocked_providers':{},
              'owner_quarantine':deepcopy(budget['owner_quarantine']),
              'generation_requests':127,'http_success_responses':126}
    return progress,state,budget,owner


def test_completed_handoff_keeps_exact_quarantine(tmp_path, monkeypatch):
    from copy import deepcopy
    from cloud.d2000.recovery import validate_completed_kelly_handoff
    values=terminal_handoff_fixture(tmp_path,monkeypatch)
    before=deepcopy(values)
    receipt=validate_completed_kelly_handoff(*values,3,447)
    assert values==before
    assert receipt['deleted_claims']==0 and receipt['permanent_unknown_hold_usd']=='6'
    assert receipt['unknown_replay_authorized'] is False


@pytest.mark.parametrize('mutation',['running','new_unknown','active','wrong_epoch','hold_changed'])
def test_completed_handoff_rejects_uncertainty(tmp_path, monkeypatch,mutation):
    from cloud.d2000.recovery import validate_completed_kelly_handoff
    progress,state,budget,owner=terminal_handoff_fixture(tmp_path,monkeypatch)
    if mutation=='running':state['status']='running'
    elif mutation=='new_unknown':state['generation_requests']+=1
    elif mutation=='active':state['active']={'request':'in-flight'}
    elif mutation=='wrong_epoch':progress['writer']['version']=4
    elif mutation=='hold_changed':budget['entries'][45]['charged_upper_usd']='0'
    with pytest.raises(RuntimeError):
        validate_completed_kelly_handoff(progress,state,budget,owner,3,447)
