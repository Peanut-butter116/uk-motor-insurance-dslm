import copy
import json

import pytest

from cloud.d2000.policy import merge_ledgers, priority_policy
from cloud.d2000.stage import stage


def test_elapsed_quota_and_terminal_not_completion():
    for status in ('COMPLETE','RUNNING','QUEUED','ERROR'):
        progress={'judge_counts':{'groq':13,'gemini':173},
                  'judges':{p:{'status':'blocked','resume_after_epoch':0} for p in ('groq','gemini')}}
        policy=priority_policy(progress,status)
        assert policy['generation_requests_allowed'] is False
        assert policy['provider_generation_budget']=={'groq':0,'gemini':0}


def test_one_finished_judge_does_not_release_account_pool():
    p={'judge_counts':{'groq':912,'gemini':173},'judges':{'groq':{'status':'complete'}}}
    assert not priority_policy(p,'COMPLETE')['evaluation_workload_complete']


def test_both_finished_still_require_capacity_audit():
    p={'judge_counts':dict(groq=912,gemini=912),
       'judges':{p:{'status':'complete'} for p in ('groq','gemini')}}
    policy=priority_policy(p,'COMPLETE')
    assert policy['evaluation_workload_complete']
    assert not policy['generation_requests_allowed']


def test_union_keeps_old_unknown_reservations_and_pause_without_mutation():
    e={'request_sha256':'fictional-a','time':1,'quota_tokens':100,'status':'reserved'}
    a={'entries':[e],'blocked_until':123};b={'entries':[copy.deepcopy(e)],'blocked_until':456}
    before=copy.deepcopy((a,b));merged=merge_ledgers(a,b)
    assert (a,b)==before
    assert merged=={'entries':[e],'blocked_until':456}
    b['entries'][0]['quota_tokens']=99
    with pytest.raises(ValueError):merge_ledgers(a,b)


def test_same_hash_retried_at_different_time_keeps_both_reservations():
    a={'entries':[{'request_sha256':'same','time':1,'quota_tokens':100}], 'blocked_until':0}
    b={'entries':[{'request_sha256':'same','time':2,'quota_tokens':100}], 'blocked_until':0}
    assert len(merge_ledgers(a,b)['entries'])==2


def test_staged_notebook_only_dispatches_queue_audit(tmp_path):
    stage(tmp_path)
    nb=json.loads((tmp_path/'campaign.ipynb').read_text())
    code=''.join(nb['cells'][-1]['source']);compile(code,'staged','exec')
    assert 'from cloud.d2000.inspect_queue import main' in code
    assert 'chat/completions' not in code
    assert 'from cloud.d1000.campaign import main' not in code
    meta=json.loads((tmp_path/'kernel-metadata.json').read_text())
    assert meta['id']=='scarletthe0116/uk-motor-qa-d2000'
    assert meta['is_private'] and not meta['enable_gpu']
