import copy
import json
from types import SimpleNamespace

import pytest

from cloud.d2000.generate import (MODELS, authorise_receipts, duplicate, exact_catalogues,
                                 export, freeze, main, preserved)
from cloud.d2000.stage_generation import stage


def records(n):
    return [{'example_id':str(i),'question':'question '+str(i),'generation_model':'fixture',
             'policy_id':'fictional'} for i in range(n)]


def test_original_rows_and_capacity_are_preserved():
    baseline=records(1000);before=copy.deepcopy(baseline)
    added=records(1001)[1000:]
    assert preserved(baseline,added)==baseline+added
    assert baseline==before
    with pytest.raises(ValueError):preserved(baseline,[baseline[0]])
    with pytest.raises(ValueError):preserved(baseline,records(2001)[1000:])


def test_duplicate_against_full_baseline_and_new_rows():
    assert duplicate(' Different CASE  ',[{'question':'different case'}])
    assert duplicate('Does this cover damage?', [{'question':'Does this cover damage!'}])
    assert not duplicate('What is the cancellation period?', [{'question':'How much is the excess?'}])


def test_nested_milestones_immutable_and_distributions(tmp_path):
    baseline=records(1000);added=records(1250)[1000:]
    freeze(tmp_path,baseline,added)
    p=tmp_path/'milestones/D1250/manifest.json';before=p.read_bytes()
    freeze(tmp_path,baseline,added)
    assert p.read_bytes()==before
    d=json.loads(before);assert len(d['record_ids'])==1250
    assert d['models']=={'fixture':1250} and len(d['record_sha256'])==1250
    added[0]['question']='changed'
    with pytest.raises(ValueError):freeze(tmp_path,baseline,added)


def test_exact_models_no_substitution():
    def transport(values,provider):
        return {'data':[{'id':m} for p,m in MODELS.values() if p==provider]},{}
    provider=SimpleNamespace(transport=transport,catalogue_contains=lambda p,m,d:any(x['id']==m for x in d['data']))
    result=exact_catalogues(provider,{})
    assert all(all(v.values()) for v in result.values())
    provider.transport=lambda values,p:({'data':[{'id':'some-new-model'}]}, {})
    with pytest.raises(RuntimeError):exact_catalogues(provider,{})


def test_account_refresh_requires_real_recent_evidence(tmp_path):
    fields=('free_plan_confirmed','model_catalogue_verified','synthetic_json_probe_passed',
            'policy_transfer_authorised','data_use_terms_compatible','training_dataset_use_compatible')
    old={p:{**{k:True for k in fields},'model':m,'rpm':5,'tpm':250000,'rpd':500,'tpd':125000000}
         for p,m in (('groq','openai/gpt-oss-120b'),('gemini','gemini-3.5-flash-lite'))}
    path=tmp_path/'provider_verification.json';path.write_text(json.dumps(old));before=path.read_bytes()
    providers=SimpleNamespace()
    catalogue={p:{m:True for pp,m in MODELS.values() if pp==p} for p in old}
    with pytest.raises(RuntimeError):authorise_receipts(providers,tmp_path,{},catalogue,now=10000)
    evidence={p:{'free_plan_observed':True,'same_existing_account':True,'terms_reviewed':True,
        'observed_at_epoch':9999,'limits':{'rpm':3,'tpm':100000,'rpd':100,'tpd':1000000}} for p in old}
    result=authorise_receipts(providers,tmp_path,evidence,catalogue,now=10000)
    assert result['groq']['rpm']==3
    assert path.read_bytes()==before
    evidence['groq']['observed_at_epoch']=-86400
    with pytest.raises(RuntimeError):authorise_receipts(providers,tmp_path,evidence,catalogue,now=10000)


def test_cloud_only_and_staged_without_secrets_or_auto_launch(tmp_path):
    with pytest.raises(RuntimeError,match='cloud execution'):main()
    receipt=stage(tmp_path)
    nb=json.loads((tmp_path/'generation.ipynb').read_text())
    compile(''.join(nb['cells'][-1]['source']),'staged','exec')
    assert not receipt['cloud_launched'] and not receipt['account_evidence_supplied']
    meta=json.loads((tmp_path/'kernel-metadata.json').read_text())
    assert meta['is_private'] and not meta['enable_gpu']


def test_truthful_partial_export_preserves_jsonl(tmp_path):
    baseline=records(1000);added=records(1001)[1000:]
    export(tmp_path,baseline,added,{'properties':{k:{} for k in baseline[0]}})
    manifest=json.loads((tmp_path/'uk_motor_qa_d2000_manifest.json').read_text())
    assert manifest['records']==1001 and manifest['partial'] is True
    assert not manifest['training_ready']
    actual=[json.loads(s) for s in (tmp_path/'uk_motor_qa_d2000.jsonl').read_text().splitlines()]
    assert actual[:1000]==baseline and actual[1000:]==added


def test_immediate_milestone_cannot_discard_or_exceed_campaign():
    from cloud.d2000.generate import milestone_target
    assert milestone_target(1500,1180)==1500
    assert milestone_target(2000,1500)==2000
    for target,current in ((1499,1500),(2001,1180),(999,1000),(1500.0,1180),(True,1000)):
        with pytest.raises(ValueError):milestone_target(target,current)


def test_d1500_export_labels_source_milestone_and_preserves_baseline(tmp_path):
    baseline=records(1000);added=records(1500)[1000:]
    export(tmp_path,baseline,added,{'properties':{k:{} for k in baseline[0]}},target_count=1500)
    manifest=json.loads((tmp_path/'uk_motor_qa_d1500_manifest.json').read_text())
    assert manifest['target']==1500 and manifest['campaign_target']==2000
    assert manifest['records']==1500 and manifest['partial'] is False
    assert manifest['training_ready'] is False
    actual=[json.loads(s) for s in (tmp_path/'uk_motor_qa_d1500.jsonl').read_text().splitlines()]
    assert actual==baseline+added


def test_d1500_stage_pins_configurable_target_without_launching(tmp_path):
    receipt=stage(tmp_path,platform='colab',enabled_workers=['groq_120b'],target_count=1500)
    assert receipt['target']==1500 and receipt['campaign_target']==2000
    assert receipt['cloud_launched'] is False
    assert 'target_count=1500' in (tmp_path/'bootstrap.py').read_text()


def test_safety_margin_retains_unknown_reservations_and_checks_both_windows():
    from cloud.d2000.generate import safety_pause_until
    limits={'tpm':8000,'tpd':200000};safety={'minute':1000,'daily':10000}
    daily=lambda e:e.get('actual',e['quota_tokens'])
    old={'time':900,'quota_tokens':190001}  # Unknown is still fully charged.
    before=copy.deepcopy(old)
    assert safety_pause_until([old],limits,100,safety,daily,1000)==87301
    assert old==before
    recent={'time':990,'quota_tokens':1000,'actual':10}
    assert safety_pause_until([recent],limits,6049,safety,daily,1000)==1051
    assert safety_pause_until([recent],limits,6000,safety,daily,1000) is None
    assert safety_pause_until([old],limits,6049,safety,daily,90000) is None


def test_colab_stage_uses_original_groq_model_and_cloud_storage(tmp_path):
    stage(tmp_path,platform='colab',enabled_workers=['groq_120b'])
    code=(tmp_path/'bootstrap.py').read_text();compile(code,'colab','exec')
    assert "platform='colab'" in code and "enabled_workers=['groq_120b']" in code
    assert 'smoke_only=True' in code
    assert 'cloud/d2000/storage.py' in code


def test_persistence_refuses_non_d2000_writes(tmp_path):
    from cloud.d2000.storage import publish
    for name in ('scarletthe0116/uk-motor-qa-production-v1','scarletthe0116/uk-motor-d1000-models-results'):
        with pytest.raises(RuntimeError,match='outside isolated'):publish(tmp_path,name)


def test_smoke_estimate_uses_real_yield_and_does_not_promise_one_day():
    from cloud.d2000.generate import smoke_estimate
    assert not smoke_estimate(0,0,{},1000,{'rpd':1000,'tpd':200000})['available']
    assert not smoke_estimate(5,2,{},995,{'rpd':1000,'tpd':200000})['available']
    estimate=smoke_estimate(5,2,{'prompt_tokens':6000,'completion_tokens':2000},995,{'rpd':1000,'tpd':200000})
    assert estimate['estimated_remaining_calls']==398
    assert estimate['estimated_remaining_tokens']==1592000
    assert estimate['minimum_full_daily_quota_windows']==8


def test_meter_includes_structured_retry_usage_and_blocks_http_on_readback_failure():
    from cloud.d2000.generate import metered_transport
    order=[];state={'generation_requests':0}
    def http(values,provider,body=None):
        order.append('http');return {'usage':{'prompt_tokens':100,'completion_tokens':20}},{}
    transport=metered_transport(http,state,lambda:order.append('readback'))
    transport({},'groq',{'model':'fictional'});transport({},'groq',{'model':'fictional'})
    assert order==['readback','http','readback','http']
    assert state['usage']['groq']=={'prompt_tokens':200,'completion_tokens':40}
    assert state['http_success_responses']==2
    def fail():raise RuntimeError('Readback failed')
    transport=metered_transport(http,state,fail)
    with pytest.raises(RuntimeError):transport({},'groq',{'model':'fictional'})
    assert order.count('http')==2
