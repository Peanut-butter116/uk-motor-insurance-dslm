from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace
import pytest
from cloud.d2000.saved_completion import validate_saved_completion


def fixture():
    digest=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
    p=SimpleNamespace(digest=digest,parse_json_content=json.loads,validate_answer=lambda a,s:a)
    body={'model':'grok-4.6','messages':[{'role':'user','content':'synthetic fixture'}],
          'temperature':0,'max_tokens':4096,'stream':False,'response_format':{'type':'json_object'}}
    ident=digest({'provider':'kelly','body':body,'attempt':0});usage={'prompt_tokens':10,'completion_tokens':20,'total_tokens':30}
    raw={'model':'grok-4.6','choices':[{'finish_reason':'stop','message':{'content':'{"records": []}'}}],'usage':usage}
    canonical={'provider':'kelly','model':'grok-4.6','stage':'fast_generation_unverified_v1','request_sha256':ident,
               'response_sha256':digest(raw),'answer':{'records':[]},'usage':usage,
               'generation_config':{k:v for k,v in body.items() if k!='messages'}}
    history=[{'status':'success','request_sha256':ident,'reservation':155}]
    quota={'request_sha256':ident,'status':'usage_recorded','usage':usage}
    credit={'request_sha256':ident,'status':'reserved','reserved_usd':'6','charged_upper_usd':'6'}
    active={'request_sha256':ident,'quota_index':155,'budget_index':155}
    return [p,body,raw,canonical,history,quota,credit,{},active]


def test_recovers_only_bound_saved_success_without_mutation():
    args=fixture();before=deepcopy(args[1:]);proof=validate_saved_completion(*args)
    assert proof['original_schema_validated'] and proof['usage_upper_usd']=='0.00014'
    assert args[1:]==before


@pytest.mark.parametrize('part,key,value',[(2,'model','different-model'),(3,'response_sha256','wrong'),
    (3,'request_sha256','wrong'),(3,'answer',{'records':[1]}),(5,'usage',{}),(6,'status','unknown')])
def test_rejects_unbound_or_uncertain_saved_output(part,key,value):
    args=fixture();args[part][key]=value
    with pytest.raises(RuntimeError):validate_saved_completion(*args)


def test_rejects_incomplete_raw_envelope():
    args=fixture();args[2]['choices'][0]['finish_reason']='length'
    args[3]['response_sha256']=args[0].digest(args[2])
    with pytest.raises(RuntimeError):validate_saved_completion(*args)


def test_bound_historical_paid_reply_can_be_checked_without_rewriting_charge():
    args=fixture();args[6].update(status='usage_recorded',usage=args[2]['usage'],charged_upper_usd='0.00014')
    before=deepcopy(args[1:]);assert validate_saved_completion(*args,already_settled=True)['already_settled']
    assert args[1:]==before
    args[6]['charged_upper_usd']='0'
    with pytest.raises(RuntimeError):validate_saved_completion(*args,already_settled=True)
