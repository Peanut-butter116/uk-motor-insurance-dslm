"""Admit only old, fully paid candidates excluded solely by the D1500 cap.

No calls, no charge changes, no removal of historical exclusions or failed rows.
"""
from copy import deepcopy
import json


def recover(generation, providers, system, runfolder, session, baseline, added, excluded, docs, protected, budget, quota):
    import hashlib
    from types import SimpleNamespace
    import jsonschema
    from cloud.d2000.generate import duplicate,preserved
    from cloud.d2000.saved_completion import validate_saved_completion
    from fast_campaign import technical_reasons
    from src.common import norm
    from src.response_contracts import contract
    candidates=[e for e in excluded if e.get('reasons')==['target_capacity']]
    def immutable_digest():
        return hashlib.sha256(json.dumps({'budget':budget,'quota':quota,'excluded':excluded},sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    before=immutable_digest()
    if len(candidates)>3:raise RuntimeError('Unexpected cap-only candidate boundary')
    packages={p['id']:p for p in generation.packages(SimpleNamespace(run=runfolder,docs=docs))}
    _,response_schema=contract('teacher',generation.TEACHER_PROMPT)
    dataset_schema=json.loads((session/'uk-insurance-QA-data/config/dataset_schema.json').read_text())
    report={'generation_calls':0,'billing_changes':0,'historical_exclusions_removed':0,
            'candidates':len(candidates),'admitted':0,'checks':[]}
    cache=runfolder/'provider_cache/kelly'
    for exclusion in candidates:
        check={'original_example_id':(exclusion.get('row') or {}).get('example_id')}
        try:
            row=deepcopy(exclusion['row']);package=packages[exclusion['package_id']]
            assert package['document']['insurer']=='Hastings Direct' and row['generation_model']=='grok-4.6'
            messages=[{'role':'system','content':system},{'role':'user','content':generation.TEACHER_PROMPT+package['context']}]
            body={'model':'grok-4.6','messages':messages,'temperature':0,'max_tokens':4096,'stream':False,'response_format':{'type':'json_object'}}
            ident=providers.digest({'provider':'kelly','body':body,'schema':response_schema,'stage':'fast_generation_unverified_v1'})
            canonical=json.loads((cache/(ident+'.json')).read_text());history=json.loads((cache/(ident+'.attempts.json')).read_text())
            request=canonical['request_sha256'];raw=json.loads((cache/(request+'.raw.json')).read_text())
            matches=[i for i,e in enumerate(budget['entries']) if e['request_sha256']==request]
            assert len(matches)==1 and matches[0]<86
            qi=history[-1]['reservation']
            proof=validate_saved_completion(providers,body,raw,canonical,history,quota['entries'][qi],budget['entries'][matches[0]],response_schema,
                {'request_sha256':request,'quota_index':qi,'budget_index':matches[0]},already_settled=True)
            assert exclusion['item'] in canonical['answer']['records']
            expected=generation.candidate(package,exclusion['item'],canonical)
            expected.update(validation_status='schema_checked',validation_method='deterministic_only_no_independent_verification')
            expected['provenance'].update(verification_status='unverified',generation_campaign='d1500_kelly_v1',generator_worker='kelly_grok_46')
            assert expected==row
            jsonschema.validate(row,dataset_schema)
            combined=preserved(baseline,added)
            reasons=technical_reasons(row,docs,session/'uk-insurance-dslm-data',{norm(r['question']) for r in combined},protected)
            if duplicate(row['question'],combined):reasons.append('near_duplicate_question')
            if row['example_id'] in {r['example_id'] for r in combined}:reasons.append('duplicate_id')
            if len(combined)>=1988:reasons.append('target_capacity')
            check.update(proof=proof,original_budget_index=matches[0],reasons=sorted(set(reasons)))
            if not reasons:
                added.append(deepcopy(row));report['admitted']+=1;check['admitted']=True
            else:check['admitted']=False
        except (AssertionError,OSError,KeyError,ValueError,TypeError,RuntimeError,jsonschema.ValidationError):
            check.update(admitted=False,reasons=['exact_original_cap_candidate_proof_or_current_checks_failed'])
        report['checks'].append(check)
    if immutable_digest()!=before:raise RuntimeError('Historical cap recovery mutated protected inputs')
    report['historical_budget_quota_exclusions_sha256_preserved']=before
    return report
