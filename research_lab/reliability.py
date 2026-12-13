"""Read-only cloud audit and hash-bound private human review. No implicit retries."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from experiments import core
from research_lab.backend import private_path, fingerprint


def category(error):
    text=str(error).lower()
    for name, words in [
        ('truncated_output',('incomplete','truncat','finish_reason')),
        ('malformed_citation',('citation','evidence_span','reference_span','span id')),
        ('json_parsing',('jsondecode','json parse','invalid json','json_validate_failed')),
        ('schema_validation',('schema','field','fact_scores','invalid score','boolean','arity')),
        ('api_rate_limit',('429','rate limit','quota')),
        ('api_server_error',('500','502','503','504')),
        ('transport_failure',('timeout','connection','network'))]:
        if any(w in text for w in words):return name
    return 'other_validation_error'


def audit(root):
    from cloud.d1000 import judging
    from cloud.single_judge_fast.protocol import load_validated,select,unknown_ids,MODELS
    root=private_path(root);candidates=judging.tasks(root)
    votes=load_validated(root,candidates);chosen=select(votes)
    unknown=set().union(*(unknown_ids(root,candidates,p) for p in MODELS))
    counts=Counter();statuses=Counter();exhausted=set()
    for p in (root/'judge_runtime/evaluation_cache_v2').glob('*/*.attempts.json'):
        history=json.loads(p.read_text())
        for h in history:
            statuses[h['status']]+=1
            if h.get('validation_error'):counts[category(h['validation_error'])]+=1
        if history and history[-1]['status']=='known_invalid' and len(history)>=3:exhausted.add(p.stem)
    return {'protocol':'d1000-single-judge-fast-v1','responses':len(candidates),
            'unique_judged':len(chosen),'missing':len(candidates)-len(chosen),
            'protected_requests':len(unknown),'protected_unjudged':len(unknown-set(chosen)),
            'attempt_error_categories':dict(counts),'attempt_states':dict(statuses),
            'exhausted_provider_task_histories':len(exhausted),'new_calls':0,'recovered_this_audit':0,
            'human_reviews_performed':0,'denominator_note':'Error counts are attempts, not unique missing responses'}


def recovery_candidates(root):
    """Return only untouched/safely resumable original tasks; never reset histories."""
    from cloud.d1000 import judging,judge_recovery as jr
    from cloud.single_judge_fast.protocol import load_validated,select,unknown_ids,MODELS
    root=private_path(root);pairs=judging.tasks(root);covered=set(select(load_validated(root,pairs)))
    unknown=set().union(*(unknown_ids(root,pairs,p) for p in MODELS));result={p:[] for p in MODELS}
    for task,_ in pairs:
        if task['evaluation_id'] in covered|unknown:continue
        for p in MODELS:
            key=core.digest({'task':task,'provider':p,'model':MODELS[p],'protocol':jr.PROTOCOL})
            path=root/'judge_runtime/evaluation_cache_v2'/p/(key+'.attempts.json')
            h=json.loads(path.read_text()) if path.exists() else []
            if len(h)<3 and (not h or h[-1]['status']=='known_invalid'):
                result[p].append(task)
    return result


def export_review(records, destination):
    """Private JSON review avoids spreadsheet formula execution and keeps blanks."""
    if len({r['record_id'] for r in records})!=len(records):raise ValueError('Duplicate review record IDs')
    dest=core.private_output(private_path(destination));dest.chmod(0o700)
    clean=[]
    for r in records:
        clean.append({'record_id':r['record_id'],'record_sha256':fingerprint(r),
                      'input':r,'human_correctness':None,'human_citation_support':None,
                      'reviewer':None,'reviewed_at':None,'reason':None})
    core.write_json(dest/'review.json',clean)
    core.write_json(dest/'manifest.json',{'source_sha256':fingerprint(records),'rows':len(clean),
                                        'reviews_completed':0,'sheet_sha256':core.sha(dest/'review.json')})
    for p in dest.iterdir():p.chmod(0o600)
    return {'rows':len(clean),'reviews_completed':0}


def import_review(source_records, sheet):
    source={r['record_id']:r for r in source_records};rows=json.loads(private_path(sheet).read_text());seen=set();labels=[]
    for r in rows:
        ident=r['record_id']
        if ident in seen or ident not in source or r['record_sha256']!=fingerprint(source[ident]) or r['input']!=source[ident]:
            raise ValueError('Review identity/input mismatch')
        seen.add(ident)
        if r['human_correctness'] is None:continue
        if (type(r['human_correctness']) not in (int,float) or r['human_correctness'] not in (0,.5,1)
                or not r.get('reviewer') or not r.get('reason') or not r.get('reviewed_at')):
            raise ValueError('Unattributed or invalid human label')
        datetime.fromisoformat(r['reviewed_at'])
        if (r.get('human_citation_support') is not None and
                (type(r['human_citation_support']) not in (int,float) or r['human_citation_support'] not in (0,.5,1))):
            raise ValueError('Invalid human support label')
        labels.append(r)
    return labels
