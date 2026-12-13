"""Private final research report from audited aggregates; no provider dispatch."""
import json
from pathlib import Path
from cloud.d1500_reproduction.judge_checkpoint import write


def render(folder, summary, accounting, comparison, common=None, execution=None):
    folder=Path(folder)
    if not folder.resolve().is_relative_to(Path('/kaggle/working')):
        raise RuntimeError('Research reporting remains private hosted')
    report={'schema':'d1500-final-private-report/1','primary':summary,'accounting':accounting,
            'historical_comparison':comparison,'common_current_Gemini':common,'execution':execution,
            'completion_status':'COMPLETE' if summary['unique_judged']==304 else 'PARTIAL'}
    write(folder/'results/final_report.json',report)
    text=['# D1500 frozen-response evaluation', '',
          f"Execution status: {report['completion_status']}. Strictly validated {summary['unique_judged']}/304 saved responses. "
          f"Unjudged: {304-summary['unique_judged']}. Missing results remain missing.", '',
          '## Primary judge coverage', '',
          '| Judge | Model | Unique attempted | Validated | Request attempts | Unreconciled reservations USD |',
          '|---|---|---:|---:|---:|---:|']
    for provider,row in accounting['phases']['D1500_primary'].items():
        text.append(f"| {provider} | {row['requested_model']} | {row['unique_responses_attempted']} | "
                    f"{row['unique_responses_validated']} | {row['request_attempts']} | {row['unreconciled_reservations_usd']} |")
    text+=['', '## Matched D1000 and D1500 benchmark', '',
           'The full table uses the identical 76 questions. SFT used 751 versus 1221 actual training rows. '
           'The original canonical dataset labels D1000 and D1500 are not the actual fine-tuning row counts.', '',
           '| Run | Condition | Judged/76 | Correctness | Reference support | Citation support | Citation resolution | Balanced abstention | Parse rate |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    def percent(value):return 'Pending/NA' if value is None else f'{100*value:.2f}%'
    for row in comparison['table']:
        values=[percent(row.get(k)) for k in ('correctness','reference_support','citation_support','citation_resolution','balanced_abstention','parse_rate')]
        text.append(f"| {row['experiment']} | {row['condition']} | {row['judged']}/76 | "+' | '.join(values)+' |')
    text+=['', 'All denominators, appropriate/false refusal rates, refusal correctness, percentage-point changes, '
           'matched question IDs and complete-case paired bootstrap intervals are retained in final_report.json '
           'and d1000_d1500_primary_comparison.json. Citation resolution tests recognized evidence identifiers; '
           'citation support is a separate semantic assessment. Original parse rate means refusal or a recognized citation.', '',
           '## Costs', '',
           f"Conservative recorded usage plus unresolved reservations: ${accounting['cost_plus_reservations_usd_conservative']} "
           'across calibration, smoke, retries and comparison. Combined authorised cap: $40. '
           'This is not an independently reconciled Kelly invoice total. Missing usage retains its reservation. '
           'Both keys share the owner-verified account; automatic recharge remains off.', '',
           '## Comparability', '',
           'Historical judges were Groq openai/gpt-oss-120b and Gemini gemini-3.5-flash-lite. '
           'Current primary judges use Kelly xAI grok-4.6 and Kelly gemini-3.5-flash-lite. '
           'Original rubric, validators, metric definitions and fictional calibration anchors were retained. '
           'Gemini uses a JSON-object carrier with the full original schema in its prompt. '
           'Citation transport duplicates the same answer/evidence literally to clarify exact quoting; '
           'raw replies and scores are never edited. Fixed stratified disjoint assignment replaces historical dynamic claims. '
           'Immutable judge weights were not recorded. Primary comparisons therefore retain judge-model confounding. '
           'Source count and generator/source composition changed together, preventing a causal size-only conclusion. '
           'Historical totals remain 912 responses, 833 uniquely judged and 79 unresolved; no old vote is adopted as a new vote.', '',
           '## Private artifacts', '',
           f'Runtime folder: `{folder}`. Raw request and response journal: `requests.jsonl`. '
           'Per-response status: `response_status.json`. Scores and tables: `results/`. '
           'Final persistence receipt is written only after full private cloud hash readback.']
    if common:
        text+=['', 'The optional common-current-Gemini comparison is in `common_Gemini_comparison.json`. '
               'It rejudges only eligible historical answers on the fixed current Gemini cohort, excludes historical '
               'unknown requests and makes no second D1500 judge call.']
    if execution:text+=['', 'Execution source and Git state: `'+json.dumps(execution,sort_keys=True)+'`.']
    target=folder/'results/final_report.md';target.write_text('\n'.join(text)+'\n');target.chmod(0o600)
    return report
