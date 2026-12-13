"""Safe aggregate accounting; incomplete usage never becomes a zero-cost claim."""
from collections import Counter
from decimal import Decimal

from cloud.d1500_reproduction.kelly_runtime import MODELS, Validators


def summarise(runtime, candidates, common_ids=()):
    primary = {task['evaluation_id'] for task, _ in candidates}
    common = set(common_ids)
    phases = {'D1500_primary': primary, 'common_judge_D1000': common}
    latest = list(runtime.latest().values())
    anchors = {event['evaluation_id'] for event in latest if event['evaluation_id'].startswith('fictional-')}
    phases['fictional_calibration'] = anchors
    if any(e['evaluation_id'] not in primary | common | anchors for e in latest):
        raise RuntimeError('Unaccounted paid request namespace')
    report = {'schema': 'd1500-kelly-accounting/1', 'combined_cap_usd': str(runtime.cap),
              'exact_Kelly_invoice_cost_verified': False, 'reconciled_invoice_cost_usd': None,
              'phases': {}}
    for phase, identifiers in phases.items():
        providers = {}
        for provider in MODELS:
            events = [e for e in latest if e['evaluation_id'] in identifiers and e['provider'] == provider]
            accepted = {e['evaluation_id'] for e in events if e['status'] == 'success'}
            known_cost = sum((Decimal(e['cost_usd']) for e in events if 'cost_usd' in e), Decimal(0))
            reserved = sum((Decimal(e['reservation_usd']) for e in events if 'cost_usd' not in e), Decimal(0))
            observed_prompt = observed_output = missing_usage = json_valid = json_denominator = 0
            model_names = Counter()
            for event in events:
                raw = event.get('raw', {})
                usage = raw.get('usage', {})
                if type(usage.get('prompt_tokens')) is int and type(usage.get('completion_tokens')) is int:
                    observed_prompt += usage['prompt_tokens']
                    observed_output += usage['completion_tokens']
                else:
                    missing_usage += 1
                if raw.get('choices'):
                    json_denominator += 1
                    try:
                        Validators.parse_json_content(raw['choices'][0]['message']['content'])
                        json_valid += 1
                    except (ValueError, KeyError, TypeError):
                        pass
                    name = raw.get('model')
                    model_names[name if isinstance(name, str) and len(name) <= 128 else 'NOT_REPORTED'] += 1
            providers[provider] = {
                'requested_model': MODELS[provider], 'request_attempts': len(events),
                'unique_responses_attempted': len({e['evaluation_id'] for e in events}),
                'unique_responses_with_HTTP_reply': len({e['evaluation_id'] for e in events if 'raw' in e}),
                'unique_responses_validated': len(accepted),
                'observed_prompt_tokens': observed_prompt, 'observed_output_tokens': observed_output,
                'requests_with_missing_usage': missing_usage,
                'usage_cost_usd_conservative': str(known_cost),
                'unreconciled_reservations_usd': str(reserved),
                'cost_plus_reservations_usd_conservative': str(known_cost + reserved),
                'request_status_counts': dict(Counter(e['status'] for e in events)),
                'reported_response_model_counts': dict(model_names),
                'judge_content_JSON_parse_numerator': json_valid,
                'judge_content_JSON_parse_denominator': json_denominator,
                'judge_content_JSON_parse_rate': json_valid/json_denominator if json_denominator else None}
        report['phases'][phase] = providers
    report['all_request_attempts'] = len(latest)
    report['cost_plus_reservations_usd_conservative'] = str(runtime.exposure())
    report['remaining_authorised_budget_usd_conservative'] = str(runtime.cap-runtime.exposure())
    report['billing_note'] = ('Recorded usage is priced conservatively without cached-input discounts. '
        'Missing/rejected/unknown usage retains reservations. This is not a reconciled Kelly invoice total. '
        'Observed-token totals cover only requests with explicit usage; missing usage is not asserted to be zero.')
    return report
