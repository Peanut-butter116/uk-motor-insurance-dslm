"""Check the public research handover without accessing private data or networks."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
FINAL = REPORTS / 'd2000_ministral3b_evaluation'
REVIEWED_DOCUMENTS = {
    Path("deliverables/TechM_Internship_Report.docx"): "f0e080af049148919d0e0332d2794c92d442bce246321ab678917fe0ef7c4b96",
    Path("deliverables/TechM_Presentation.pptx"): "eb20b0a91f5b415538601392d220fe8031b07f021c12741b4130040dd02801ad",
    Path("deliverables/TechM_White_Paper.docx"): "253c7b6f2179b857614664e46e60345c0606ad4a2c6f8cc445dd66861b64230e",
}


def check():
    for name, digest in REVIEWED_DOCUMENTS.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    with (REPORTS / 'analysis/TechM_Evidence_Register.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row['Denominator']:
            rate = int(row['Numerator']) * 100 / int(row['Denominator'])
            assert abs(rate - float(row['Percent or score'])) < 0.00051, row
    review = json.loads((FINAL / 'shared_correctness_aggregate.json').read_text())
    assert review['questions'] == 76 and review['answerable'] == 67
    for metric in ('shared_correctness', 'all_correctness', 'all_correct_and_supported'):
        group = review[metric]
        assert sum(group['pairs'].values()) == group['n']
        for run, count in group['confirmed'].items():
            matches = [r for r in rows if r['Run'] == run and r['Measure'] == metric]
            assert len(matches) == 1 and int(matches[0]['Numerator']) == count
    q = json.loads((FINAL / 'qwen_postcheck_aggregate.json').read_text())
    assert sum(q['outcomes'].values()) == 76
    assert q['outcomes']['SHOW'] + q['outcomes']['REFUSE'] == q['checked_candidates'] == 63
    assert sum(q['known_errors'].values()) == 18
    sensitivity = json.loads((FINAL / 'refusal_sensitivity_aggregate.json').read_text())
    with (FINAL / 'paired_temperature_comparison.csv').open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            metric = row['metric']
            for run in ('t05', 't08'):
                historical = sensitivity[run]['historical'][metric]
                revised = sensitivity[run]['normalized'][metric]
                assert historical == [int(row[run + '_numerator']), int(row[run + '_denominator'])]
                assert revised == [historical[0] + (metric in {'parsed', 'correct_refusals'}), historical[1]]
    transitions = sensitivity['normalized_paired_transitions']
    assert sum(transitions['answerable'].values()) == 67
    assert sum(transitions['unanswerable'].values()) == 9

    training = REPORTS / 'd2000_ministral3b_training'
    export = json.loads((training / 'export_receipt.json').read_text())
    checkpoint = json.loads((training / 'run_receipt.json').read_text())
    assert export['source_rows'] == export['training_rows'] + export['validation_rows'] + export['excluded_rows']
    assert sum(export['exclude_reason_counts'].values()) == export['excluded_rows']
    assert checkpoint['manifest_sha256'] == export['bundle_manifest_sha256']
    assert checkpoint['training_rows'] == export['training_rows']
    assert checkpoint['validation_rows'] == export['validation_rows']
    assert checkpoint['reload_passed'] and checkpoint['publication_readback_passed']
    print(f"Verified {len(REVIEWED_DOCUMENTS)} documents and {len(rows)} register rows.")


if __name__ == '__main__':
    check()
