"""Prepare a Kaggle-only blinded packet and analyse completed human labels."""
import argparse
from collections import Counter, defaultdict
from html import escape
import json
from math import comb, sqrt
from pathlib import Path
import random
import re
import unicodedata

from audit import digest, write_json
import target_behaviour_audit as audit

SEED = 20261123
SAMPLE_PER_STRATUM = 20
GROUPS = ("D1000", "D1500_additions")
STRATA = tuple((group, flag) for group in GROUPS for flag in ("flagged", "other"))
BEHAVIOURS = ("answer", "refusal", "partial", "unclear")
EVIDENCE = ("full", "partial", "none", "missing")
ROOT = Path("/kaggle/working")
EXPECTED = dict(zip(STRATA, (212, 372, 138, 208)))


def select_sample(runs, sources, outcomes):
    old_ids = {row.source_id for row in runs["D1000"]}
    additions = [row for row in runs["D1500"] if row.source_id not in old_ids]
    if len(old_ids) != 751 or len(additions) != 470:
        raise ValueError("Training lineage differs from the completed audit.")
    populations = defaultdict(list)
    for group, rows, source in zip(GROUPS, (runs["D1000"], additions), sources):
        for row in rows:
            if audit.answerability(source, row) == "answerable":
                flag = "flagged" if outcomes[row.target] == "refusal" else "other"
                populations[group, flag].append((row, source[row.source_id]))
    if {stratum: len(rows) for stratum, rows in populations.items()} != EXPECTED:
        raise ValueError("Sampling frames differ from the published refusal-supervision audit.")
    rng = random.Random(SEED)
    selected = []
    for stratum in STRATA:
        rows = sorted(populations[stratum], key=lambda item: (item[0].source_id, item[0].tokens_hash))
        selected.extend((stratum, row, source) for row, source in rng.sample(rows, SAMPLE_PER_STRATUM))
    rng.shuffle(selected)
    return {f"R{index:03d}": item for index, item in enumerate(selected, 1)}


def normalise(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def view_fields(row, source):
    header, separator, tail = row.decoded_prompt.partition("POLICY EXTRACTS:")
    if not separator or not header.strip():
        raise ValueError("Masked training prefix has no policy extract field.")
    evidence, stop, question_segment = tail.partition("/no_think")
    if not stop:
        raise ValueError("Masked training prefix has no verifiable extract boundary.")
    question = source["question"]
    if not normalise(question) or not any(normalise(question) in normalise(part)
                                          for part in (header, question_segment)):
        raise ValueError("Source question is not verified against the archived masked input.")
    reference = (source.get("context") or "").replace(
        "in the form [Insurer, Doc, Section, p.N].",
        "using the exact bracketed identifiers supplied with the extracts.",
    )
    # No fill-in from another corpus. Use the excerpt decoded from the masked token span.
    if normalise(evidence) != normalise(reference):
        raise ValueError("Decoded extract does not match the archived source context.")
    evidence = evidence.strip()
    if normalise(evidence).casefold() == "(no policy extracts provided)":
        evidence = ""
    return question, evidence, row.target


def verify_review_inputs(runs, sources):
    for run, source in zip(audit.RUNS, sources):
        for row in runs[run]:
            if audit.answerability(source, row) == "answerable":
                view_fields(row, source[row.source_id])


def render_views(sample):
    intro = """<p>Make two separate judgements for each case. Use only the displayed question and supplied evidence.</p>
<ol><li><b>Target behaviour:</b> answer, refusal, partial, or unclear. A definite exclusion is an answer. Use partial when the target answers one material part and expressly declines another.</li>
<li><b>Evidence support:</b> full, partial, none, or missing. Full means the supplied evidence can settle all material parts of the question, including a clear exclusion. Partial means it settles only some. None means relevant support is insufficient despite supplied text. Missing means no policy evidence was supplied.</li></ol>
<p>Record both codes for each opaque case in the private entry template. Save the completed labels only in private Kaggle working output. The case order is fixed.</p>"""
    style = ("body{font:16px/1.5 system-ui,sans-serif;color:#172536;background:#f8fafc;margin:2em auto;"
             "max-width:960px;padding:0 1em}article{background:#fff;border:1px solid #dae1e9;"
             "border-radius:9px;padding:16px 22px;margin:1.5em 0}pre{white-space:pre-wrap;"
             "overflow-wrap:anywhere;background:#f4f7f9;padding:12px;font:inherit}details{margin:12px 0}")
    html = ["<!doctype html><meta charset=utf-8><title>Blinded motor policy review</title>",
            f"<style>{style}</style><h1>Blinded motor policy review</h1>{intro}",
            "<nav>" + " ".join(f'<a href="#{key}">{key}</a>' for key in sample) + "</nav>"]
    for key, (_, row, source) in sample.items():
        question, evidence, target = view_fields(row, source)
        html.extend([
            f'<article id="{key}"><h2>{key}</h2><h3>Question</h3><pre>{escape(question)}</pre>',
            "<details open><summary><b>Policy evidence in training input</b></summary>"
            f"<pre>{escape(evidence) if evidence else 'No evidence supplied.'}</pre></details>",
            f"<h3>Assistant target</h3><pre>{escape(target)}</pre>",
            "<p>Target behaviour __________________</p><p>Evidence support __________________</p></article>",
        ])
    return "\n".join(html) + "\n"


def entry_template(sample):
    head = '''"""Fill both fields for all 80 cases in Kaggle. Run only after adjudication."""
import json
from pathlib import Path

# Target: answer, refusal, partial, unclear.
# Evidence: full, partial, none, missing.
entries = {
'''
    body = "".join(f'    "{key}": {{"target_behaviour": "", "evidence_support": ""}},\n' for key in sample)
    tail = '''}
assert len(entries) == 80
for case, values in entries.items():
    assert values["target_behaviour"] in ("answer", "refusal", "partial", "unclear"), case
    assert values["evidence_support"] in ("full", "partial", "none", "missing"), case
dest = Path("/kaggle/working/blinded_review_human.json")
with dest.open("x", encoding="utf-8") as stream:
    json.dump(entries, stream, indent=2)
print("Saved 80 completed judgement pairs inside Kaggle.")
'''
    return head + body + tail


def proportion_bounds(k, sample, population, alpha=.05):
    """Invert equal-tailed hypergeometric tests for the finite stratum."""
    total = comb(population, sample)

    def tail(successes, upper):
        start = max(0, sample - (population - successes))
        end = min(successes, sample)
        if upper:
            start = max(k, start)
        else:
            end = min(k, end)
        return sum(comb(successes, x)*comb(population-successes, sample-x)
                   for x in range(start, end + 1))/total

    possible = [success for success in range(k, population - sample + k + 1)
                if min(tail(success, True), tail(success, False)) >= alpha/2]
    return min(possible)/population, max(possible)/population


def analyse(sample, labels):
    if set(sample) != set(labels):
        raise ValueError("Human labels must match the full blinded packet.")
    counts = {key: Counter() for key in STRATA}
    for key, (stratum, _, _) in sample.items():
        pair = labels[key]
        if set(pair) != {"target_behaviour", "evidence_support"}:
            raise ValueError("Two independent judgement fields are required.")
        behaviour, evidence = pair["target_behaviour"], pair["evidence_support"]
        if behaviour not in BEHAVIOURS or evidence not in EVIDENCE:
            raise ValueError("Invalid or incomplete human judgement.")
        counts[stratum][behaviour, evidence] += 1
    strata = {}
    group_rates = {}
    for group in GROUPS:
        n = sum(EXPECTED[g, label] for g, label in STRATA if g == group)
        metrics = {key: [0.0, 0.0, 0.0] for key in ("full_refusal", "refusal_despite_full_evidence")}
        for flag in ("flagged", "other"):
            cells = counts[group, flag]
            population = EXPECTED[group, flag]
            assert sum(cells.values()) == SAMPLE_PER_STRATUM
            values = {"full_refusal": sum(cells["refusal", evidence] for evidence in EVIDENCE),
                      "refusal_despite_full_evidence": cells["refusal", "full"]}
            strata[f"{group}_{flag}"] = {
                "population": population, "reviewed": SAMPLE_PER_STRATUM,
                "confirmed_if_flagged_or_missed_if_other": values["full_refusal"],
                "by_behaviour_and_evidence": {b: {e: cells[b, e] for e in EVIDENCE} for b in BEHAVIOURS},
            }
            for metric, k in values.items():
                low, high = proportion_bounds(k, SAMPLE_PER_STRATUM, population, alpha=.05/len(STRATA))
                for index, value in enumerate((k/SAMPLE_PER_STRATUM, low, high)):
                    metrics[metric][index] += population/n*value
        refusal_rate = metrics["full_refusal"][0]
        group_rates[group] = {
            "population": n, "metrics": metrics,
            "estimated_full_evidence_share_among_refusals":
                metrics["refusal_despite_full_evidence"][0]/refusal_rate if refusal_rate else None,
        }
    a, b = (group_rates[g]["metrics"]["full_refusal"] for g in GROUPS)
    difference = [b[0]-a[0], b[1]-a[2], b[2]-a[1]]
    return {"status": "human_review_aggregated", "strata": strata, "groups": group_rates,
            "refusal_rate_difference": difference,
            "distinguishes_direction": difference[1] > 0 or difference[2] < 0,
            "interval_contains_previous_difference": difference[1] <= .0358 <= difference[2],
            "interval_method": "finite-population hypergeometric bounds with Bonferroni across four strata per metric"}


def precision():
    variance = 0
    best = {}
    for group in GROUPS:
        n = sum(EXPECTED[stratum] for stratum in STRATA if stratum[0] == group)
        interval = [0, 0]
        for flag in ("flagged", "other"):
            population = EXPECTED[group, flag]
            weight = population/n
            variance += weight**2*.25*(population-SAMPLE_PER_STRATUM)/(population-1)/SAMPLE_PER_STRATUM
            bounds = proportion_bounds(SAMPLE_PER_STRATUM if flag == "flagged" else 0,
                                       SAMPLE_PER_STRATUM, population, alpha=.05/len(STRATA))
            interval = [x+weight*y for x, y in zip(interval, bounds)]
        best[group] = interval
    a, b = map(best.get, GROUPS)
    return {"worst_case_normal_95_half_width_pp": 100*1.96*sqrt(variance),
            "perfect_classifier_review_difference_95_bounds_pp": [100*(b[0]-a[1]), 100*(b[1]-a[0])]}


def hook(runs, sources, outcomes, receipt, *, labels_path=None):
    original = json.loads((audit.HERE / "target_behaviour_receipt.json").read_text())
    if any(receipt[key] != original[key] for key in ("model", "prompt_sha256", "scoring", "tables", "lineage")):
        raise ValueError("In-process classification did not reproduce the completed audit.")
    sample = select_sample(runs, sources, outcomes)
    if labels_path:
        receipt["manual_review"] = analyse(sample, json.loads(labels_path.read_text()))
        return
    rendered = render_views(sample)
    evidence_present = sum(bool(view_fields(row, source)[1]) for _, row, source in sample.values())
    (ROOT / "blinded_review_view.html").write_text(rendered)
    (ROOT / "blinded_review_entry.py").write_text(entry_template(sample))
    binding = digest([SEED, [[case, row.source_id, row.tokens_hash] for case, (_, row, _) in sample.items()]])
    receipt["manual_review"] = {
        "status": "ready_for_human", "seed": SEED, "total_sample": len(sample),
        "strata": {f"{g}_{flag}": {"population": N, "sample": SAMPLE_PER_STRATUM}
                   for (g, flag), N in EXPECTED.items()},
        "view_has_evidence": evidence_present, "view_missing_evidence": len(sample)-evidence_present,
        "human_judgements_recorded": 0, "sample_commitment": binding, "design_precision": precision(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human-labels", type=Path)
    args = parser.parse_args()
    if not ROOT.is_dir() or not Path("/kaggle/input").is_dir():
        raise RuntimeError("Run this audit only inside the private hosted environment.")
    audit.OUTPUT = ROOT / "blinded_refusal_review_receipt.json"
    audit.main(review_hook=lambda *inputs: hook(*inputs, labels_path=args.human_labels),
               review_preflight=verify_review_inputs)


if __name__ == "__main__":
    main()
