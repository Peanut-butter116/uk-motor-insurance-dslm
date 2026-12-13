"""Verify and render the aggregate D1000/D1500 target-behaviour receipt."""
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import sys

from audit import sha
from target_behaviour_audit import (ANSWERABILITY, LABELS, MODEL_INPUT, MODEL_PROMPT, PINS,
                                   PROMPT_VERSION, RUNS)


def row_count(table):
    return sum(value for row in table.values() for value in row.values())


def refusals(table, answerable_only=False):
    if answerable_only:
        return table["answerable"]["refusal"]
    return sum(row["refusal"] for row in table.values())


def sum_tables(tables):
    tables = list(tables)
    return {answerability: dict(sum((Counter(table[answerability]) for table in tables), Counter()))
            for answerability in ANSWERABILITY}


def verify(receipt):
    assert receipt["status"] == "complete" and receipt["scope"] == "assistant_target_behaviour"
    assert receipt["model"] == MODEL_INPUT and receipt["prompt_version"] == PROMPT_VERSION
    assert receipt["prompt_sha256"] == sha(MODEL_PROMPT)
    assert receipt["candidate_verification"]["distinct"]
    assert receipt["candidate_verification"]["token_count_per_code"] == 1
    assert receipt["targets_scored"] == receipt["classifier_inputs"]["model_targets"]
    for run, table in receipt["tables"].items():
        v, n, _, manifest, _ = PINS[run]
        info = receipt["exports"][run]
        assert info["training_rows"] == n == row_count(table)
        assert info["bundle_manifest_sha256"] == manifest and info["archive_version"] == v
        assert info["validation_rows"] == 83
        assert set(table) == set(ANSWERABILITY)
        assert all(set(row) == set(LABELS.values()) and all(type(n) is int and n >= 0 for n in row.values())
                   for row in table.values())
        assert 0 <= receipt["source_link_counts"][run] <= info["training_rows"]
        fixed = receipt["fixed_template_tables"][run]
        assert refusals(fixed) == row_count(fixed) == info["fixed_template_refusals"]
        assert refusals(fixed, True) <= refusals(table, True)
    assert set(receipt["tables"]) == set(RUNS)
    assert receipt["exports"]["D1000"]["fixed_template_refusals"] == 28
    assert [sum(receipt["tables"]["D1000"][a].values()) for a in ANSWERABILITY] == [584, 167, 0, 0]
    lineage = receipt["lineage"]
    for run in RUNS:
        parts = [pair[run] for pair in lineage["matched"].values()]
        parts.extend([lineage["unmatched_D1000"]] if run == "D1000" else lineage["unmatched_D1500"].values())
        reconstructed = sum_tables(parts)
        assert all(Counter(reconstructed[a]) == Counter(receipt["tables"][run][a]) for a in ANSWERABILITY)
        assert lineage["exact_repeat_rows"][run] == (
            receipt["exports"][run]["training_rows"] - receipt["exports"][run]["unique_encoded_rows"])
    assert row_count(lineage["matched"]["shared_unchanged_encoding"]["D1000"]) == lineage["shared_exact_encoded_rows"]


def fraction_text(n, d):
    return f"{n:,}/{d:,} ({n/d:.2%})" if d else f"{n:,}/0 (unavailable)"


def compare(rows, answerable_only):
    rates = [(refusals(table, answerable_only),
              sum(table["answerable"].values()) if answerable_only else row_count(table)) for table in rows]
    (n0, d0), (n1, d1) = rates
    delta = Fraction(100*n1, d1) - Fraction(100*n0, d0) if d0 and d1 else None
    return rates, delta


def shift(delta):
    return f"{float(delta):+.2f} pp" if delta is not None else "unavailable"


def render_table(run, table):
    header = ("| Recorded answerability | Answer | Refusal | Partial answer and decline | Unclear | Total |\n"
              "| --- | ---: | ---: | ---: | ---: | ---: |")
    lines = [f"## {run} training targets", "", header]
    totals = Counter()
    for outcome, cells in table.items():
        totals.update(cells)
        counts = (*[cells[label] for label in LABELS.values()], sum(cells.values()))
        lines.append(f"| {outcome.capitalize()} | " + " | ".join(f"{n:,}" for n in counts) + " |")
    counts = (*[totals[label] for label in LABELS.values()], sum(totals.values()))
    lines.append("| **Total** | " + " | ".join(f"{n:,}" for n in counts) + " |")
    return "\n".join(lines)


def make_report(receipt):
    verify(receipt)
    run_tables = [receipt["tables"][run] for run in RUNS]
    overall, overall_delta = compare(run_tables, False)
    answerable, answerable_delta = compare(run_tables, True)
    fixed = receipt["fixed_template_tables"]
    lineage = receipt["lineage"]
    new = lineage["unmatched_D1500"]["new_source_example"]
    other_added = {kind: row_count(t) for kind, t in lineage["unmatched_D1500"].items()
                   if kind != "new_source_example"}
    shared = lineage["shared_exact_encoded_rows"]
    changed = lineage["matched"]["changed_target"]
    changed_count = row_count(changed["D1500"])
    same_target = row_count(lineage["matched"]["same_target_changed_encoding"]["D1500"])
    removed = row_count(lineage["unmatched_D1000"])
    controls = receipt["fictional_controls"]
    false_refusals = sum(labels.get("refusal", 0) for expected, labels in controls["by_expected"].items()
                         if expected != "refusal")
    missed_refusals = sum(n for label, n in controls["by_expected"]["refusal"].items() if label != "refusal")
    control_note = (f" It overcalled refusal on {false_refusals} control(s) and missed refusal on "
                    f"{missed_refusals} control(s)." if false_refusals or missed_refusals else "")
    if false_refusals == missed_refusals == 1:
        control_note = " It overcalled refusal on one control and missed refusal on another."
    unchanged_tables = lineage["matched"]["shared_unchanged_encoding"]
    explained_by_additions = (not any((changed_count, same_target, removed, *other_added.values()))
                              and unchanged_tables["D1000"] == unchanged_tables["D1500"])
    attribution = (" The added rows account for the full change in refusal counts."
                   if explained_by_additions else "")
    if answerable_delta is not None and answerable_delta > 0:
        inference = ("The rise in the refusal share for answerable-labelled training rows is consistent "
                     "with increased refusal supervision and could help explain the observed over-refusal.")
    elif answerable_delta is not None and answerable_delta == 0:
        inference = ("The refusal share for answerable-labelled training rows stayed flat. "
                     "This comparison provides no evidence of disproportionate refusal supervision in that group.")
    elif answerable_delta is not None:
        inference = ("The refusal share for answerable-labelled training rows fell. Any increase in absolute "
                     "refusal count needs to be read alongside the larger training denominator.")
    else:
        inference = "The answerable-labelled refusal shares could not be compared."
    difference = "more" if overall[1][0] > overall[0][0] else "fewer" if overall[1][0] < overall[0][0] else "the same number of"
    percent_change = ("a higher" if overall_delta > 0 else "a lower" if overall_delta < 0 else "the same")
    answerable_difference = answerable[1][0] - answerable[0][0]

    comparison = [
        "| Run | Refusal targets among all training rows | Refusal targets among rows recorded answerable |",
        "| --- | ---: | ---: |",
        *[f"| {run} | {fraction_text(*overall[i])} | {fraction_text(*answerable[i])} |"
          for i,run in enumerate(RUNS)],
        f"| **D1500 minus D1000** | **{shift(overall_delta)}** | **{shift(answerable_delta)}** |",
    ]
    return "\n\n".join([
        "# Ministral 3B training target behaviour",
        (f"D1500 had {difference} refusal targets and {percent_change} overall refusal share. "
         f"The absolute change among rows recorded as answerable was {answerable_difference:+,} refusal targets. "
         "The behavioural labels combine exact matching for fixed templates with model estimates for the remaining targets."),
        "\n".join(comparison),
        ("Both rates count the refusal column only. Partial answers that decline a separate part "
         "remain in their own column. The answerable-only denominator uses the recorded source label."),
        *(render_table(run, table) for run,table in zip(RUNS,run_tables)),
        "## Source lineage",
        (f"The audit matched {shared:,} rows with the same source ID and identical encoded prompt, "
         f"assistant supervision mask and answer tokens. It found {changed_count:,} matched rows with changed target text, "
         f"{same_target:,} matched rows with unchanged targets but different encoding, and {removed:,} unmatched D1000 rows. "
         f"Exact repeated encoded rows beyond the first copy numbered {lineage['exact_repeat_rows']['D1000']:,} in "
         f"D1000 and {lineage['exact_repeat_rows']['D1500']:,} in D1500. The analysis counted every stored train row."),
        (f"D1500 added {row_count(new):,} rows with source IDs absent from the original D1000 source pool. "
         f"Those rows supplied {fraction_text(refusals(new),row_count(new))} refusal targets, including "
         f"{fraction_text(refusals(new,True),sum(new['answerable'].values()))} among their answerable-labelled rows. "
         f"The other unmatched D1500 rows comprised {other_added['unmatched_original_source_id']:,} with original source "
         f"IDs and {other_added['unlinked']:,} without a source link. Matched rows with changed targets contributed "
         f"{refusals(changed['D1500']) - refusals(changed['D1000']):+,} net refusal targets.{attribution}"),
        "## Verification and interpretation",
        ("The audit read the final `bundle/ministral3b-train.jsonl` from completed D1000 archive v445 "
         "and D1500 archive v26. It checked each archive, the bundle hash and completed-run binding, "
         "decoded the contiguous supervised labels using each archived tokenizer and excluded the 83 validation "
         "rows per run. The underlying source exports supplied the recorded answerability only after classification. "
         "[D1000 training inventory](training_inventory.json) · "
         "[D1500 final audit](../d1500_reproduction_20261111/final26_cpu_audit_passed.json)"),
        (f"The exact-template rule reproduced all 28 known D1000 refusals, including "
         f"{refusals(fixed['D1000'],True)} recorded as answerable. D1500 had {refusals(fixed['D1500']):,} fixed "
         f"refusals, including {refusals(fixed['D1500'],True)} recorded as answerable. The attached Qwen2.5-1.5B-Instruct "
         f"model used the four-choice rubric on {receipt['targets_scored']:,} distinct remaining target texts. "
         "The same target text received the same judgement wherever it appeared. The classifier saw only the target text "
         f"and rubric. It matched {controls['matched']}/{controls['total']} fictional controls.{control_note} Project-target "
         "classification accuracy remains unmeasured. [Rubric](TARGET_BEHAVIOUR_PROMPT.md) · "
         "[Private Kaggle job](https://www.kaggle.com/code/scarletthe0116/motor-d1000-d2000-source-mix-audit) · "
         "[Aggregate receipt](target_behaviour_receipt.json)"),
        (f"{inference} The classifier errors warrant caution about the size of the estimated shift. "
         "In the paired evaluation, refusals on the 67 answerable questions rose from "
         "54 to 66 for closed-book SFT and from 7 to 15 for SFT plus RAG. Establishing causality would "
         "require a controlled rerun. [Evaluation comparison](../analysis/D1500_Metrics.csv)"),
    ]) + "\n"


if __name__ == "__main__":
    receipt = json.loads(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(make_report(receipt))
