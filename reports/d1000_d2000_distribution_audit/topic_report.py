"""Render the finished, aggregate-only private topic receipt."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import json
from pathlib import Path

from topic_audit import GROUPS, HERE, PROMPT_VERSION, sha, topics

HEADERS = ("Category", "D1000 n", "D1000 %", "D2000-only n", "D2000-only %",
           "D2000 overall n", "D2000 overall %", "Change from D1000 to D2000 (percentage points)")
FAILURE = "classification_failed"


def summarize(receipt, labels):
    expected = dict(zip(GROUPS, (1000, 988)))
    total = sum(expected.values())
    assert receipt["scope"] == "full_source_topics" and receipt["status"] == "complete"
    assert receipt["expected"] == expected and receipt["hastings_direct_additions"] == 988
    assert receipt["prompt_version"] == PROMPT_VERSION
    assert receipt["prompt_sha256"] == sha(HERE / "TOPIC_PROMPT.md")
    size = receipt["chunk_size"]
    assert set(receipt["chunks"]) == {str(i) for i in range((total + size - 1) // size)}
    counts = {group: Counter() for group in GROUPS}
    retried = Counter()
    for number, chunk in receipt["chunks"].items():
        assert set(chunk["counts"]) == set(chunk["retried"]) == set(GROUPS)
        assert sum(sum(c.values()) for c in chunk["counts"].values()) == min(size, total - size * int(number))
        for group, entries in chunk["counts"].items():
            assert set(entries) == set(labels)
            assert all(type(n) is int and n >= 0 for n in entries.values())
            retries = chunk["retried"][group]
            assert type(retries) is int and entries[FAILURE] <= retries <= sum(entries.values())
            retried[group] += retries
            counts[group].update(entries)
    assert {group: sum(c.values()) for group, c in counts.items()} == expected
    rows = []
    for label in labels:
        left, added = (counts[key][label] for key in GROUPS)
        overall = left + added
        shares = [Fraction(100 * n, d) for n, d in zip((left, added, overall), (1000, 988, 1988))]
        rows.append((label, left, shares[0], added, shares[1], overall, shares[2], shares[2] - shares[0]))
    assert sum(row[5] for row in rows) == 1988
    assert all(row[1] + row[3] == row[5] for row in rows)
    return rows, retried


def format_row(row, markdown=False):
    cells = [str(v) if isinstance(v, (int, str)) else f"{float(v):.2f}" for v in row]
    if markdown:
        for i in (2, 4, 6):
            cells[i] += "%"
        cells[7] = f"{float(row[7]):+.2f}"
    return cells


def describe(row, n_pos, pct_pos):
    return f"`{row[0]}` {row[n_pos]:,} ({float(row[pct_pos]):.2f}%)"


def draw_chart(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ordered = sorted((row for row in rows if row[0] != FAILURE),
                     key=lambda row: (row[0] == "other_unclear", -row[5], row[0]))
    failed = next(row for row in rows if row[0] == FAILURE)
    names = [row[0].replace("_", " ").capitalize() for row in ordered]
    left, added = ([float(row[i]) for row in ordered] for i in (2, 4))
    peak = max(left + added)
    fig, (ax, failure_ax) = plt.subplots(figsize=(10, 7.4), nrows=2,
                                          gridspec_kw={"height_ratios": [11, 1]})
    fig.subplots_adjust(left=.35, right=.94, bottom=.10, top=.83, hspace=.52)
    fig.text(.35, .94, "Motor insurance question topics", fontsize=17, weight="bold")
    fig.text(.35, .895, "LLM-assigned share of all records in each cohort", fontsize=10, color="#43536a")
    y = range(len(ordered))
    ax.barh([index - .19 for index in y], left, height=.33, color="#203f6b", label="D1000 (1,000)")
    ax.barh([index + .19 for index in y], added, height=.33, color="#17837f", label="D2000-only (988)")
    ax.set_yticks(list(y), names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max(peak * 1.17, 1))
    rates = [float(failed[i]) for i in (2, 4)]
    failure_ax.barh([-.19, .19], rates, height=.33, color=["#203f6b", "#17837f"])
    failure_ax.set_yticks([0], ["Classification failed"], fontsize=9)
    failure_ax.set_ylim(.52, -.52)
    failure_ax.set_xlim(0, 100)
    failure_ax.set_xlabel("Failure share (0–100% scale)")
    for index, rate in enumerate(rates):
        failure_ax.text(min(rate + 1.4, 99), -.19 + index * .38, f"{rate:.1f}%",
                        ha="left" if rate < 90 else "right", va="center", fontsize=8)
    for axes in (ax, failure_ax):
        axes.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        axes.set_axisbelow(True)
        axes.grid(axis="x", color="#d9e1e8", linewidth=.6)
        axes.tick_params(axis="both", length=0, pad=6)
        for spine in axes.spines.values():
            spine.set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncols=2, frameon=False, borderaxespad=0)
    for index, (a, b) in enumerate(zip(left, added)):
        ax.text(a + peak * .014, index - .19, f"{a:.1f}%", va="center", fontsize=8, color="#203f6b")
        ax.text(b + peak * .014, index + .19, f"{b:.1f}%", va="center", fontsize=8, color="#146561")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def write_report(rows, retried, receipt, output):
    named = [r for r in rows if r[0] not in {"other_unclear", FAILURE}]
    named_overall = sorted((r for r in named if r[5]), key=lambda r: (-r[5], r[0]))[:3]
    named_additions = sorted((r for r in named if r[3]), key=lambda r: (-r[3], r[0]))
    if len(named_additions) > 3:
        named_additions = [r for r in named_additions if r[3] >= named_additions[2][3]]
    positive = sorted((r for r in rows if r[0] != FAILURE and r[7] > 0),
                      key=lambda r: (-r[7], r[0]))[:3]
    negative = sorted((r for r in rows if r[0] != FAILURE and r[7] < 0),
                      key=lambda r: (r[7], r[0]))[:3]
    failed = next(row for row in rows if row[0] == FAILURE)
    unclear = next(row for row in rows if row[0] == "other_unclear")

    def shift(row):
        return (f"{describe(row, 1, 2)} in D1000 and {row[5]:,} ({float(row[6]):.2f}%) "
                f"overall ({float(row[7]):+.2f} pp)")

    table = ["| " + " | ".join(HEADERS) + " |",
             "| --- |" + " ---: |" * (len(HEADERS) - 1)]
    table += ["| " + " | ".join(format_row(row, markdown=True)) + " |" for row in rows]
    decoding = receipt["decoding"]
    sections = [
        "# D1000–D2000 question-topic distribution",
        ("These are **LLM-assigned topic estimates** for D1000 source v1 and D2000 source v4. "
         "The private run verified 1,000 unchanged D1000 records and 988 Hastings Direct additions. "
         "It classified each of the 1,988 source records once, with one retry for an invalid output, "
         "and reused each shared judgment in both summaries. Counts reconcile for every category."),
        (f"**Label coverage:** {1988 - failed[5]:,}/1,988 records produced valid labels "
         f"({(1988 - failed[5]) / 1988:.2%}). The remaining {failed[5]:,} "
         f"({float(failed[6]):.2f}%) produced invalid outputs after the retry. With this coverage, "
         "the named-topic counts and changes describe the labels returned by this run. They provide "
         "insufficient evidence for a reliable comparison of the underlying topic mix."),
        "\n".join(table),
        "## Main findings",
        "- The most common named topics overall were " + ", ".join(describe(r, 5, 6) for r in named_overall) + "."
        if named_overall else "- No records received a named topic.",
        "- The largest topic-share increases were " + ", ".join(shift(r) for r in positive) + "."
        if positive else "- No topic category increased its share.",
        "- The largest topic-share decreases were " + ", ".join(shift(r) for r in negative) + "."
        if negative else "- No topic category decreased its share.",
        "- The Hastings Direct additions contributed most heavily to " +
        ", ".join(describe(r, 3, 4) for r in named_additions) + "."
        if named_additions else "- No additions received a named topic.",
        "## Model and validation",
        (f"Model `{receipt['model']}` used [`{receipt['prompt_version']}`](TOPIC_PROMPT.md). "
         f"Decoding used {decoding['dtype']}, deterministic greedy generation, batches of up to "
         f"{decoding['batch_size']}, and caps of {decoding['initial_max_new_tokens']} tokens initially "
         f"and {decoding['retry_max_new_tokens']} on retry. It stopped on an exact label, invalid "
         "label prefix, end token or token cap. The judge received only the codebook prompt and question text."),
        (f"The run retried {retried['D1000']:,} D1000 and {retried['D2000_only']:,} D2000-only outputs. "
         f"The overall totals include {describe(failed, 5, 6)} and {describe(unclear, 5, 6)}. "
         "The percentages include these records in their original denominators. An earlier smoke test with "
         "the same model and a different prompt assigned a courtesy-car question to theft. That observed "
         "error is a limitation of interpreting the estimates. [Earlier smoke receipt](offline_classifier_smoke_receipt.json)"),
        "[Private Kaggle job](https://www.kaggle.com/code/scarletthe0116/motor-d1000-d2000-source-mix-audit) · "
        "[Aggregate CSV](topic_distribution.csv) · [Grouped chart](topic_distribution.png)",
    ]
    (output / "TOPIC_DISTRIBUTION_REPORT.md").write_text("\n\n".join(sections) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    labels = (*topics((HERE / "TOPIC_PROMPT.md").read_text()), FAILURE)
    rows, retried = summarize(receipt, labels)
    with (args.output / "topic_distribution.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADERS)
        writer.writerows(format_row(row) for row in rows)
    draw_chart(rows, args.output / "topic_distribution.png")
    write_report(rows, retried, receipt, args.output)


if __name__ == "__main__":
    main()
