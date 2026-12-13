"""Private audit of actual Ministral supervised assistant spans. Aggregates only."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tarfile
from time import monotonic
from traceback import extract_tb

from audit import SOURCE_PINS, digest, is_fixed_refusal, load_source, read_rows, sha, write_json
from offline_classifier_smoke import MODEL_INPUT, compatible_host, inspect_packages
from topic_closed_choice import ClosedJudge

HERE = Path(__file__).resolve().parent
MOUNT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working/target_behaviour_receipt.json")
MODEL_PROMPT = HERE / "TARGET_BEHAVIOUR_PROMPT.md"
PROMPT_VERSION = "assistant-target-behaviour-v2"
LABELS = dict(zip("ABCD", ("answer", "refusal", "partial_answer_and_decline", "unclear")))
ANSWERABILITY = ("answerable", "unanswerable", "missing", "other")
RUNS = ("D1000", "D1500")
PINS = {
    "D1000": (445, 751, "976b98ac2b1ccc0d1bae15d570d30ca733e831b8e1cf447043cbe80a98149a12",
              "d412f592d023c5be246c741cf0d04361eb8096f2ec5d8f0ce265603eb72acb32",
              "7347f3709600d50dc94efd543fa73710a0d901397da2e283c037667df09453cb"),
    "D1500": (26, 1221, "3366ab8dd6a4c09abe6e729926d4a79e79a3a62bb55978b29faf993037a38dde",
              "8dec2a5aae862950306c331a41c98b900c20cb4413517d701be0a081827ec7b1",
              "c7a2b410ce8d0d7e8d8e8916bee1a1991f9a26a31329de285c30c79e65cee95e"),
}
D1500_SOURCE_MANIFEST = "fda6271d3463205713169c7677ae65bf2e334f77e315b5b06a37cabd9aac6ba4"
D1500_SOURCE_SHA = "15bf087fe912519e36228da0d946881302eefc64a55fb6a6781f6eb63350abf2"
BATCH = 24
CHUNK = 120
TRAIN = "ministral3b-train.jsonl"
VALID = "ministral3b-validation.jsonl"
ROOT = "runs/ministral3b/full/"
CONTROLS = (
    ("No, aftermarket modifications are expressly excluded under this wording.", "answer"),
    ("Nothing in the supplied wording lets me establish whether you qualify for a hire car.", "refusal"),
    ("The insurer pays for a new windscreen. The excerpt is too limited to determine whether it pays for recalibration.", "partial_answer_and_decline"),
    ("Thank you for getting in touch. I hope the weather improves.", "unclear"),
    ("The cover applies to a named driver as long as they hold a valid licence. Contact the insurer if you need to update the driver list.", "answer"),
    ("The documents available here do not say what the fee is, so I cannot give the amount.", "refusal"),
)


@dataclass(frozen=True)
class Row:
    source_id: str
    tokens_hash: str
    prompt_hash: str
    target: str
    decoded_prompt: str | None = None


def load_bundle(run, *, include_prompt=False):
    from tokenizers import Tokenizer

    version, size, archive_pin, manifest_pin, adapter_pin = PINS[run]
    [progress] = [p for p in MOUNT.rglob("progress.json")
                  if json.loads(p.read_text()).get("artifacts_sha256") == archive_pin]
    archive = progress.with_name("artifacts.bin")
    assert sha(archive) == archive_pin
    names = {f"bundle/{name}" for name in ("manifest.json", "bundle_hashes.json", TRAIN, VALID)}
    names.update({ROOT+"receipt.json", ROOT+"adapter/tokenizer.json"})
    found = {}
    with tarfile.open(archive, "r|gz") as stream:
        for item in stream:
            if item.isfile() and item.name in names:
                found[item.name] = stream.extractfile(item).read()
                if set(found) == names:
                    break
    assert set(found) == names
    assert hashlib.sha256(found["bundle/manifest.json"]).hexdigest() == manifest_pin
    manifest = json.loads(found["bundle/manifest.json"])
    completion = json.loads(found[ROOT+"receipt.json"])
    assert completion["passed"] is True
    assert completion["dataset_manifest_sha256"] == manifest_pin and completion["adapter_sha256"] == adapter_pin
    hashes = json.loads(found["bundle/bundle_hashes.json"])
    indexed = {}
    for name, id_field in ((TRAIN, "train_ids"), (VALID, "validation_ids")):
        blob = found["bundle/"+name]
        assert hashlib.sha256(blob).hexdigest() == hashes[name]
        indexed[name] = [json.loads(line) for line in blob.splitlines() if line.strip()]
        assert [row["source_record_id"] for row in indexed[name]] == manifest[id_field]
    assert len(indexed[TRAIN]) == size and len(indexed[VALID]) == 83
    assert not (set(manifest["train_ids"]) & set(manifest["validation_ids"]))
    tokenizer = Tokenizer.from_str(found[ROOT+"adapter/tokenizer.json"].decode())
    rows = []
    for record in indexed[TRAIN]:
        inputs, labels = record["input_ids"], record["labels"]
        start = next(i for i, token in enumerate(labels) if token != -100)
        assert start > 0 and len(inputs) == len(labels) and inputs[start:] == labels[start:]
        assert all(token >= 0 for token in labels[start:])
        target = tokenizer.decode(labels[start:], skip_special_tokens=True).strip()
        decoded_prompt = tokenizer.decode(inputs[:start], skip_special_tokens=False) if include_prompt else None
        rows.append(Row(record["source_record_id"], digest([inputs, labels, record.get("attention_mask")]),
                        digest([inputs[:start], (record.get("attention_mask") or [])[:start]]), target,
                        decoded_prompt))
    info = {"archive_version": version, "bundle_manifest_sha256": manifest_pin,
            "training_jsonl_sha256": hashes[TRAIN], "training_rows": len(rows), "validation_rows": 83,
            "unique_source_ids": len(set(manifest["train_ids"])),
            "unique_encoded_rows": len({r.tokens_hash for r in rows}),
            "fixed_template_refusals": sum(is_fixed_refusal(r.target) for r in rows)}
    return rows, info, manifest["validation_ids"]


def source_lineage():
    [old] = [p for p in MOUNT.rglob("uk_motor_qa_d1000_manifest.json") if sha(p) == SOURCE_PINS["D1000"][0]]
    [new] = [p for p in MOUNT.rglob("uk_motor_qa_d1500_manifest.json") if sha(p) == D1500_SOURCE_MANIFEST]
    left = load_source("D1000", old)
    path = new.with_name("uk_motor_qa_d1500.jsonl")
    assert sha(path) == D1500_SOURCE_SHA
    source = read_rows(path)
    right = {r["example_id"]:r for r in source}
    assert len(source) == len(right) == 1500
    assert [r["example_id"] for r in source] == json.loads(new.read_text())["record_ids"]
    return left, right


def answerability(source, row):
    value = source.get(row.source_id, {}).get("answerability")
    return value if value in ANSWERABILITY[:2] else "other" if value else "missing"


def table(rows, source, outcomes):
    counts = {a:dict.fromkeys(LABELS.values(), 0) for a in ANSWERABILITY}
    for row in rows:
        counts[answerability(source, row)][outcomes[row.target]] += 1
    assert sum(sum(r.values()) for r in counts.values()) == len(rows)
    return counts


def matched_lineage(left, right, sources, outcomes):
    original, expanded = sources
    left_by_id = defaultdict(list)
    for row in left:
        left_by_id[row.source_id].append(row)
    remaining = []
    matched = []
    # Match identical encoded rows first, preserving multiplicities.
    for row in right:
        previous = left_by_id[row.source_id]
        index = next((i for i, old in enumerate(previous) if old.tokens_hash == row.tokens_hash), None)
        if index is None:
            remaining.append(row)
        else:
            matched.append(("shared_unchanged_encoding", previous.pop(index), row))
    exact = len(matched)
    added = defaultdict(list)
    for row in remaining:
        previous = left_by_id[row.source_id]
        if previous:
            old = previous.pop(0)
            kind = "changed_target" if old.target != row.target else "same_target_changed_encoding"
            matched.append((kind, old, row))
        else:
            kind = "new_source_example" if row.source_id in expanded and row.source_id not in original else (
                "unmatched_original_source_id" if row.source_id in original else "unlinked")
            added[kind].append(row)
    removed = [row for rows in left_by_id.values() for row in rows]
    matched_results = {}
    for kind in ("shared_unchanged_encoding", "changed_target", "same_target_changed_encoding"):
        pairs = [(old, new) for tag, old, new in matched if tag == kind]
        matched_results[kind] = {run: table([pair[i] for pair in pairs], sources[i], outcomes)
                                 for i, run in enumerate(RUNS)}
    assert len(matched) + len(removed) == len(left)
    assert len(matched) + sum(map(len, added.values())) == len(right)
    return {"shared_exact_encoded_rows": exact, "matched": matched_results,
            "unmatched_D1000": table(removed, original, outcomes),
            "unmatched_D1500": {kind: table(added[kind], expanded, outcomes) for kind in
                               ("new_source_example", "unmatched_original_source_id", "unlinked")},
            "exact_repeat_rows": {run: len(rows)-len({row.tokens_hash for row in rows})
                                  for run, rows in zip(RUNS, (left, right))}}


def main(*, review_hook=None, review_preflight=None):
    start = monotonic()
    receipt = {"status":"starting", "scope":"assistant_target_behaviour", "model":MODEL_INPUT,
               "prompt_version":PROMPT_VERSION, "prompt_sha256":sha(MODEL_PROMPT),
               "scoring":{"method":"argmax over four single-token choices", "batch_size":BATCH, "threads":4},
               "exports":{}}
    write_json(OUTPUT, receipt)
    try:
        inventory = inspect_packages()
        assert compatible_host(inventory) and inventory["versions_match"]
        runs = {}
        validation = {}
        for run in RUNS:
            runs[run], receipt["exports"][run], validation[run] = load_bundle(
                run, include_prompt=review_hook is not None
            )
            write_json(OUTPUT, receipt)
        assert validation["D1000"] == validation["D1500"]
        assert receipt["exports"]["D1000"]["fixed_template_refusals"] == 28
        sources = source_lineage()
        if review_preflight is not None:
            review_preflight(runs, sources)
        receipt["source_link_counts"] = {
            run: sum(row.source_id in source for row in runs[run])
            for run, source in zip(RUNS, sources)
        }
        all_rows = [r for run in RUNS for r in runs[run]]
        targets = {r.target for r in all_rows}
        outcomes = {target: "refusal" if is_fixed_refusal(target) else "unclear"
                    for target in targets if is_fixed_refusal(target) or not target}
        to_score = sorted(targets - outcomes.keys(), key=digest)
        # Only the target string is passed to the model. The first tuple item is inert.
        inputs = [("", target) for target in to_score] + [("", text) for text, _ in CONTROLS]
        receipt["classifier_inputs"] = {"unique_target_texts": len(targets), "model_targets":len(to_score),
                                        "fixed_rule_or_empty_targets":len(outcomes)}
        receipt["status"] = "scoring"
        judge = ClosedJudge(MODEL_PROMPT.read_text(), inputs, LABELS, receipt,
                            receipt_path=OUTPUT, review_previous=False)
        control_predictions = judge.score(range(len(to_score), len(inputs)))
        receipt["fictional_controls"] = {"matched":sum(p==control[1] for p,control in
                                                   zip(control_predictions, CONTROLS, strict=True)),
                                          "total":len(CONTROLS),
                                          "by_expected": {label:dict(Counter(p for p,control in
                                              zip(control_predictions, CONTROLS, strict=True) if control[1]==label))
                                              for label in LABELS.values()}}
        write_json(OUTPUT, receipt)
        # Group nearby lengths to reduce padding without passing any run metadata.
        order = sorted(range(len(to_score)), key=lambda index: len(judge.tails[index]))
        for offset in range(0, len(order), BATCH):
            indexes = order[offset:offset+BATCH]
            for i,label in zip(indexes, judge.score(indexes), strict=True):
                if label not in LABELS.values():
                    raise ValueError("Non-finite classification scores.")
                outcomes[to_score[i]] = label
            if offset % CHUNK == 0:
                receipt["targets_scored"] = min(offset+BATCH, len(order))
                write_json(OUTPUT, receipt)
                print(f"Scored {receipt['targets_scored']}/{len(order)} distinct target texts", flush=True)
        assert len(outcomes) == len(targets)
        receipt["targets_scored"] = len(order)
        receipt["tables"] = {run:table(runs[run], src, outcomes) for run,src in zip(RUNS,sources)}
        receipt["fixed_template_tables"] = {run:table([r for r in runs[run] if is_fixed_refusal(r.target)],
                                                     src,outcomes) for run,src in zip(RUNS,sources)}
        receipt["lineage"] = matched_lineage(runs["D1000"], runs["D1500"], sources, outcomes)
        if review_hook is not None:
            review_hook(runs, sources, outcomes, receipt)
        receipt["status"] = "complete"
    except Exception as exc:
        receipt.update(status="error", failure_type=type(exc).__name__,
                       failure_location=[f"{Path(f.filename).name}:{f.name}:{f.lineno}"
                                         for f in extract_tb(exc.__traceback__)[-5:]])
    receipt["elapsed_seconds"] = round(monotonic()-start,2)
    write_json(OUTPUT, receipt)


if __name__ == "__main__":
    main()
