"""Read the exact hosted D1000 train bundle for deterministic baseline counts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tarfile

from audit import SOURCE_PINS, digest, dump, is_fixed_refusal, load_source, sha, write_json

ARCHIVE_PIN = "976b98ac2b1ccc0d1bae15d570d30ca733e831b8e1cf447043cbe80a98149a12"
SPLIT_PIN = "d412f592d023c5be246c741cf0d04361eb8096f2ec5d8f0ce265603eb72acb32"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mount", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/training_inventory.json"))
    parser.add_argument("--private-rows", action="store_true", help="Save the private row-level training ledger")
    args = parser.parse_args()
    if args.private_rows and not args.output.resolve().is_relative_to("/kaggle/working"):
        parser.error("The private row ledger requires the approved hosted output directory.")
    [manifest_path] = [p for p in args.mount.rglob("uk_motor_qa_d1000_manifest.json")
                       if sha(p) == SOURCE_PINS["D1000"][0]]
    source = load_source("D1000", manifest_path)
    [archive] = [p for p in args.mount.rglob("artifacts.bin")
                 if (p.parent / "progress.json").exists()
                 and json.loads((p.parent / "progress.json").read_text()).get("artifacts_sha256") == ARCHIVE_PIN]
    assert sha(archive) == ARCHIVE_PIN
    prefix = "runs/ministral3b/full/adapter/"
    names = {"bundle/manifest.json", "bundle/bundle_hashes.json", "bundle/ministral3b-train.jsonl",
             "bundle/ministral3b-validation.jsonl", prefix + "tokenizer.json", "evaluation/gold.jsonl"}
    with tarfile.open(archive, "r|gz") as stream:
        files = {}
        for member in stream:
            if member.isfile() and member.name in names:
                files[member.name] = stream.extractfile(member).read()
                if files.keys() == names:
                    break
    from hashlib import sha256
    assert sha256(files["bundle/manifest.json"]).hexdigest() == SPLIT_PIN
    manifest = json.loads(files["bundle/manifest.json"])
    hashes = json.loads(files["bundle/bundle_hashes.json"])
    train, valid = [], []
    for name, population in (("train", train), ("validation", valid)):
        filename = f"ministral3b-{name}.jsonl"
        file = files["bundle/" + filename]
        assert sha256(file).hexdigest() == hashes[filename]
        population.extend(json.loads(line) for line in file.splitlines() if line.strip())
        assert [r["source_record_id"] for r in population] == manifest[name + "_ids"]
    train_ids = {r["source_record_id"] for r in train}
    valid_ids = {r["source_record_id"] for r in valid}
    assert train_ids.isdisjoint(valid_ids) and len(train) == 751 and len(valid) == 83
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_str(files[prefix + "tokenizer.json"].decode())
    templates = 0
    ledger = []
    for index, row in enumerate(train, 1):
        eid = row["source_record_id"]
        tokens = row["input_ids"]
        labels = row["labels"]
        start = next(i for i, label in enumerate(labels) if label != -100)
        assert tokens[start:] == labels[start:]
        target = tokenizer.decode(labels[start:], skip_special_tokens=True)
        assert target.strip() == source[eid]["answer"].strip()
        fixed_refusal = is_fixed_refusal(target)
        templates += fixed_refusal
        if args.private_rows:
            ledger.append({"run": "D1000", "row": index, "example_id": eid,
                           "lineage": "id_and_target_verified", "record_sha256": digest(source[eid]),
                           "recorded_answerability": source[eid]["answerability"],
                           "scenario_status": "pending_endpoint", "evidence_status": "pending_endpoint",
                           "target_status": "fixed_template" if fixed_refusal else "pending_endpoint",
                           "target_behaviour": "refusal" if fixed_refusal else None})
    def counts(field):
        return dict(Counter(source[r["source_record_id"]].get(field) or "missing" for r in train))
    gold = [json.loads(line) for line in files["evaluation/gold.jsonl"].splitlines() if line.strip()]
    result = {"archive_sha256": ARCHIVE_PIN, "split_manifest_sha256": SPLIT_PIN, "bundle_hashes": hashes,
              "training_rows": len(train), "training_unique_ids": len(train_ids),
              "training_unique_encoded_rows": len({tuple(r["input_ids"]) for r in train}),
              "validation_rows": len(valid), "train_validation_disjoint": True,
              "evaluation_gold_rows": len(gold),
              "evaluation_gold_sha256": sha256(files["evaluation/gold.jsonl"]).hexdigest(),
              "decoded_targets_verified_against_source": len(train),
              "fixed_template_refusals": templates, "unclassified_targets": len(train) - templates,
              "unlinked_training_rows": sum(r["source_record_id"] not in source for r in train),
              "distributions": {field: counts(field) for field in
                                ("answerability", "generation_model", "insurer", "policy_id", "policy_version")},
              "classifier_calls": 0}
    write_json(args.output, result)
    if args.private_rows:
        path = args.output.with_name("d1000_training_rows.jsonl")
        with path.open("x", encoding="utf-8") as stream:
            path.chmod(0o600)
            for row in ledger:
                stream.write(dump(row) + "\n")


if __name__ == "__main__":
    main()
