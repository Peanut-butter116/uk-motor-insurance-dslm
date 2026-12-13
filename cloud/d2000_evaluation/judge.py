"""Use the original D1000 semantic transport for one validated vote per response."""
import collections
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import time

from cloud.d1000 import judge_recovery as jr, judging
from cloud.d2000_evaluation import score
from cloud.single_judge_fast import quotas
from cloud.single_judge_fast.protocol import MODELS, PROTOCOL
from eval.semantic_fixtures import fixtures
from experiments import core

DEADLINE_SECONDS = 9 * 3600
MAX_QUOTA_WAIT = 6 * 3600
OWNER_FREE_CONFIRMED = ("gemini", "groq")


def reserve_tokens(provider, task, providers):
    body = jr.body(provider, MODELS[provider], task)
    counted = body["messages"] + [{"role": "user", "content": json.dumps(body["response_format"])}]
    return providers.token_reservation(provider, MODELS[provider], counted, 2048)


def run(native_gemini=False):
    from kaggle_secrets import UserSecretsClient

    receipt, inputs, gold, contexts, response = score.inputs()
    tasks = score.task_index(inputs, response)
    root = score.WORK / "private_semantic"
    root.mkdir(exist_ok=True)
    providers, runtime = judging.provider_runtime(root)
    quotas.install(providers)
    receipt_path = runtime / "provider_verification.json"
    verification = score.read(receipt_path)
    now = time.time()
    selected = ("gemini",) if native_gemini else OWNER_FREE_CONFIRMED
    for provider in selected:
        entry = verification[provider]
        score.require(entry["model"] == MODELS[provider] and entry["free_plan_confirmed"] is True
                      and entry["paid_usage_authorised"] is False and entry["data_use_terms_compatible"] is True
                      and entry["policy_transfer_authorised"] is True, "historical limits and terms")
        entry.update(verified_at_epoch=now, free_plan_authority="Owner confirmed existing free-only key 2026-11-25")
    providers.atomic_private(receipt_path, verification)
    if native_gemini:
        from cloud.d2000_evaluation import gemini_native
        # Carry a conservative allowance for the preceding fictional-only
        # attempt. There were at most 27 completion requests and no real rows.
        ledger_path = runtime / "provider_usage/gemini.json"
        ledger = score.read(ledger_path)
        ledger["entries"].extend({"time": now, "quota_tokens": 32000, "status": "reserved",
                                  "request_sha256": f"preceding-fictional-allowance-{index}"} for index in range(27))
        providers.atomic_private(ledger_path, ledger)
        jr.PROTOCOL = "d1000-evaluation-only-schema-v2-gemini-native"
    values = {}
    status = {}
    deadline = time.monotonic() + DEADLINE_SECONDS
    for provider in selected:
        try:
            key = provider.upper() + "_API_KEY"
            values[key] = UserSecretsClient().get_secret(key)
        except Exception:
            status[provider] = {"status": "credential_unavailable"}

    def call(provider, task):
        while True:
            try:
                send = gemini_native.transport if native_gemini else (
                    lambda v, p, a, _providers: jr.observed_transport(v, p, a, runtime, _providers))
                return jr.complete(values, provider, MODELS[provider], task, runtime, providers,
                                   transport=lambda v, p, a: send(v, p, a, providers))
            except providers.QuotaPause as error:
                delay = max(1, error.until - time.time() + 1)
                if delay > MAX_QUOTA_WAIT or time.monotonic() + delay > deadline:
                    raise RuntimeError("verified_quota_wait_exceeds_session") from None
                time.sleep(delay)

    def calibrate(provider):
        try:
            limits = providers.verify_receipt(runtime, provider, MODELS[provider])
            catalogue, _ = providers.transport(values, provider)
            score.require(providers.catalogue_contains(provider, MODELS[provider], catalogue), "exact model catalogue")
            results = []
            for task, expected in fixtures():
                result = call(provider, dict(task, citations=[], student_evidence_available=False))
                vote = result["answer"]
                passed = vote["correctness"] == expected
                if task["deterministic_abstention"]:
                    label = "incorrect_abstention" if task["gold_answerable"] else "correct_abstention"
                    passed = passed and vote["evidence_support"] is None and vote["abstention_category"] == label
                else:
                    passed = passed and vote["abstention_category"] not in ("incorrect_abstention", "correct_abstention")
                results.append({"id": task["evaluation_id"], "passed": passed, "correctness": vote["correctness"],
                                "expected": expected, "evidence_support": vote["evidence_support"],
                                "abstention_category": vote["abstention_category"],
                                "request_sha256": result["request_sha256"]})
            calibration = {"protocol": jr.PROTOCOL, "fixtures_sha256": core.digest(fixtures()),
                           "passed": len(results) == 9 and all(r["passed"] for r in results), "results": results}
            core.write_json(root / f"{provider}_calibration.json", calibration)
            jr.verify_calibration(calibration)
            return {"status": "calibrated", "passed": 9, "limits": {k: limits[k] for k in ("tpm", "tpd", "rpd", "rpm")}}
        except Exception as error:
            return {"status": "calibration_blocked", "category": error_category(error)}

    eligible = [p for p in selected if p not in status]
    with ThreadPoolExecutor(max_workers=2) as pool:
        status.update(zip(eligible, pool.map(calibrate, eligible)))
    core.write_json(root / "calibration_status.json", status)
    print(json.dumps({"event": "historical_calibration", "providers": status}), flush=True)

    # Keep all responses for a given question and evidence mode with one judge.
    # Only delegate to Groq when the whole matched block fits its free limits.
    blocks = {}
    for (_, condition, qid), task in tasks.items():
        block = (condition.endswith("-rag"), qid)
        blocks.setdefault(block, []).append(task)
    assigned = {p: [] for p in selected}
    usable = {p for p, r in status.items() if r["status"] == "calibrated"}
    groq_budget = 0
    if "groq" in usable:
        limits = status["groq"]["limits"]
        ledger = score.read(runtime / "provider_usage/groq.json")
        reserved = sum(providers.daily_tokens(r) for r in ledger["entries"] if r["time"] >= time.time() - 86400)
        groq_budget = max(0, limits["tpd"] - reserved)
    for block in sorted(blocks):
        group = blocks[block]
        if "groq" in usable:
            costs = [reserve_tokens("groq", task, providers) for task in group]
            if max(costs) <= status["groq"]["limits"]["tpm"] and sum(costs) <= groq_budget:
                assigned["groq"].extend(group)
                groq_budget -= sum(costs)
                continue
        if "gemini" in usable:
            assigned["gemini"].extend(group)
    score.require(sum(len(batch) for batch in assigned.values()) <= len(tasks), "disjoint judge dispatch")

    def worker(provider):
        votes = {}
        failures = collections.Counter()
        batch = assigned[provider]
        with (root / f"{provider}_validated_votes.jsonl").open("w") as journal:
            for task in batch:
                if time.monotonic() >= deadline:
                    failures["session_deadline"] += 1
                    break
                try:
                    record = call(provider, task)
                except Exception as error:
                    category = error_category(error)
                    failures[category] += 1
                    if category not in ("bounded_invalid", "over_free_token_limit"):
                        break
                    continue
                ident = task["evaluation_id"]
                score.require(ident not in votes and record["input_sha256"] == core.digest(task), "valid vote binding")
                votes[ident] = record["answer"]
                journal.write(json.dumps({"evaluation_id": ident, "input_sha256": record["input_sha256"],
                                          "request_sha256": record["request_sha256"], "answer": record["answer"]}) + "\n")
                journal.flush()
                if len(votes) % 25 == 0:
                    print(json.dumps({"event": "judging_progress", "provider": provider, "valid_votes": len(votes)}), flush=True)
        return votes, dict(failures)

    combined = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for provider, (votes, failures) in zip(assigned, pool.map(worker, assigned)):
            score.require(not combined.keys() & votes.keys(), "duplicate vote")
            combined.update(votes)
            status[provider].update(assigned=len(assigned[provider]), valid_votes=len(votes), failures=failures)

    final = score.summarise(receipt, gold, contexts, response, tasks, combined)
    final["semantic_scoring"].update(protocol=PROTOCOL, models=MODELS, providers=status,
                                     free_only_confirmed="2026-11-25",
                                     transport="gemini_native_generate_content" if native_gemini else "historical_openai_compatible",
                                     provider_assignment="same judge per question and evidence mode in all conditions",
                                     no_paid_fallback=True, published_original_archive_edited=False)
    final["scored_at_utc"] = datetime.now(timezone.utc).isoformat()
    core.write_json(score.RECEIPT, final)


def error_category(error):
    message = str(error)
    if "Known-invalid judgement exhausted" in message:
        return "bounded_invalid"
    if "exceeds verified free token capacity" in message:
        return "over_free_token_limit"
    if message == "verified_quota_wait_exceeds_session":
        return "free_quota_wait_exceeds_session"
    for code in ("400", "401", "403", "404", "422", "429", "500", "503"):
        if " HTTP " + code in message:
            return "http_" + code
    return type(error).__name__


if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument("--native-gemini", action="store_true")
        run(**vars(parser.parse_args()))
    except Exception as error:
        import traceback
        score.RECEIPT.write_text(json.dumps(dict(status="failed", error=error_category(error),
                                                trace=[f"{Path(f.filename).name}:{f.lineno}"
                                                       for f in traceback.extract_tb(error.__traceback__)])))
        raise SystemExit(1) from None
