"""Cloud readback barriers around the unchanged original judge transport.

The caller holds one shared lock for the entire jr.complete invocation and final
checkpoint. A committed intent is never erased when transport or publishing fails.
No provider request is made until quota and in-flight history are readback saved.
"""
import json
from pathlib import Path
import threading

from cloud.d1000 import judge_recovery as jr
from cloud.d1500_reproduction.judge_audit import digest
from cloud.single_judge_fast.protocol import MODELS


class DurableCalls:
    def __init__(self, runtime, providers, checkpoint):
        self.runtime = Path(runtime)
        self.providers = providers
        self.checkpoint = checkpoint
        self.lock = threading.RLock()
        self.blocked = False

    def commit(self, label):
        receipt = self.checkpoint(label)
        if not isinstance(receipt, dict) or receipt.get('private') is not True or receipt.get('readback_verified') is not True:
            raise RuntimeError('Judge checkpoint did not prove private readback')
        return receipt

    def complete(self, values, provider, task):
        if provider not in MODELS:
            raise RuntimeError('Unapproved judge provider')
        # Serialize barriers and calls so snapshots cannot mix concurrent mutable
        # ledgers/history. This is at most one call for each provider.
        with self.lock:
            if self.blocked:
                raise RuntimeError('Prior call/checkpoint requires durable-state inspection')
            self.blocked = True
            model = MODELS[provider]
            key = digest({'task': task, 'provider': provider, 'model': model, 'protocol': jr.PROTOCOL})
            folder = self.runtime / 'evaluation_cache_v2' / provider
            history_path = folder / (key + '.attempts.json')

            def transport(keys, selected, actual):
                if selected != provider or actual['model'] != model:
                    raise RuntimeError('Transport identity changed')
                history = json.loads(history_path.read_text())
                entry = history[-1]
                generation = {k: v for k, v in actual.items() if k != 'messages'}
                if (entry['status'] != 'in_flight' or entry['task_sha256'] != digest(task)
                        or entry['generation_config'] != generation):
                    raise RuntimeError('Transport intent differs from durable journal')
                # jr.complete already reserved the quota and recorded in_flight.
                # A failed checkpoint raises before this HTTP request is sent.
                self.commit('judge_intent_reserved')
                result, headers = jr.observed_transport(keys, provider, actual, self.runtime, self.providers)
                # Save the same raw path jr.complete uses, then commit it before
                # returning. On runtime loss this exact reply can be validated
                # without another provider call.
                raw = folder / (entry['request_sha256'] + '.raw.json')
                self.providers.atomic_private(raw, result)
                self.commit('judge_raw_response_saved')
                return result, headers

            try:
                record = jr.complete(values, provider, model, task, self.runtime, self.providers, transport=transport)
                self.commit('judge_validated_cache_saved')
            except Exception:
                # Keep this latch closed even for quota/schema/publish failures.
                # The coordinator may inspect and persist state, then end safely;
                # a new call is not allowed to hide an unresolved barrier.
                raise
            self.blocked = False
            return record
