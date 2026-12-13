"""Small private judging deltas anchored to immutable final training version26."""
import json
from decimal import Decimal
from collections import Counter
from pathlib import Path
import tarfile
import tempfile
import time

from cloud.d1500_reproduction.judge_audit import RUN_ID, sha, read
STORE = 'scarletthe0116/uk-motor-d1500-reproduction-20261110-r1'

ANCHOR = {'dataset': STORE, 'version': 26,
          'archive_sha256': '3366ab8dd6a4c09abe6e729926d4a79e79a3a62bb55978b29faf993037a38dde'}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.chmod(0o600)
    temp.replace(path)


class Publisher:
    """Single caller under runtime lock; failed/uncertain publish never retried."""
    def __init__(self, folder, expected_version):
        self.folder = Path(folder).resolve()
        if not self.folder.is_relative_to(Path('/kaggle/working')) or RUN_ID not in str(self.folder):
            raise RuntimeError('Private hosted D1500 judging only')
        self.version = expected_version
        self.blocked = False
        self.first_error_recorded = False

    def __call__(self, label):
        try:
            return self._publish(label)
        except Exception as error:
            # A secondary latch exception must not overwrite the initiating cause.
            if not getattr(self, 'first_error_recorded', False):
                import traceback, hashlib
                message = str(error)
                response = getattr(error, 'response', None)
                allowed = ('Concurrent/stale D1500 checkpoint writer',
                           'Private judging readback mismatch',
                           'Foreign or differing intervening publication',
                           'Private delta readback timed out; no replay')
                diagnostic = {
                    'error_type': type(error).__name__,
                    'frames': [{'file': Path(f.filename).name, 'function': f.name, 'line': f.lineno}
                               for f in traceback.extract_tb(error.__traceback__)],
                    'automatic_mutation_retry': False,
                    'http_status': getattr(response, 'status_code', None),
                    'error_message_sha256': hashlib.sha256(message.encode()).hexdigest(),
                    'safe_reason': message if message in allowed else 'UNCLASSIFIED'}
                write(self.folder / 'publication_diagnostic.json', diagnostic)
                self.first_error_recorded = True
            self.blocked = True
            raise

    def _publish(self, label):
        from kaggle import api
        from cloud.d1000.storage import info
        if self.blocked:
            raise RuntimeError('Unresolved cloud publication; inspect head before continuation')
        self.blocked = True
        head = info(api, STORE)
        if not head.is_private or head.current_version_number != self.version:
            raise RuntimeError('Concurrent/stale D1500 checkpoint writer')
        with tempfile.TemporaryDirectory(prefix='d1500-judge-delta-') as tmp:
            stage = Path(tmp)
            inventory = {}
            with tarfile.open(stage / 'artifacts.bin', 'w:gz') as archive:
                for path in sorted(self.folder.rglob('*')):
                    if path.is_symlink():
                        raise RuntimeError('Symlink in judging checkpoint')
                    if not path.is_file() or path.name.endswith('.tmp'):
                        continue
                    name = str(path.relative_to(self.folder))
                    inventory[name] = sha(path)
                    archive.add(path, arcname=name, recursive=False)
            progress = {'format': 'd1500-judging-delta/1', 'run_id': RUN_ID,
                        'stage': label, 'base_anchor': ANCHOR, 'files': inventory,
                        'previous_version': self.version,
                        'artifacts_sha256': sha(stage / 'artifacts.bin')}
            journal = self.folder / 'requests.jsonl'
            events = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
            latest = {event['request_id']: event for event in events}
            assignment_path = self.folder / 'assignment.json'
            assigned = read(assignment_path)['assignment'] if assignment_path.exists() else {}
            accepted = [e for e in latest.values() if e['status'] == 'success']
            progress['safe_judging_aggregate'] = {
                'request_attempts': len(latest),
                'validated_research_responses': len({e['evaluation_id'] for e in accepted if e['evaluation_id'] in assigned}),
                'validated_research_by_provider': dict(Counter(e['provider'] for e in accepted if e['evaluation_id'] in assigned)),
                'validated_auxiliary_comparison_by_provider': dict(Counter(e['provider'] for e in accepted if e['evaluation_id'] not in assigned and not e['evaluation_id'].startswith('fictional-'))),
                'validated_fictional_anchors_by_provider': dict(Counter(e['provider'] for e in accepted if e['evaluation_id'].startswith('fictional-'))),
                'request_status_counts': dict(Counter(e['status'] for e in latest.values())),
                'cost_or_reservations_usd_conservative': str(sum((Decimal(e.get('cost_usd', e['reservation_usd'])) for e in latest.values()), Decimal(0))),
                'exact_Kelly_invoice_cost_verified': False}
            write(stage / 'progress.json', progress)
            write(stage / 'dataset-metadata.json', {
                'id': STORE, 'title': 'D1500 exact D1000 reproduction 20261110 r1',
                'licenses': [{'name': 'other'}]})
            publication_error = None
            try:
                result = api.dataset_create_version(str(stage), version_notes='Private Kelly judging: ' + label,
                    quiet=True, convert_to_csv=False, delete_old_versions=False, dir_mode='tar')
                if getattr(result, 'error', None):
                    raise RuntimeError('Private judging delta rejected')
            except Exception as error:
                # A server write may precede an SDK response/parsing failure.
                # Never repeat the mutation. Reconcile only exact bytes below.
                import traceback
                publication_error = type(error).__name__
                write(self.folder / 'publication_diagnostic.json', {
                    'error_type': publication_error,
                    'frames': [{'file': Path(f.filename).name, 'function': f.name, 'line': f.lineno}
                               for f in traceback.extract_tb(error.__traceback__)],
                    'automatic_mutation_retry': False})
            for _ in range(60):
                current = info(api, STORE)
                if not current.is_private:
                    raise RuntimeError('Checkpoint privacy changed')
                if current.current_version_number > self.version and api.dataset_status(STORE) == 'ready':
                    # SDK/server retries can create byte-identical duplicate
                    # versions. Each intervening version must independently
                    # match this exact owned snapshot; a foreign write stops us.
                    version_metadata = getattr(current, 'versions', None)
                    intervening = list(range(self.version + 1, current.current_version_number))
                    absent_numbers = []
                    if version_metadata:
                        visible = {v.version_number for v in version_metadata}
                        # The official metadata lists recent published versions.
                        # A reserved but unpublished sequence number can be absent.
                        # Only use this evidence if the whole owned boundary is visible.
                        if self.version in visible and current.current_version_number in visible:
                            absent_numbers = [v for v in intervening if v not in visible]
                            intervening = [v for v in intervening if v in visible]
                    for duplicate in intervening:
                        with tempfile.TemporaryDirectory(prefix='d1500-duplicate-readback-') as check:
                            for name in ('progress.json', 'artifacts.bin'):
                                api.dataset_download_file(STORE + '/' + str(duplicate), name,
                                    path=check, quiet=True, force=True, unzip=True)
                                if sha(Path(check) / name) != sha(stage / name):
                                    raise RuntimeError('Foreign or differing intervening publication')
                    with tempfile.TemporaryDirectory(prefix='d1500-judge-readback-') as dest:
                        for name in ('progress.json', 'artifacts.bin'):
                            api.dataset_download_file(STORE + '/' + str(current.current_version_number), name,
                                path=dest, quiet=True, force=True, unzip=True)
                            if sha(Path(dest) / name) != sha(stage / name):
                                raise RuntimeError('Private judging readback mismatch')
                    duplicates_verified = current.current_version_number-self.version-1
                    self.version = current.current_version_number
                    receipt = {'dataset': STORE, 'version': self.version, 'private': True,
                               'readback_verified': True, 'base_anchor': ANCHOR,
                               'artifacts_sha256': progress['artifacts_sha256'], 'stage': label,
                               'reconciled_publication_error_type': publication_error,
                               'duplicate_versions_verified': len(intervening),
                               'absent_unpublished_version_numbers': absent_numbers}
                    write(self.folder / 'private_persistence_receipt.json', receipt)
                    self.blocked = False
                    return receipt
                time.sleep(5)
        raise RuntimeError('Private delta readback timed out; no replay')
