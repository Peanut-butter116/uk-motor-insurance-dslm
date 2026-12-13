"""Hosted CPU preparation of isolated D1500 judging; never calls a judge."""
import importlib
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
import tempfile

from cloud.d1500_reproduction.judge_audit import (
    ADAPTER, D1000_ARCHIVE, RUN_ID, audit, digest, prepare_tasks, read, sha)
from cloud.d2000.policy import merge_ledgers

HISTORICAL = 'scarletthe0116/uk-motor-d1000-models-results'
GENERATION = 'scarletthe0116/uk-motor-qa-d2000-checkpoints'


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    path.chmod(0o600)


def download(api, store, version, name, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    api.dataset_download_file(f'{store}/{version}', name, path=str(folder),
                              quiet=True, force=True, unzip=True)
    return folder / name


def generation_ledgers(api, temporary):
    """Verify both full and delta source receipts; copy only quota ledgers."""
    from cloud.d1000.storage import info
    head = info(api, GENERATION)
    if not head.is_private or head.current_version_number != 447:
        raise RuntimeError('Generation source changed; reconcile latest ownership and ledgers')
    folder = Path(temporary) / 'generation447'
    manifest = read(download(api, GENERATION, 447, 'migration_manifest.json', folder))
    wanted = {f'uk-insurance-QA-data-local/production-v1/provider_usage/{p}.json'
              for p in ('groq', 'gemini')}
    result = {}

    def recover(store, version, metadata, destination):
        archive = download(api, store, version, 'checkpoint.bin', destination)
        assert sha(archive) == metadata['archive_sha256'], 'Generation archive differs'
        with tarfile.open(archive) as tar:
            for name in wanted.intersection(metadata['files']):
                payload = tar.extractfile(name).read()
                import hashlib
                assert hashlib.sha256(payload).hexdigest() == metadata['files'][name]
                result[name] = json.loads(payload)

    if manifest['format'] == 2:
        anchor = manifest['base']
        assert anchor['dataset'] in (GENERATION, 'scarletthe0116/uk-motor-qa-production-v1')
        base_folder = Path(temporary) / 'generation_base'
        base_path = download(api, anchor['dataset'], anchor['version'],
                             'migration_manifest.json', base_folder)
        assert sha(base_path) == anchor['manifest_sha256']
        base = read(base_path)
        assert base['format'] == 1 and base['archive_sha256'] == anchor['archive_sha256']
        assert base['source_commit'] == manifest['source_commit']
        recover(anchor['dataset'], anchor['version'], base, base_folder)
    else:
        assert manifest['format'] == 1
    recover(GENERATION, 447, manifest, folder)
    assert set(result) == wanted, 'Missing account-wide quota ledger'
    return {p: result[f'uk-insurance-QA-data-local/production-v1/provider_usage/{p}.json']
            for p in ('groq', 'gemini')}, manifest['archive_sha256']


def prepare(root):
    from kaggle import api
    from cloud.d1000.storage import info
    root = Path(root).resolve()
    if not root.is_relative_to(Path('/kaggle/working')) or RUN_ID not in str(root):
        raise RuntimeError('Private hosted D1500 preparation only')
    api.authenticate()
    assert info(api, HISTORICAL).is_private
    assert info(api, HISTORICAL).current_version_number == 445
    report = audit(root)
    destination = root / 'd1500_judging'
    if destination.exists():
        raise RuntimeError('Preparation already attempted; inspect durable state before continuation')
    destination.mkdir(mode=0o700)
    runtime = destination / 'judge_runtime'
    original = destination / 'immutable_account_ledgers'
    code = destination / 'transport' / 'production_transport'
    expected_code = 'production_transport/production_transport/'
    wanted_code = {expected_code + name for name in ('providers.py', 'common.py', 'kelly.py', '__init__.py')}
    candidates = prepare_tasks(root, report)
    write(destination / 'tasks.json', [{'task': t, 'metadata': m} for t, m in candidates])
    with tempfile.TemporaryDirectory(prefix='d1500-judge-prepare-') as temporary:
        archive = download(api, HISTORICAL, 445, 'artifacts.bin', Path(temporary) / 'historical')
        assert sha(archive) == D1000_ARCHIVE
        historic_ledgers = {}
        with tarfile.open(archive) as tar:
            members = {m.name: m for m in tar if m.isfile()}
            for name in wanted_code:
                assert name in members, 'Historical transport code missing'
                code.mkdir(parents=True, exist_ok=True)
                (code / PurePosixPath(name).name).write_bytes(tar.extractfile(members[name]).read())
            verification = 'judge_runtime/provider_verification.json'
            write(runtime / 'provider_verification.json', json.load(tar.extractfile(members[verification])))
            for provider in ('groq', 'gemini'):
                name = f'judge_runtime/provider_usage/{provider}.json'
                historic_ledgers[provider] = json.load(tar.extractfile(members[name]))
        generated, generation_archive = generation_ledgers(api, temporary)
        ledger_hashes = {}
        for provider in ('groq', 'gemini'):
            write(original / (provider + '-historical445.json'), historic_ledgers[provider])
            write(original / (provider + '-generation447.json'), generated[provider])
            # Exact union preserves expired entries and all unresolved reservations.
            # Conflicts stop preparation rather than choosing or resetting a value.
            merged = merge_ledgers(historic_ledgers[provider], generated[provider])
            write(runtime / 'provider_usage' / (provider + '.json'), merged)
            ledger_hashes[provider] = sha(runtime / 'provider_usage' / (provider + '.json'))
    sys.path.insert(0, str(code.parent))
    providers = importlib.import_module('production_transport.providers')
    from cloud.single_judge_fast.quotas import install
    install(providers)
    report.update(status='PREPARED_NO_PROVIDER_CALLS', adapter_sha256=ADAPTER,
                  candidate_judgements=len(candidates),
                  excluded_by_original_blinding_rule=304-len(candidates),
                  task_population_sha256=digest([t for t, _ in candidates]),
                  account_ledger_sha256=ledger_hashes,
                  generation447_archive_sha256=generation_archive,
                  transport_source_sha256={p.name: sha(p) for p in code.glob('*.py')},
                  historical_saved_responses=912, historical_uniquely_judged=833,
                  historical_unresolved=79, historical_votes_adopted=0,
                  fresh_catalogue_quota_calibration_required=True,
                  hosted_judge_weight_revisions_unrecorded=True,
                  source_count_and_generator_composition_confounded=True)
    write(destination / 'preparation_receipt.json', report)
    return report
