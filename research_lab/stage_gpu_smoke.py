"""Reproducible code-only ZIP and private Kaggle notebook; does not launch a job."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
from experiments import core

FILES=('experiments/__init__.py','experiments/core.py','experiments/train.py',
    'experiments/prepare_sft.py','experiments/reload_check.py','src/common.py','src/rag.py',
    'research_lab/__init__.py','research_lab/backend.py','research_lab/gpu_smoke.py',
    'configs/insurance_3b.json','requirements-experiment.txt')


def stage(output):
    out=Path(output)
    if out.exists():raise FileExistsError('Use a new code-only staging directory')
    out.mkdir(parents=True)
    bundle=out/'november_gpu_smoke_source.zip'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            meta=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0));meta.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(meta,(core.ROOT/name).read_bytes())
    sha=core.sha(bundle)
    code=f'''from pathlib import Path
import hashlib, json, subprocess, sys, zipfile
# First verify your remaining FREE GPU allowance and private notebook settings.
FREE_GPU_CONFIRMED = False
assert FREE_GPU_CONFIRMED, "Confirm free GPU allowance in Kaggle Settings first"
bundles = list(Path('/kaggle/input').rglob('november_gpu_smoke_source.zip'))
assert len(bundles) == 1, "Attach exactly one private code-only smoke bundle"
bundle = bundles[0]
assert hashlib.sha256(bundle.read_bytes()).hexdigest() == {sha!r}
root = Path('/kaggle/working/november-gpu-code')
assert not root.exists(), "Use a fresh session; never overwrite staged code"
with zipfile.ZipFile(bundle) as archive:
    assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in archive.namelist())
    archive.extractall(root)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(root/'requirements-experiment.txt')], check=True)
'''
    run='''import os
# Adjust only the mount path if Kaggle uses its owner/dataset nested layout.
results_mount = '/kaggle/input/uk-motor-d1000-models-results'
env = dict(os.environ, CUDA_VISIBLE_DEVICES='0')
subprocess.run([sys.executable, '-m', 'research_lab.gpu_smoke',
    '--mount', results_mount, '--output', '/kaggle/working/november-gpu-smoke-v1',
    '--execute'], cwd=root, env=env, check=True)
'''
    notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3'}},
        'cells':[{'cell_type':'markdown','metadata':{},'source':['# Private GPU capability smoke\n',
            'Fictional fixture only. No policy input, judge calls, dataset writes or scaling training.\n',
            'Keep notebook/output private. Attach the code-only ZIP and original private results input.\n']},
            *[{'cell_type':'code','metadata':{},'source':s.splitlines(keepends=True),'execution_count':None,'outputs':[]} for s in (code,run)]]}
    core.write_json(out/'private_kaggle_gpu_smoke.ipynb',notebook)
    receipt={'schema':'november-gpu-smoke-stage-v1','zip_sha256':sha,
        'source_files':{name:core.sha(core.ROOT/name) for name in FILES},
        'launched':False,'contains_private_data':False,'research_training_rows':0}
    core.write_json(out/'manifest.json',receipt)
    return receipt


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args()
    print(json.dumps(stage(args.output),indent=2))
