"""Stage one aggregate-scoring version in the existing secret-enabled notebook."""
import json
from pathlib import Path
import sys

from cloud.d2000_evaluation.stage import OWNER, SLUG
from cloud.d2000_evaluation.stage_score import FILES

SCORER = "uk-motor-d1000-train-eval"


def stage(destination, native_gemini=False):
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    files = {name: Path(name).read_text() for name in FILES + (
        "cloud/d2000_evaluation/judge.py", "cloud/d2000_evaluation/gemini_native.py", "cloud/d1000/judge_recovery.py", "cloud/single_judge_fast/quotas.py")}
    source = f"""import json
import os
from pathlib import Path
import subprocess
import sys

files = {files!r}
code = Path('/tmp/d2000_evaluation_scoring')
for name, source in files.items():
    path = code / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
sys.path.insert(0, str(code))
with Path('/kaggle/working/dependency_install.log').open('w') as log:
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'groq==1.7.0', 'tiktoken==0.14.0', 'jsonschema'],
                   stdout=log, stderr=subprocess.STDOUT, check=True)
env = dict(os.environ, PYTHONPATH=str(code), PYTHONUNBUFFERED='1')
subprocess.run([sys.executable, '-m', 'cloud.d2000_evaluation.judge'] + {(['--native-gemini'] if native_gemini else [])!r},
               cwd=code, env=env, check=True)
"""
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
                "cells": [{"id": "matched-evaluation", "cell_type": "code", "metadata": {},
                           "execution_count": None, "outputs": [], "source": source.splitlines(True)}]}
    meta = {"id": f"{OWNER}/{SCORER}", "title": SCORER, "code_file": "judge.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_internet": True,
            "enable_tpu": False, "enable_gpu": False,
            "dataset_sources": [f"{OWNER}/uk-motor-qa-production-v1/319"], "competition_sources": [],
            "kernel_sources": [f"{OWNER}/{SLUG}"], "docker_image_pinning_type": "original"}
    (out / "judge.ipynb").write_text(json.dumps(notebook, indent=2) + "\n")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    stage(sys.argv[1], native_gemini="--native-gemini" in sys.argv[2:])
