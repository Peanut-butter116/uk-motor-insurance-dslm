"""Stage only code and public hash pins; no raw research data or credentials."""
import argparse
import hashlib
import json
from pathlib import Path


def stage(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    names=['cloud/d2000/policy.py','cloud/d2000/inspect_queue.py','cloud/d1000/export.py']
    files={name:Path(name).read_text() for name in names}
    code="from pathlib import Path\nimport sys\np=Path('/kaggle/working/d2000_code');p.mkdir(exist_ok=True)\n"
    code+='files='+repr(files)+'\n'
    code+="for name,text in files.items():\n    dest=p/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(text)\nsys.path.insert(0,str(p))\nfrom cloud.d2000.inspect_queue import main\nimport json,shutil\ntry:\n    main()\nexcept Exception as error:\n    Path('/kaggle/working/audit_failure.json').write_text(json.dumps({'status':'audit_blocked','error_type':type(error).__name__,'generation_requests':0}))\n    raise\nfinally:\n    shutil.rmtree('/kaggle/working/d2000_source',ignore_errors=True)\n"
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','language':'python','display_name':'Python 3'}},
        'cells':[{'cell_type':'markdown','metadata':{},'source':['# D2000 campaign — evaluation priority queue\nPrivate CPU audit; zero completion API requests. Original D1000 and evaluation mounts read-only. Generation remains disabled while D1000 judges need shared capacity.']},
        {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':code.splitlines(True)}]}
    (out/'campaign.ipynb').write_text(json.dumps(nb,indent=2)+'\n')
    meta={'id':'scarletthe0116/uk-motor-qa-d2000','title':'uk-motor-qa-d2000','code_file':'campaign.ipynb',
        'language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':False,
        'enable_internet':True,'dataset_sources':['scarletthe0116/uk-motor-qa-production-v1/319',
          'scarletthe0116/uk-motor-d1000-models-results/146'],
        'competition_sources':[],'kernel_sources':[],'model_sources':[]}
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    return {'notebook':meta['id'],'code_sha256':hashlib.sha256(code.encode()).hexdigest()}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    print(json.dumps(stage(**vars(parser.parse_args()))))
