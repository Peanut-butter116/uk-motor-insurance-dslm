"""Retrieve exact aggregate D2000 receipts only, never raw data or logs."""
import argparse
import json
from pathlib import Path


def fetch(output, execution_version=None):
    from kaggle import api
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    from cloud.d1000.fetch_progress import receipt_entries
    import requests
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    kernel='scarletthe0116/uk-motor-qa-d2000'
    if execution_version is not None:kernel+='/'+str(execution_version)
    status=api.kernels_status(kernel).status.name
    result={'notebook':kernel,'status':status}
    if status in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'):
        request=ApiListKernelSessionOutputRequest()
        request.user_name='scarletthe0116';request.kernel_slug='uk-motor-qa-d2000'
        if execution_version is not None:request.version_label='v'+str(execution_version)
        allowed={'d2000_queue/audit_receipt.json','d2000_queue/persistence_receipt.json','audit_failure.json',
                 'generation_receipt.json','generation_failure.json','export_receipt.json'}
        with api.build_kaggle_client() as client:
            for entry in receipt_entries(client,request,allowed):
                response=requests.get(entry.url,timeout=60);response.raise_for_status()
                value=response.json()
                (out/Path(entry.file_name).name).write_text(json.dumps(value,indent=2)+'\n')
                result[entry.file_name]=value
    (out/'monitor.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    parser.add_argument('--execution-version',type=int)
    fetch(**vars(parser.parse_args()))
