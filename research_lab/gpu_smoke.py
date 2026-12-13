"""Explicit CUDA-only capability smoke; fictional fixture, never a research arm."""
import argparse
import importlib.metadata
import json
from pathlib import Path
from research_lab.backend import private_path
from experiments import core

PACKAGES=('torch','transformers','peft','bitsandbytes','accelerate')
MESSAGES=[{'role':'system','content':'Use only the supplied fictional evidence.'},
          {'role':'user','content':'Fictional test fixture: the blue widget is covered. What is covered?'},
          {'role':'assistant','content':'The blue widget is covered.'}]


def inspect(mounts):
    packages={}
    for name in PACKAGES:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    result={'schema':'november-gpu-capability-v1','model':core.config()['models']['ministral3b'],
        'packages':packages,'mounts_present':[Path(m).is_dir() for m in mounts],
        'cuda_available':False,'model_loaded':False,'training_executed':False,
        'fixture':'fictional non-policy diagnostic only','research_rows':0}
    if packages['torch']:
        import torch
        result['cuda_available']=torch.cuda.is_available()
        if result['cuda_available']:
            result.update(visible_gpu_count=torch.cuda.device_count(),gpu=torch.cuda.get_device_name(0),
                total_gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
                free_gpu_bytes=torch.cuda.mem_get_info(0)[0])
    return result


def run(output,mounts):
    report=inspect(mounts)
    if not report['cuda_available']:raise RuntimeError('CUDA unavailable; no model loaded or training performed')
    if report.get('visible_gpu_count')!=1:raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES=0')
    if not mounts or not all(report['mounts_present']):raise RuntimeError('Required private dataset mount missing')
    if not all(report['packages'].values()):raise RuntimeError('Original QLoRA dependencies missing')
    out=private_path(output)
    if out.exists():raise FileExistsError('Use a fresh diagnostic output; never overwrite research')
    import torch
    from transformers import set_seed
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training,get_peft_model_state_dict,PeftModel
    from experiments.train import language_targets,validate_trainable,collate
    from experiments import reload_check
    set_seed(core.config()['seed']);cfg=core.config()['training']
    out.mkdir(parents=True,mode=0o700)
    def progress(phase):
        report['phase']=phase
        core.write_json(out/'gpu_smoke_progress.json',report)
    progress('loading_exact_base')
    model,tokenizer=core.load_model('ministral3b')
    report['model_loaded']=True
    progress('model_loaded')
    encoded=core.encode_training(tokenizer,MESSAGES,cfg['max_length'])
    targets=language_targets(model)
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True)
    model=get_peft_model(model,LoraConfig(r=cfg['r'],lora_alpha=cfg['alpha'],lora_dropout=cfg['dropout'],
        target_modules=targets,bias='none',task_type='CAUSAL_LM'))
    names=validate_trainable(model,targets)
    initial={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}
    model.config.use_cache=False;model.train()
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['learning_rate'])
    optimizer.zero_grad();losses=[]
    for _ in range(cfg['gradient_accumulation_steps']):
        batch={k:v.to('cuda:0') for k,v in collate([encoded],tokenizer.pad_token_id).items()}
        loss=model(**batch).loss
        if not torch.isfinite(loss) or loss.detach().item()<=0:raise RuntimeError('Invalid diagnostic loss')
        losses.append(float(loss.detach()));(loss/cfg['gradient_accumulation_steps']).backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
    optimizer.step();optimizer.zero_grad()
    report.update(training_executed=True,optimizer_steps=1)
    progress('diagnostic_step_completed')
    weights=get_peft_model_state_dict(model)
    if not any(not torch.equal(initial[k],weights[k].detach().cpu()) for k in initial):
        raise RuntimeError('Diagnostic adapter did not change')
    saved={k:v.detach().cpu().clone() for k,v in weights.items()}
    adapter=out/'diagnostic_adapter_not_for_research';model.save_pretrained(adapter);tokenizer.save_pretrained(adapter)
    progress('adapter_saved')
    del optimizer,model,weights,initial,loss,batch
    import gc
    gc.collect();torch.cuda.empty_cache()
    fresh,_=core.load_model('ministral3b');fresh=prepare_model_for_kbit_training(fresh,use_gradient_checkpointing=False)
    fresh=PeftModel.from_pretrained(fresh,adapter,is_trainable=False)
    check=reload_check.adapter_check(saved,get_peft_model_state_dict(fresh),names)
    if not check['equal']:raise RuntimeError('Diagnostic adapter reload mismatch')
    report.update(status='PASS_DIAGNOSTIC_ONLY',training_executed=True,optimizer_steps=1,
        accumulation_steps=cfg['gradient_accumulation_steps'],mean_loss=sum(losses)/len(losses),
        saved_adapter_sha256=core.sha(adapter/'adapter_model.safetensors'),adapter_reload_equal=True,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),research_rows=0)
    progress('adapter_reload_verified')
    core.write_json(out/'gpu_smoke_receipt.json',report)
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--mount',action='append',default=[])
    ap.add_argument('--output');ap.add_argument('--execute',action='store_true');args=ap.parse_args()
    if args.execute and not args.output:ap.error('--execute requires a new private --output')
    print(json.dumps(run(args.output,args.mount) if args.execute else inspect(args.mount),indent=2))
