"""Actual CPU Qwen3/PEFT native guard checks; no generated data or GPU claims."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.update(HF_HUB_DISABLE_TELEMETRY='1', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1', RAY_USAGE_STATS_ENABLED='0', WANDB_DISABLED='true')
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--module-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--config',type=Path,help='Exact pinned Qwen3-4B config for a meta-device size check')
    args=parser.parse_args()
    sys.path.insert(0,str(args.module_dir.resolve()))
    import _akavion_verl_cpp as native
    import torch
    import transformers
    import peft
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from peft import LoraConfig,get_peft_model
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
    assert transformers.__version__=='5.9.0' and peft.__version__=='0.19.1'
    config=Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=128,
        attention_dropout=0.0,attn_implementation='sdpa')
    base=Qwen3ForCausalLM(config)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    builder=SimpleNamespace(model_config=SimpleNamespace(lora_adapter_path=None,lora_rank=4,lora_alpha=8,
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
        target_parameters=None,exclude_modules=None))
    model=FSDPEngine._build_lora_module(builder,base)
    assert all(p.dtype==torch.float32 for p in model.parameters())
    try:
        before=native.inspect_model(model,config)
    except ValueError:
        actual=model.peft_config['default'].to_dict()
        expected=LoraConfig(task_type='CAUSAL_LM',r=4,lora_alpha=8,lora_dropout=0.,bias='none',
            target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']).to_dict()
        print(json.dumps({'synthetic_lora_config_difference':{k:[expected.get(k),actual.get(k)]
            for k in actual.keys()|expected.keys() if actual.get(k)!=expected.get(k)}},
            default=lambda value:sorted(value) if isinstance(value,set) else str(value)))
        raise
    ids=torch.randint(1,64,(2,16));loss=model(ids,labels=ids,use_cache=False).loss
    loss.backward()
    assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    assert before['sha256']==native.inspect_model(model,config)['sha256']
    observations=[]
    def refused(case,reason):
        try:native.inspect_model(model,config)
        except ValueError as error:
            assert str(error)==reason,(case,str(error),reason)
            observations.append(dict(case=case,reason=reason))
        else:raise AssertionError(case+' accepted')
    lora=model.peft_config['default']
    for field,value in [('lora_dropout',0.1),('use_dora',True),('use_rslora',True),('bias','all')]:
        prior=getattr(lora,field);setattr(lora,field,value)
        try:refused('config-'+field,'verl_lora_config')
        finally:setattr(lora,field,prior)
    with model.disable_adapter():refused('disabled-adapter','verl_lora_config')
    handle = model.get_input_embeddings().register_forward_hook(lambda module, args, output: output)
    try:refused('unknown-input-hook','verl_loaded_method')
    finally:handle.remove()
    layer=next(m for m in model.modules() if type(m).__module__=='peft.tuners.lora.layer')
    prior=layer.scaling['default'];layer.scaling['default']=prior*2
    try:refused('layer-scaling','verl_lora_config')
    finally:layer.scaling['default']=prior
    layer.merge()
    try:refused('merged-adapter','verl_lora_config')
    finally:layer.unmerge()
    rope=next(m for m in model.modules() if type(m).__name__=='Qwen3RotaryEmbedding')
    prior=rope.rope_type;rope.rope_type='dynamic'
    try:refused('stateful-instance-rope','verl_rope_type')
    finally:rope.rope_type=prior
    original=config.rope_parameters
    config.rope_parameters={**original,'rope_type':'dynamic','factor':2.}
    try:refused('stateful-config-rope','verl_rope_type')
    finally:config.rope_parameters=original
    assert native.inspect_model(model,config)['sha256']==before['sha256']
    full=None
    if args.config is not None:
        raw=args.config.read_bytes()
        assert hashlib.sha256(raw).hexdigest()=='8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a'
        full_config=Qwen3Config.from_dict(json.loads(raw))
        full_config._attn_implementation='sdpa'
        with torch.device('meta'):
            full_base=Qwen3ForCausalLM(full_config)
            full_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            full_base.enable_input_require_grads()
            full_model=get_peft_model(full_base,LoraConfig(task_type='CAUSAL_LM',r=16,lora_alpha=32,
                lora_dropout=0.,bias='none',target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
        full_snapshot=native.inspect_model(full_model,full_config)
        full=dict(config_sha256=hashlib.sha256(raw).hexdigest(),snapshot_sha256=full_snapshot['sha256'],
                  modules=len(full_snapshot['facts']['modules']),scope='meta-device_guard_only_no_forward')
    args.out.write_text(json.dumps(dict(module_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        snapshot=before,finite_loss=float(loss.detach()),observations=observations,full_model=full),indent=2)+'\n')
    print('REAL_QWEN_LORA_NATIVE_PASS',len(observations))


if __name__=='__main__':main()
