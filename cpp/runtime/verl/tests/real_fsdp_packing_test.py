"""GPU numerical fixture: real Qwen3/LoRA, FSDP1, checkpointing and AdamW.

Uses the actual pinned scheduler/PPO function with an assembled forward_step.
This validates gradient views and zero fills; full Ray/TransferQueue is tested
separately through the public two-update training smoke.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.update(HF_HUB_DISABLE_TELEMETRY='1',VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',
                  RAY_USAGE_STATS_ENABLED='0',WANDB_DISABLED='true',OMP_NUM_THREADS='1')


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stress-optimizer',action='store_true',
        help='Reproduce the separate 100x-LR/weight-decay stress test; not the primary recipe')
    parser.add_argument('--unprobed',action='store_true',help='Exercise packing without the sampled backward probe')
    args=parser.parse_args()
    import torch
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP,MixedPrecision
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from tensordict import TensorDict
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
    from verl.workers.config import ActorConfig
    from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla
    from verl.utils.fsdp_utils import get_fsdp_wrap_policy
    from verl.utils import tensordict_utils as tu
    import _akavion_verl_cpp as native
    from akavion_verl_bridge import execute_packing, advantage_facts
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.cuda.set_device(0);torch.set_num_threads(1);torch.manual_seed(2718)
    torch.distributed.init_process_group('nccl',init_method='tcp://127.0.0.1:29871',rank=0,world_size=1)
    config=Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=128,
        attention_dropout=0.,attn_implementation='sdpa')
    base=Qwen3ForCausalLM(config)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    builder=SimpleNamespace(model_config=SimpleNamespace(lora_adapter_path=None,lora_rank=4,lora_alpha=8,
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
        target_parameters=None,exclude_modules=None))
    model=FSDPEngine._build_lora_module(builder,base)
    assert all(p.dtype==torch.float32 for p in model.parameters())
    class Engine:
        ulysses_sequence_parallel_size=1
        scaler=None
        _gradient_sync_context=FSDPEngine._gradient_sync_context
        ordinary=FSDPEngine.forward_backward_batch
        def __init__(self,model):
            wrap=get_fsdp_wrap_policy(model,config={'min_num_params':0},is_lora=True)
            self.module=FSDP(model,device_id=0,auto_wrap_policy=wrap,use_orig_params=True,
                mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,reduce_dtype=torch.float32,buffer_dtype=torch.float32))
            self.engine_config=SimpleNamespace(use_no_sync_for_gradient_accumulation=True)
            self.optimizer=torch.optim.AdamW(self.module.parameters(),
                lr=3e-3 if args.stress_optimizer else 3e-5,
                weight_decay=.01 if args.stress_optimizer else 0.)
            self.config=ActorConfig(strategy='fsdp',rollout_n=8,ppo_micro_batch_size_per_gpu=2,
                loss_agg_mode='seq-mean-token-sum-norm',loss_scale_factor=512)
        def get_data_parallel_group(self):return None
        def get_data_parallel_size(self):return 1
        def optimizer_zero_grad(self):self.optimizer.zero_grad(set_to_none=True)
        def forward_step(self,data,loss_function,forward_only):
            # Match the real engine's autocast context. PEFT can cast its input
            # to fp32 master dtype before an FSDP-wrapped bf16 adapter linear.
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                out=self.module(data['input_ids'],attention_mask=data['attention_mask'],use_cache=False)
            full=out.logits[:,:-1].float().log_softmax(-1).gather(-1,data['input_ids'][:,1:,None]).squeeze(-1)
            padded=data.select('advantages','loss_mask').to_padded_tensor()
            log=full[:,:padded['loss_mask'].shape[-1]]
            self.config.global_batch_info.update(dp_size=1,batch_num_tokens=data['batch_num_tokens'],
                                                 global_batch_size=8,loss_scale_factor=512)
            loss,metrics=compute_policy_loss_vanilla(log.detach(),log,padded['advantages'],padded['loss_mask'],
                loss_agg_mode=self.config.loss_agg_mode,config=self.config)
            return loss,{'loss':float(loss.detach()),'metrics':metrics}
    baseline=Engine(copy.deepcopy(model));candidate=Engine(copy.deepcopy(model))
    del model,base
    frozen={name:p.detach().clone() for name,p in baseline.module.named_parameters() if not p.requires_grad}
    participants=None;observations=[]
    patterns=[[1,-1,1,-1,1,-1,1,-1],[1,0,-1,0,0,0,0,0],[0]*8,[1,1,1,1,1,1,1,0],[0,0,1,0,0,0,0,0],[0]*8]
    def numerical(a,b,phase,step):
        maximum=0.;error=0.;reference=0.
        for x,y in zip(a,b):
            assert (x is None)==(y is None)
            if x is None:continue
            assert bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all())
            x=x.detach();y=y.detach()
            delta=(x.float()-y.float()).double();reference+=float(x.double().square().sum())
            error+=float(delta.square().sum());maximum=max(maximum,float(delta.abs().max()))
        relative=(error/max(reference,1e-30))**.5
        print(json.dumps(dict(step=step,phase=phase,max_abs=maximum,relative_l2=relative)),flush=True)
        assert maximum<=1e-3 and relative<=.02,(maximum,relative)
        return dict(max_abs=maximum,relative_l2=relative)
    try:
        before=native.inspect_model(candidate.module,candidate.module.config)['sha256']
        for step,advantages in enumerate(patterns):
            lengths=[2,10,2,10,1,9,2,7]
            ids=torch.randint(1,64,(8,11),device='cuda')
            mask=torch.stack([torch.arange(11,device='cuda')<n+1 for n in lengths])
            data=TensorDict(dict(input_ids=ids,attention_mask=mask,
                advantages=torch.nested.as_nested_tensor([torch.full((n,),float(v),device='cuda') for n,v in zip(lengths,advantages)],layout=torch.jagged),
                loss_mask=torch.nested.as_nested_tensor([torch.ones(n,device='cuda') for n in lengths],layout=torch.jagged)),batch_size=[8])
            tu.assign_non_tensor(data,micro_batch_size_per_gpu=2,use_dynamic_bsz=False,global_batch_size=8,return_model_output=False)
            baseline.optimizer_zero_grad();candidate.optimizer_zero_grad()
            ordinary=baseline.ordinary(data.clone(),None)
            predicates=advantage_facts(data['advantages'].unbind())
            assert all(finite for finite,_ in predicates)
            plan=native.packing_plan([zero for _,zero in predicates],2,step==0)
            actual=execute_packing(candidate,candidate.ordinary,data.clone(),None,plan,participants,
                bool(plan['packed']) and not args.unprobed)
            participants=actual['participating']
            gradient=numerical([p.grad for p in baseline.module.parameters()],[p.grad for p in candidate.module.parameters()],
                'gradient',step)
            for engine in [baseline,candidate]:
                assert all(p.dtype==torch.float32 and (p.grad is None or p.grad.dtype==torch.float32)
                           for p in engine.module.parameters() if p.requires_grad)
            if not any(advantages):
                assert all(p.grad is None or not bool(p.grad.any()) for p in candidate.module.parameters())
            norms=[float(e.module.clip_grad_norm_(1.)) for e in [baseline,candidate]]
            for e in [baseline,candidate]:e.optimizer.step()
            for e in [baseline,candidate]:
                assert all(v.dtype==torch.float32 and bool(torch.isfinite(v).all())
                           for state in e.optimizer.state.values() for v in state.values()
                           if isinstance(v,torch.Tensor))
            parameters=numerical([p for p in baseline.module.parameters() if p.requires_grad],
                                 [p for p in candidate.module.parameters() if p.requires_grad],'parameters',step)
            observations.append(dict(step=step,packed=plan['packed'],gradient=gradient,parameters=parameters,
                grad_norms=norms,counters=actual['counters'],loss_difference=abs(sum(ordinary['loss'])-sum(actual['output']['loss']))))
        assert before==native.inspect_model(candidate.module,candidate.module.config)['sha256']
        for engine in [baseline,candidate]:
            for name,p in engine.module.named_parameters():
                if not p.requires_grad:assert torch.equal(p,frozen[name]),name
        args.out.write_text(json.dumps(dict(scope='real_GPU_FSDP_assembled_forward_not_Ray',observations=observations,
            optimizer=dict(lr=3e-3 if args.stress_optimizer else 3e-5,weight_decay=.01 if args.stress_optimizer else 0.),
            probe_mode='disabled' if args.unprobed else 'every_packed_window',
            module_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),torch=torch.__version__),indent=2)+'\n')
        print('REAL_FSDP_PACKING_PASS',len(observations))
    finally:torch.distributed.destroy_process_group()


if __name__=='__main__':main()
