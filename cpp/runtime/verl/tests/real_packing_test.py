"""Actual Torch/TensorDict/PPO packing math; assembled CPU engine, not FSDP/GPU.

The ordinary scheduler is the unchanged pinned FSDPEngine method. The fixture's
forward_step is a small real differentiable model using the actual vanilla PPO
loss. This isolates denominators, gradient accumulation, probes and AdamW state.
"""
import argparse
from contextlib import nullcontext
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import FunctionType

os.environ.update(HF_HUB_DISABLE_TELEMETRY='1', VLLM_NO_USAGE_STATS='1',
                  DO_NOT_TRACK='1', RAY_USAGE_STATS_ENABLED='0', WANDB_DISABLED='true',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--module-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.module_dir.resolve()), str(Path(__file__).resolve().parents[1])]
    import _akavion_verl_cpp as native
    from akavion_verl_bridge import execute_packing, advantage_facts
    import torch
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu
    from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla
    from verl.workers.config import ActorConfig
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    # The pinned platform dispatcher has no CPU engine. Keep its scheduler's
    # exact code, replacing only the CUDA current-device query in this fixture.
    ordinary_cpu = FunctionType(FSDPEngine.forward_backward_batch.__code__,
        dict(FSDPEngine.forward_backward_batch.__globals__, get_device_id=lambda:torch.device('cpu')))

    torch.set_num_threads(1)
    torch.manual_seed(2718)
    rendezvous = tempfile.NamedTemporaryFile(delete=False)
    rendezvous.close()
    torch.distributed.init_process_group('gloo', init_method='file://' + rendezvous.name,
                                         rank=0, world_size=1)
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 10, dtype=torch.float64)
            self.unused = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
        def forward(self, x):
            return self.linear(x).log_softmax(-1)
    class Engine:
        ulysses_sequence_parallel_size = 1
        scaler = None
        def __init__(self, model):
            self.module = model
            self.optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
            self.config = ActorConfig(strategy='fsdp', rollout_n=8, ppo_micro_batch_size_per_gpu=2,
                                      loss_agg_mode='seq-mean-token-sum-norm',
                                      loss_scale_factor=4, clip_ratio=0.2)
        def get_data_parallel_group(self): return None
        def get_data_parallel_size(self): return 1
        def _gradient_sync_context(self, *, is_last_micro_batch): return nullcontext()
        def optimizer_zero_grad(self): self.optimizer.zero_grad(set_to_none=True)
        def forward_step(self, data, loss_function, forward_only):
            padded = data.select('advantages','loss_mask').to_padded_tensor()
            log = self.module(data['x'])[:, :padded['loss_mask'].shape[-1]]
            self.config.global_batch_info.update(dp_size=1, batch_num_tokens=data['batch_num_tokens'],
                                                 global_batch_size=data['global_batch_size'], loss_scale_factor=4)
            loss, metrics = compute_policy_loss_vanilla(log.detach(), log, padded['advantages'],
                padded['loss_mask'], loss_agg_mode=self.config.loss_agg_mode, config=self.config)
            return loss, {'loss':float(loss.detach()), 'metrics':metrics}
        def ordinary(self, data, loss_function=None, forward_only=False):
            return ordinary_cpu(self, data, loss_function, forward_only)
    # Exact predicates on ragged rows, including signed zero/subnormal and
    # nonfinite values. The helper returns tensor facts; native policy decides.
    facts = advantage_facts(tuple(torch.tensor(row, dtype=torch.float64) for row in
        [[0., -0.], [1e-300], [1., -1.], [float('nan')], [float('inf')]]))
    assert facts == [[True, True], [True, False], [True, False], [False, False], [False, False]]
    baseline = Engine(Model())
    candidate = Engine(copy.deepcopy(baseline.module))
    participating = None
    observations = []
    patterns = [[1,-1,1,-1,1,-1,1,-1], [1,0,-1,0,0,0,0,0], [0]*8,
                [1,1,1,1,1,1,1,0], [0,0,1,0,0,0,0,0], [0]*8]
    try:
        for step, advantages in enumerate(patterns):
            lengths = [2,10,2,10,1,9,2,7]
            data = TensorDict({'x':torch.randn(8,3,dtype=torch.float64),
                'advantages':torch.nested.as_nested_tensor([
                    torch.full((n,),float(value),dtype=torch.float64) for n,value in zip(lengths,advantages)],layout=torch.jagged),
                'loss_mask':torch.nested.as_nested_tensor([
                    torch.ones(n,dtype=torch.float64) for n in lengths],layout=torch.jagged)}, batch_size=[8])
            tu.assign_non_tensor(data, micro_batch_size_per_gpu=2, use_dynamic_bsz=False,
                                 global_batch_size=8, return_model_output=False)
            baseline.optimizer_zero_grad();candidate.optimizer_zero_grad()
            expected = baseline.ordinary(data.clone())
            predicates = advantage_facts(data['advantages'].unbind())
            assert all(finite for finite, _ in predicates)
            plan = native.packing_plan([zero for _, zero in predicates], 2, step == 0)
            actual = execute_packing(candidate, candidate.ordinary, data.clone(), None,
                                     plan, participating, bool(plan['packed']))
            participating = actual['participating']
            max_gradient_error = 0.
            for (name, a), (_, b) in zip(baseline.module.named_parameters(), candidate.module.named_parameters()):
                assert (a.grad is None) == (b.grad is None), name
                if a.grad is not None:
                    max_gradient_error=max(max_gradient_error,float((a.grad-b.grad).abs().max()))
                    torch.testing.assert_close(a.grad,b.grad,atol=1e-14,rtol=1e-12)
            assert abs(sum(expected['loss'])-sum(actual['output']['loss'])) < 1e-12
            baseline.optimizer.step();candidate.optimizer.step()
            for a,b in zip(baseline.module.parameters(),candidate.module.parameters()):
                torch.testing.assert_close(a,b,atol=1e-14,rtol=1e-12)
            for a,b in zip(baseline.module.parameters(),candidate.module.parameters()):
                left=baseline.optimizer.state.get(a,{})
                right=candidate.optimizer.state.get(b,{})
                assert left.keys()==right.keys()
                for key,value in left.items():
                    if isinstance(value,torch.Tensor):
                        torch.testing.assert_close(value,right[key],atol=1e-14,rtol=1e-12)
                    else: assert value==right[key]
            assert baseline.module.unused.grad is None and candidate.module.unused.grad is None
            observations.append(dict(step=step,packed=plan['packed'],counters=actual['counters'],
                                     max_gradient_error=max_gradient_error))
        assert [x['packed'] for x in observations] == [False,True,True,False,True,True]
        prior = participating[0]
        prior[1].requires_grad_(False)
        try:
            execute_packing(candidate,candidate.ordinary,data,None,plan,participating,False)
        except ValueError as error: assert str(error) == 'verl_packing_parameters'
        else: raise AssertionError('frozen participating parameter accepted')
        args.out.write_text(json.dumps(dict(module_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
            torch=torch.__version__,scope='assembled_cpu_engine',observations=observations),indent=2)+'\n')
        print('REAL_PACKING_TENSOR_PASS', len(observations))
    finally:
        torch.distributed.destroy_process_group()
        Path(rendezvous.name).unlink(missing_ok=True)


if __name__ == '__main__': main()
