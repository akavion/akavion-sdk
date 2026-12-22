"""Coordinator and 4-toggle schedule contract tests using pure-stdlib test doubles."""
import asyncio
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import akavion
from akavion import _skyrl_schedule, skyrl
from akavion_runtime.status import Refusal

_AUTH_SERVER = None
_AUTH_THREAD = None
_AUTH_TMP = None
_SAVED_AKV_ENV = None


def setUpModule():
    global _AUTH_SERVER, _AUTH_THREAD, _AUTH_TMP, _SAVED_AKV_ENV

    class _AuthHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.headers.get('Authorization') == 'Bearer skyrl-test-token' and '/training-runs' in self.path:
                body = b'{"items":[]}'
                self.send_response(200)
            else:
                body = b'{"error":{"code":"invalid_api_key"}}'
                self.send_response(401)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    _SAVED_AKV_ENV = {k: v for k, v in os.environ.items() if k.startswith('AKAVION_')}
    for k in list(_SAVED_AKV_ENV):
        os.environ.pop(k, None)
    _AUTH_TMP = tempfile.TemporaryDirectory()
    token_path = Path(_AUTH_TMP.name) / 'token'
    token_path.write_text('skyrl-test-token', encoding='ascii')
    token_path.chmod(0o600)
    _AUTH_SERVER = HTTPServer(('127.0.0.1', 0), _AuthHandler)
    _AUTH_THREAD = threading.Thread(target=_AUTH_SERVER.serve_forever, daemon=True)
    _AUTH_THREAD.start()
    os.environ.update(
        AKAVION_ENDPOINT=f'http://127.0.0.1:{_AUTH_SERVER.server_port}',
        AKAVION_ORG_ID='00000000-0000-4000-8000-000000000001',
        AKAVION_TOKEN_FILE=str(token_path),
        AKAVION_DEV_LOOPBACK='1',
    )


def tearDownModule():
    for k in [k for k in os.environ if k.startswith('AKAVION_')]:
        os.environ.pop(k, None)
    if _SAVED_AKV_ENV:
        os.environ.update(_SAVED_AKV_ENV)
    if _AUTH_SERVER is not None:
        _AUTH_SERVER.shutdown()
        _AUTH_SERVER.server_close()
    if _AUTH_THREAD is not None:
        _AUTH_THREAD.join(timeout=3)
    if _AUTH_TMP is not None:
        _AUTH_TMP.cleanup()


_VALID_QWEN3_CONFIG = json.dumps({
    'model_type': 'qwen3',
    'architectures': ['Qwen3ForCausalLM'],
    'attention_dropout': 0.0,
    'hidden_size': 1024,
}).encode('utf-8')


def _v4_selector(rf, rp, we, fws):
    return json.dumps({
        'schema': 'akavion.strategy-config.v4',
        'optimizations': {
            'rescore_fusion': rf,
            'zero_advantage_row_packing': rp,
            'witness_elision': we,
            'fast_weight_sync': fws,
        },
    })


class Config:
    def __init__(self, *, strategy='megatron', gpus=2, tp=2, use_kl_loss=True, lora_rank=0,
                 weight_decay=0.0, micro_bsz=2, train_bsz=4):
        engine = SimpleNamespace(tensor_model_parallel_size=tp, pipeline_model_parallel_size=1,
                                 context_parallel_size=1, expert_model_parallel_size=1)
        off_policy = SimpleNamespace(
            tis_ratio_type=None, sequence_mask_metric=None,
            outlier_token_is_threshold_low=None, outlier_token_is_threshold_high=None,
            token_mask_is_threshold_low=None, token_mask_is_threshold_high=None,
        )
        policy = SimpleNamespace(
            model=SimpleNamespace(path='/model', lora=SimpleNamespace(rank=lora_rank, dropout=0.0, init_adapter_path=None)),
            optimizer_config=SimpleNamespace(weight_decay=weight_decay, lr=1e-5, offload_after_step=True),
            sequence_parallel_size=1,
            use_torch_compile=False,
        )
        ref = SimpleNamespace(model=SimpleNamespace(path='/model'), sequence_parallel_size=1)
        if strategy == 'megatron':
            policy.megatron_config = engine
            ref.megatron_config = engine
        self.trainer = SimpleNamespace(
            strategy=strategy,
            algorithm=SimpleNamespace(
                advantage_estimator='grpo',
                use_kl_loss=use_kl_loss,
                use_kl_in_reward=False,
                use_entropy_loss=False,
                policy_loss_type='regular',
                off_policy_correction=off_policy,
                use_tis=False,
            ),
            resume_mode=None,
            fully_async=SimpleNamespace(simulate_training=False),
            mtp=SimpleNamespace(enabled=False),
            critic=SimpleNamespace(model=SimpleNamespace(path=None)),
            policy=policy,
            ref=ref,
            placement=SimpleNamespace(colocate_all=True, policy_num_nodes=1, ref_num_nodes=1,
                                      policy_num_gpus_per_node=gpus, ref_num_gpus_per_node=gpus),
            train_batch_size=train_bsz,
            policy_mini_batch_size=train_bsz,
            micro_train_batch_size_per_gpu=micro_bsz,
            update_epochs_per_batch=1,
        )
        self.generator = SimpleNamespace(
            step_wise_trajectories=False,
            inference_engine=SimpleNamespace(
                backend='vllm', num_engines=gpus,
                tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
                run_engines_locally=True, weight_sync_backend='nccl',
            ),
        )
        self.environment = SimpleNamespace(env_class='gsm8k')


# ---------------------------------------------------------------------------
# Lightweight pure-Python Tensor / Batch / Worker doubles (no torch/ray needed)
# ---------------------------------------------------------------------------

class FakeTensor:
    def __init__(self, rows, *, requires_grad=False):
        if isinstance(rows, FakeTensor):
            rows = [list(r) if isinstance(r, list) else r for r in rows._data]
        self._data = rows
        self.requires_grad = requires_grad
        self.grad = None
        self.device = SimpleNamespace(type='cpu')

    @property
    def ndim(self):
        return 2 if self._data and isinstance(self._data[0], list) else 1

    @property
    def shape(self):
        if self.ndim == 2:
            return (len(self._data), len(self._data[0]))
        return (len(self._data),)

    def __len__(self):
        return len(self._data)

    def numel(self):
        return self.shape[0] * self.shape[1] if self.ndim == 2 else len(self._data)

    def tolist(self):
        return [list(r) if isinstance(r, list) else r for r in self._data]

    def detach(self):
        return FakeTensor(self.tolist(), requires_grad=False)

    def clone(self):
        return FakeTensor(self.tolist(), requires_grad=self.requires_grad)

    def contiguous(self):
        return self

    def cpu(self):
        return self

    def __getitem__(self, item):
        if isinstance(item, slice):
            return FakeTensor(self._data[item])
        if isinstance(item, int):
            val = self._data[item]
            return FakeTensor(list(val)) if isinstance(val, list) else val
        if isinstance(item, FakeTensor):
            if self.ndim == 2 and item.ndim == 2:
                selected = []
                for row, mrow in zip(self._data, item._data, strict=True):
                    for v, m in zip(row, mrow, strict=True):
                        if m:
                            selected.append(v)
                return FakeTensor(selected)
            return FakeTensor([list(self._data[int(i)]) if isinstance(self._data[int(i)], list)
                               else self._data[int(i)] for i in item._data])
        if isinstance(item, (list, tuple)):
            return FakeTensor([list(self._data[int(i)]) if isinstance(self._data[int(i)], list)
                               else self._data[int(i)] for i in item])
        raise TypeError(f'unsupported index {type(item)}')

    def __setitem__(self, item, value):
        if isinstance(item, slice):
            indices = range(*item.indices(len(self._data)))
            for i in indices:
                if isinstance(self._data[i], list):
                    self._data[i] = [value] * len(self._data[i])
                else:
                    self._data[i] = value
            return
        raise TypeError(f'unsupported setitem {type(item)}')

    def _binop(self, other, fn):
        if isinstance(other, FakeTensor):
            if self.ndim == 2:
                return FakeTensor([[fn(a, b) for a, b in zip(r1, r2, strict=True)]
                                   for r1, r2 in zip(self._data, other._data, strict=True)])
            return FakeTensor([fn(a, b) for a, b in zip(self._data, other._data, strict=True)])
        if self.ndim == 2:
            return FakeTensor([[fn(a, other) for a in r] for r in self._data])
        return FakeTensor([fn(a, other) for a in self._data])

    def __eq__(self, other):
        return self._binop(other, lambda a, b: a == b)

    __hash__ = object.__hash__

    def __ne__(self, other):
        return self._binop(other, lambda a, b: a != b)

    def __gt__(self, other):
        return self._binop(other, lambda a, b: a > b)

    def __or__(self, other):
        return self._binop(other, lambda a, b: bool(a) or bool(b))

    def item(self):
        if self.ndim == 2:
            return self._data[0][0]
        return self._data[0]

    def all(self, dim=None):
        if dim is None:
            if self.ndim == 2:
                return FakeTensor([all(bool(x) for r in self._data for x in r)])
            return FakeTensor([all(bool(x) for x in self._data)])
        if dim in (-1, 1) and self.ndim == 2:
            return FakeTensor([all(bool(x) for x in r) for r in self._data])
        raise ValueError(f'unsupported dim {dim}')

    def __bool__(self):
        if self.ndim == 2:
            return all(bool(x) for r in self._data for x in r)
        return all(bool(x) for x in self._data)

    def any(self):
        if self.ndim == 2:
            return any(bool(x) for r in self._data for x in r)
        return any(bool(x) for x in self._data)


def _fake_torch_module():
    def isfinite(t):
        if isinstance(t, FakeTensor):
            if t.ndim == 2:
                return FakeTensor([[math.isfinite(x) for x in r] for r in t._data])
            return FakeTensor([math.isfinite(x) for x in t._data])
        return math.isfinite(t)

    def zeros_like(t):
        if t.ndim == 2:
            return FakeTensor([[0.0] * t.shape[1] for _ in range(t.shape[0])])
        return FakeTensor([0.0] * len(t))

    return SimpleNamespace(
        Tensor=FakeTensor,
        long='int64',
        tensor=lambda vals, dtype=None, device=None: FakeTensor(list(vals)),
        stack=lambda items: FakeTensor([bool(x) for x in items]),
        isfinite=isfinite,
        zeros_like=zeros_like,
    )


class FakeBatch(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.metadata = {}

    def __len__(self):
        for v in self.values():
            if v is not None:
                return len(v)
        return 0

    def __getitem__(self, key):
        if isinstance(key, slice):
            out = FakeBatch({k: (None if v is None else v[key]) for k, v in self.items()})
            out.metadata = dict(self.metadata)
            return out
        return super().__getitem__(key)

    def select(self, keys, metadata_keys=None):
        out = FakeBatch({k: self[k] for k in keys})
        out.metadata = self.metadata if metadata_keys is None else {k: self.metadata[k] for k in metadata_keys}
        return out


def _fake_pad_batch(batch, pad_size):
    if pad_size == 0:
        return batch
    out_data = {}
    for key, val in batch.items():
        if val is None:
            out_data[key] = None
        elif key == 'loss_mask':
            cols = val.shape[1]
            out_data[key] = FakeTensor(val.tolist() + [[0.0] * cols for _ in range(pad_size)])
        else:
            rows = val.tolist()
            out_data[key] = FakeTensor(rows + [list(rows[0]) for _ in range(pad_size)])
    out = FakeBatch(out_data)
    out.metadata = dict(batch.metadata)
    out.metadata['pad_size'] = pad_size
    return out


class Dispatch:
    def __init__(self, group):
        self._actor_groups = {'policy': group}
        self.staged = []

    def stage_data(self, model, data, boundaries):
        self.staged.append(data)


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self._num_training_gpus = cfg.trainer.placement.policy_num_gpus_per_node
        self.total_training_steps = 2
        self.global_step = 0
        self._callback_handler = SimpleNamespace(callbacks=[])
        if cfg.trainer.strategy == 'fsdp':
            self.policy_model = SimpleNamespace(actor_infos=[SimpleNamespace(rank=SimpleNamespace(
                world_size=self._num_training_gpus, tp=0, dp=dp, sp=0, pp=0,
                pp_size=1, dp_size=self._num_training_gpus)) for dp in range(self._num_training_gpus)])
        else:
            tp_size = cfg.trainer.policy.megatron_config.tensor_model_parallel_size
            dp_size = self._num_training_gpus // tp_size
            self.policy_model = SimpleNamespace(actor_infos=[SimpleNamespace(rank=SimpleNamespace(
                world_size=self._num_training_gpus, tp=tp, dp=dp, sp=0, pp=0,
                pp_size=1, dp_size=dp_size)) for dp in range(dp_size) for tp in range(tp_size)])

        self.dispatch = Dispatch(self.policy_model)

    def _execute_training_step(self):
        data = {'returns': SimpleNamespace(shape=(2, 3)), 'advantages': object()}
        self.dispatch.stage_data('policy', data, [(0, 2)])

    def add_callback(self, callback):
        self._callback_handler.callbacks.append(callback)

    def train(self):
        callback, = self._callback_handler.callbacks
        state = SimpleNamespace(global_step=0, total_steps=2, logs={})
        callback.on_train_start(self, state, None)
        callback.on_log(self, state, None)
        for step in (1, 2):
            for _ in range(getattr(self.cfg, 'stages_per_step', 1)):
                self._execute_training_step()
            if step == getattr(self.cfg, 'fail_at_step', None):
                raise RuntimeError('customer exception with private content')
            state.global_step = step
            state.logs = {'trainer/global_step': step, 'policy/grad_norm': 1.25, 'prompt': 'private'}
            callback.on_log(self, state, None)
        callback.on_train_end(self, state, None)


class Experiment:
    def __init__(self, cfg):
        self.cfg = cfg
        self.trainer = None

    def _setup_trainer(self):
        self.trainer = Trainer(self.cfg)
        return self.trainer

    def run(self):
        self._setup_trainer().train()


# ---------------------------------------------------------------------------
# Full 4-toggle schedule coordinator + worker doubles
# ---------------------------------------------------------------------------

class FakeWorkerActor:
    def __init__(self, strategy, *, weight_decay=0.0, momentum=0.0, finite_params=True):
        self.cfg = SimpleNamespace(
            strategy=strategy,
            policy=SimpleNamespace(optimizer_config=SimpleNamespace(weight_decay=weight_decay)),
        )
        self.param = FakeTensor([1.0 if finite_params else float('nan'), 2.0], requires_grad=True)
        self.cleared_grads = 0
        self.scheduler_steps = []
        self.zero_grad_buffer_calls = 0
        self._micro_batches_accumulated = 0
        self._lr = 1e-5
        self.loss_calls = []

        def base_loss(log_probs, old_log_probs, advantages, config=None, loss_mask=None, rollout_logprobs=None, **kw):
            self.loss_calls.append((old_log_probs is not None, advantages.shape))
            if old_log_probs is None:
                raise TypeError('old_log_probs cannot be None without rescore fusion')
            total = 0.0
            for arow, mrow in zip(advantages.tolist(), loss_mask.tolist(), strict=True):
                for a, m in zip(arow, mrow, strict=True):
                    total += (-a * m)
            return total, {'clip_ratio': 0.0}

        self.policy_loss_fn = base_loss
        if strategy == 'megatron':
            self._chunk = SimpleNamespace(
                parameters=lambda: [self.param],
                zero_grad_buffer=self._zero_grad_buffer,
            )
            self.actor_module = [self._chunk]
            self.model = SimpleNamespace(policy_loss_fn=base_loss, _pending_grad_sync=None)
        else:
            self.model = SimpleNamespace(parameters=lambda: [self.param])

        exp_avg = FakeTensor([momentum, momentum]) if momentum != 0.0 else None
        state = {self.param: {'exp_avg': exp_avg}} if exp_avg is not None else {}
        self.optimizer = SimpleNamespace(
            param_groups=[{'weight_decay': weight_decay, 'lr': self._lr}],
            state=state,
            zero_grad=self._opt_zero_grad,
        )
        self.scheduler = SimpleNamespace(step=self._sched_step)

    def _zero_grad_buffer(self):
        self.zero_grad_buffer_calls += 1

    def _opt_zero_grad(self):
        self.cleared_grads += 1

    def _sched_step(self, *args):
        self.scheduler_steps.append(args)

    def get_lr(self):
        return self._lr


class FakeRayHandle:
    def __init__(self, actor):
        self.actor = actor
        self.__ray_call__ = SimpleNamespace(remote=lambda fn, *args: fn(self.actor, *args))


class FakeInferenceClient:
    def __init__(self):
        self.sleep_levels = []
        self.wake_tags = []
        self.sleeping = False
        self.weight_version = 0
        self.uses_lora_weight_sync = False

    async def sleep(self, level=2, tags=None):
        self.sleep_levels.append(level)
        self.sleeping = True

    async def is_sleeping(self):
        return self.sleeping

    async def wake_up(self, tags=None):
        self.wake_tags.append(tuple(tags or ()))
        if tags == ['kv_cache']:
            self.sleeping = False

    def increment_weight_version(self):
        self.weight_version += 1


class ScheduleDispatch:
    def __init__(self, cfg, policy_group, client):
        self.cfg = cfg
        self.colocate_all = cfg.trainer.placement.colocate_all
        self._actor_groups = {'policy': policy_group}
        self._inference_engine_client = client
        self._gpu_state = {'policy': SimpleNamespace(model_on_gpu=False, optimizer_on_gpu=False)}
        self.last_weight_sync_seconds = None
        self.empty_cache_calls = 0
        self.forward_calls = 0
        self.staged_batches = []
        self.fb_batches = []
        self.optim_steps = 0
        self.broadcasts = 0
        self.backloads = 0
        self.offloads = 0
        self.probe_corrupt_loss = None
        self.probe_corrupt_grad = None

    def dp_size(self, model):
        return self._actor_groups[model].actor_infos[0].rank.dp_size

    def _ensure_on_gpu(self, model, need_optimizer=True, need_model=True):
        st = self._gpu_state[model]
        if (need_model and not st.model_on_gpu) or (need_optimizer and not st.optimizer_on_gpu):
            self.backloads += 1
        if need_model:
            st.model_on_gpu = True
        if need_optimizer:
            st.optimizer_on_gpu = True

    def offload_for_sampling(self):
        st = self._gpu_state['policy']
        if st.model_on_gpu or st.optimizer_on_gpu:
            self.offloads += 1
            st.model_on_gpu = False
            st.optimizer_on_gpu = False

    def empty_cache(self, model=None):
        self.empty_cache_calls += 1

    def stage_data(self, model, data, boundaries):
        self.staged_batches.append((model, data, boundaries))
        return [[data[s:e]] for s, e in boundaries]

    def forward(self, model, data):
        self.forward_calls += 1
        self._ensure_on_gpu(model, need_optimizer=False, need_model=True)
        cols = data['loss_mask'].shape[1]
        outputs = [{'logprobs': [-0.5] * cols} for _ in range(len(data))]
        return SimpleNamespace(loss_fn_outputs=outputs, metrics={})

    def forward_backward_from_staged(self, model, chunk_refs, loss_normalization=None):
        self._ensure_on_gpu(model, need_optimizer=True, need_model=True)
        batch = chunk_refs[0]
        self.fb_batches.append(batch)
        actor = self._actor_groups[model].actor_infos[0].handle.actor
        loss_fn = actor.model.policy_loss_fn if self.cfg.trainer.strategy == 'megatron' else actor.policy_loss_fn
        lp = FakeTensor([[-0.5] * batch['loss_mask'].shape[1] for _ in range(len(batch))])
        loss_val, metrics = loss_fn(
            lp, batch.get('action_log_probs'), batch['advantages'],
            config=self.cfg.trainer.algorithm, loss_mask=batch['loss_mask'],
        )
        if self.probe_corrupt_loss is not None and loss_val == 0.0:
            loss_val = self.probe_corrupt_loss
        grad_val = float(loss_val)
        if self.probe_corrupt_grad is not None and loss_val == 0.0:
            grad_val = float(self.probe_corrupt_grad)
        for info in self._actor_groups[model].actor_infos:
            info.handle.actor.param.grad = FakeTensor([grad_val, grad_val])
        return SimpleNamespace(
            loss_fn_outputs=[],
            metrics={'policy_loss': float(loss_val), 'final_loss': float(loss_val),
                     'policy_entropy': 0.1, 'policy_lr': actor.get_lr(), **metrics},
        )

    def optim_step(self, model):
        self._ensure_on_gpu(model, need_optimizer=True, need_model=True)
        self.optim_steps += 1
        grad_norm = 0.0
        for info in self._actor_groups[model].actor_infos:
            actor = info.handle.actor
            grad = getattr(actor.param, 'grad', None)
            has_nonzero_grad = bool(grad is not None and any(v != 0.0 for v in grad.tolist()))
            wd = float(actor.optimizer.param_groups[0].get('weight_decay', 0.0) or 0.0)
            has_mom = bool(actor.optimizer.state)
            if has_nonzero_grad or wd != 0.0 or has_mom:
                actor.param._data[0] += 0.01
                grad_norm = 0.5
            if self.cfg.trainer.strategy == 'megatron':
                actor.scheduler.step(1)
            else:
                actor.scheduler.step()
        return grad_norm

    async def save_weights_for_sampler(self, model_id=None):
        self.broadcasts += 1
        if self.colocate_all:
            self.offload_for_sampling()
            if await self._inference_engine_client.is_sleeping():
                await self._inference_engine_client.wake_up(tags=['weights'])
                await self._inference_engine_client.wake_up(tags=['kv_cache'])
        self._inference_engine_client.increment_weight_version()
        self.last_weight_sync_seconds = 0.01


class ScheduleTrainer:
    def __init__(self, cfg, step_batches, *, weight_decay=0.0, momentum=0.0, fail_at_step=None):
        self.cfg = cfg
        self.colocate_all = cfg.trainer.placement.colocate_all
        self._num_training_gpus = cfg.trainer.placement.policy_num_gpus_per_node
        self.total_training_steps = len(step_batches)
        self.global_step = 0
        self.has_critic = False
        self.ref_model = None
        self.all_metrics = {}
        self._callback_handler = SimpleNamespace(callbacks=[])
        self._step_batches = step_batches
        self._fail_at_step = fail_at_step
        self.policy_forward_runs = 0
        self.inference_engine_client = FakeInferenceClient()

        if cfg.trainer.strategy == 'fsdp':
            infos = [
                SimpleNamespace(
                    handle=FakeRayHandle(FakeWorkerActor('fsdp', weight_decay=weight_decay, momentum=momentum)),
                    rank=SimpleNamespace(world_size=self._num_training_gpus, tp=0, dp=dp, sp=0, pp=0,
                                         pp_size=1, dp_size=self._num_training_gpus),
                )
                for dp in range(self._num_training_gpus)
            ]
        else:
            tp_size = cfg.trainer.policy.megatron_config.tensor_model_parallel_size
            dp_size = self._num_training_gpus // tp_size
            infos = [
                SimpleNamespace(
                    handle=FakeRayHandle(FakeWorkerActor('megatron', weight_decay=weight_decay, momentum=momentum)),
                    rank=SimpleNamespace(world_size=self._num_training_gpus, tp=tp, dp=dp, sp=0, pp=0,
                                         pp_size=1, dp_size=dp_size),
                )
                for dp in range(dp_size) for tp in range(tp_size)
            ]
        self.policy_model = SimpleNamespace(actor_infos=infos, get_dp_size=lambda: infos[0].rank.dp_size)
        self.dispatch = ScheduleDispatch(cfg, self.policy_model, self.inference_engine_client)

    def add_callback(self, callback):
        self._callback_handler.callbacks.append(callback)

    def _skip_policy_forward(self, training_input):
        return False

    def fwd_logprobs_values_reward(self, training_input):
        if self._skip_policy_forward(training_input):
            training_input['action_log_probs'] = None
        else:
            self.policy_forward_runs += 1
            out = self.dispatch.forward('policy', training_input)
            training_input['action_log_probs'] = FakeTensor([o['logprobs'] for o in out.loss_fn_outputs])
        self.dispatch.empty_cache()
        return training_input

    def _normalize_advantages(self, data, boundaries, normalizations, prompt_boundaries=None):
        return data

    def _execute_training_step(self, model, data):
        boundaries = data.metadata[f'{model}_mini_batch_boundaries']
        chunk_refs = self.dispatch.stage_data(model, data, boundaries)
        status = self.dispatch.forward_backward_from_staged(model, chunk_refs[0])
        grad_norm = self.dispatch.optim_step(model)
        return {**status.metrics, 'grad_norm': grad_norm}

    def train_critic_and_policy(self, data):
        status = self._execute_training_step('policy', data)
        for k, v in status.items():
            self.all_metrics[f'policy/{k}'] = v
        self.dispatch.empty_cache()
        return status

    async def _train_async(self):
        await self.dispatch.save_weights_for_sampler()
        callback, = self._callback_handler.callbacks
        state = SimpleNamespace(global_step=0, total_steps=self.total_training_steps, logs={})
        callback.on_train_start(self, state, None)
        for idx, batch in enumerate(self._step_batches, start=1):
            self.global_step = idx
            if self.colocate_all:
                await self.inference_engine_client.sleep()
            batch = self.fwd_logprobs_values_reward(batch)
            status = self.train_critic_and_policy(batch)
            if self._fail_at_step == idx:
                raise RuntimeError('customer exception during schedule step')
            await self.dispatch.save_weights_for_sampler()
            state.global_step = idx
            state.logs = {
                'trainer/global_step': idx,
                'policy/policy_loss': status.get('policy_loss', 0.0),
                'policy/grad_norm': status.get('grad_norm', 0.0),
                'policy/policy_lr': status.get('policy_lr', 1e-5),
            }
            callback.on_log(self, state, None)
        callback.on_train_end(self, state, None)

    def train(self):
        asyncio.run(self._train_async())


class ScheduleExperiment:
    def __init__(self, cfg, step_batches, *, weight_decay=0.0, momentum=0.0, fail_at_step=None):
        self.cfg = cfg
        self.step_batches = step_batches
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.fail_at_step = fail_at_step
        self.trainer = None

    def _setup_trainer(self):
        self.trainer = ScheduleTrainer(
            self.cfg, self.step_batches,
            weight_decay=self.weight_decay,
            momentum=self.momentum,
            fail_at_step=self.fail_at_step,
        )
        return self.trainer

    def run(self):
        self._setup_trainer().train()


def _make_batch(adv_rows, cols=3):
    n = len(adv_rows)
    batch = FakeBatch({
        'sequences': FakeTensor([[1, 2, 3, 4] for _ in range(n)]),
        'attention_mask': FakeTensor([[1, 1, 1, 1] for _ in range(n)]),
        'loss_mask': FakeTensor([[1.0] * cols for _ in range(n)]),
        'response_mask': FakeTensor([[1] * cols for _ in range(n)]),
        'advantages': FakeTensor([[float(a)] * cols for a in adv_rows]),
        'returns': FakeTensor([[float(a)] * cols for a in adv_rows]),
    })
    batch.metadata = {'response_length': cols, 'policy_mini_batch_boundaries': [(0, n)]}
    return batch


def _fake_skyrl_modules():
    fake_torch = _fake_torch_module()
    fake_ray = SimpleNamespace(get=lambda refs, timeout=None: list(refs),
                               exceptions=SimpleNamespace(GetTimeoutError=TimeoutError))
    fake_norm = SimpleNamespace(from_batch=lambda batch: SimpleNamespace(num_sequences=len(batch)))
    fake_reduce = lambda metrics, sum_loss_metrics=False: {k: sum(v) / len(v) for k, v in metrics.items() if v}
    return {
        'torch': fake_torch,
        'ray': fake_ray,
        'skyrl.backends.skyrl_train.training_batch': SimpleNamespace(
            TrainingInputBatch=FakeBatch, pad_training_input_batch=_fake_pad_batch),
        'skyrl.backends.skyrl_train.utils.loss_normalization': SimpleNamespace(
            MinibatchLossNormalization=fake_norm),
        'skyrl.backends.skyrl_train.workers.worker_utils': SimpleNamespace(reduce_metrics=fake_reduce),
        'skyrl.train.utils.trainer_utils': SimpleNamespace(
            finalize_minibatch_rollout_logprob_diff_std=lambda metrics: None),
    }


class Coordinator(unittest.TestCase):
    def test_recipe_admits_megatron_and_fsdp_and_refuses_unknown_capabilities(self):
        for cfg in (
                Config(strategy='megatron', gpus=2, tp=2),
                Config(strategy='megatron', gpus=2, tp=1),
                Config(strategy='megatron', gpus=1, tp=1),
                Config(strategy='fsdp', gpus=1, tp=1),
                Config(strategy='fsdp', gpus=2, tp=1),
                Config(strategy='fsdp', gpus=1, tp=1, lora_rank=16)):
            with self.subTest(strategy=cfg.trainer.strategy, gpus=cfg.trainer.placement.policy_num_gpus_per_node), \
                 patch.object(skyrl, 'read', return_value=_VALID_QWEN3_CONFIG):
                skyrl._admit_recipe(cfg)

        llama_cfg = json.dumps({
            'model_type': 'llama',
            'architectures': ['LlamaForCausalLM'],
            'attention_dropout': 0.0,
        }).encode('utf-8')
        with patch.object(skyrl, 'read', return_value=llama_cfg):
            skyrl._admit_recipe(Config(strategy='fsdp', gpus=1, tp=1))

        for mutate in (
                lambda c: setattr(c.trainer, 'strategy', 'deepspeed'),
                lambda c: setattr(c.trainer, 'resume_mode', 'latest'),
                lambda c: setattr(c.trainer.placement, 'policy_num_gpus_per_node', 1),
                lambda c: setattr(c.trainer.policy.megatron_config, 'pipeline_model_parallel_size', 2),
                lambda c: setattr(c.trainer.policy.model.lora, 'rank', -1),
                lambda c: (setattr(c.trainer.policy.model.lora, 'rank', 8),
                           setattr(c.trainer.policy.model.lora, 'dropout', 0.1))):
            cfg = Config()
            mutate(cfg)
            with self.subTest(mutate=mutate), patch.object(skyrl, 'read') as reader, self.assertRaises(Refusal):
                skyrl._admit_recipe(cfg)
            reader.assert_not_called()

        # policy_input_projection refuses fsdp and LoRA.
        for bad_cfg in (Config(strategy='fsdp', gpus=2, tp=1), Config(strategy='megatron', gpus=2, tp=2, lora_rank=8)):
            with patch.object(skyrl, 'read') as reader, self.assertRaisesRegex(Refusal, 'skyrl_recipe_unsupported'):
                skyrl._admit_recipe(bad_cfg, {'composition': 'policy_input_projection'})
            reader.assert_not_called()

        # rp / we refuse when use_kl_loss or use_entropy_loss is enabled.
        for plan in ({'zero_advantage_row_packing': True}, {'witness_elision': True}):
            cfg = Config(strategy='fsdp', gpus=1, tp=1, use_kl_loss=True)
            with patch.object(skyrl, 'read') as reader, self.assertRaisesRegex(
                    Refusal, 'skyrl_kl_or_entropy_blocks_elision'):
                skyrl._admit_recipe(cfg, plan)
            reader.assert_not_called()
            cfg2 = Config(strategy='megatron', gpus=2, tp=2, use_kl_loss=False)
            cfg2.trainer.algorithm.use_entropy_loss = True
            with patch.object(skyrl, 'read') as reader, self.assertRaisesRegex(
                    Refusal, 'skyrl_kl_or_entropy_blocks_elision'):
                skyrl._admit_recipe(cfg2, plan)
            reader.assert_not_called()

        # rescore_fusion refuses use_kl_in_reward, off_policy_correction, unsupported loss type.
        for mutate in (
                lambda c: setattr(c.trainer.algorithm, 'use_kl_in_reward', True),
                lambda c: setattr(c.trainer.algorithm, 'policy_loss_type', 'gspo'),
                lambda c: setattr(c.trainer.algorithm.off_policy_correction, 'tis_ratio_type', 'token'),
                lambda c: setattr(c.trainer, 'update_epochs_per_batch', 2)):
            cfg = Config(strategy='megatron', gpus=2, tp=2, use_kl_loss=False)
            mutate(cfg)
            with patch.object(skyrl, 'read') as reader, self.assertRaisesRegex(Refusal, 'skyrl_recipe_unsupported'):
                skyrl._admit_recipe(cfg, {'rescore_fusion': True})
            reader.assert_not_called()

        for bad_model_bytes in (
                b'unknown model',
                json.dumps({'model_type': 'qwen3', 'architectures': ['Qwen3ForCausalLM'], 'num_experts': 8}).encode(),
                json.dumps({'model_type': 'qwen3', 'architectures': ['Qwen3ForCausalLM'], 'auto_map': {'a': 'b'}}).encode(),
                json.dumps({'model_type': 'qwen3', 'architectures': ['Qwen3ForCausalLM'], 'attention_dropout': 0.1}).encode()):
            with patch.object(skyrl, 'read', return_value=bad_model_bytes), self.assertRaisesRegex(
                    Refusal, 'skyrl_model_config_unsupported'):
                skyrl._admit_recipe(Config())

    def test_loaded_method_and_source_guards(self):
        body = b'class X:\n    def update(self): return 123\n'
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'm.py'
            path.write_bytes(body)
            module = ModuleType('m')
            module.__file__ = str(path)
            exec(compile(body, str(path), 'exec', dont_inherit=True), vars(module))
            expected = skyrl.digest(body)
            skyrl._verify_module(module, expected, ('X.update',))
            module.X.update = lambda self: 123
            with self.assertRaisesRegex(Refusal, 'skyrl_loaded_method_mismatch'):
                skyrl._verify_module(module, expected, ('X.update',))
            path.write_text('pass')
            with self.assertRaisesRegex(Refusal, 'skyrl_source_mismatch'):
                skyrl._verify_module(module, expected)

    def test_public_baseline_observes_real_decorator_and_cleans_up(self):
        original_run = Experiment.run
        for strategy, gpus, tp in (('megatron', 2, 2), ('fsdp', 1, 1), ('fsdp', 2, 1)):
            cfg = Config(strategy=strategy, gpus=gpus, tp=tp)
            with self.subTest(strategy=strategy, gpus=gpus), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / 'sdk'
                decorators = (Experiment, Trainer, Config, object)
                with patch.object(skyrl, '_coordinator_types', return_value=decorators), \
                     patch.object(skyrl, '_admit_recipe'):
                    @akavion.optimize(strategy='local/baseline@1', adapter='skyrl', run_dir=path)
                    def train(config):
                        exp = Experiment(config)
                        exp.run()
                        return exp

                    exp = train(cfg)
                self.assertIs(Experiment.run, original_run)
                self.assertNotIn('_setup_trainer', vars(exp))
                self.assertEqual(exp.trainer._callback_handler.callbacks, [])
                report = json.loads((path / 'cpp-run.json').read_text())
                self.assertEqual((report['status'], report['completed_steps']), ('complete', 2))
                self.assertEqual(report['skyrl']['backend'], strategy)
                self.assertEqual(report['skyrl']['world_size'], gpus)
                self.assertEqual(report['telemetry']['framework'], 'skyrl_grpo')
                self.assertNotIn('private', json.dumps(report))

    def test_swallowed_duplicate_cannot_become_success(self):
        original = Experiment.run
        with tempfile.TemporaryDirectory() as temp, patch.object(skyrl, '_coordinator_types',
                return_value=(Experiment, Trainer, Config, object)), patch.object(skyrl, '_admit_recipe'):
            path = Path(temp) / 'sdk'
            @akavion.optimize(strategy='local/baseline@1', adapter='skyrl', run_dir=path)
            def train(cfg):
                exp = Experiment(cfg)
                exp.run()
                try:
                    exp.run()
                except Refusal:
                    pass

            with self.assertRaisesRegex(Refusal, 'skyrl_experiment_owner'):
                train(Config())
            self.assertIs(Experiment.run, original)
            self.assertEqual(json.loads((path / 'cpp-run.json').read_text())['status'], 'failed')

    def test_reference_path_checked_only_when_skyrl_builds_reference(self):
        cfg = Config()
        algorithm = cfg.trainer.algorithm
        cfg.trainer.ref.model.path = '/different/model'
        for use_loss, use_reward in ((True, False), (False, True)):
            algorithm.use_kl_loss, algorithm.use_kl_in_reward = use_loss, use_reward
            with self.assertRaisesRegex(Refusal, 'skyrl_reference_model_unsupported'):
                skyrl._admit_recipe(cfg)
        for use_loss, ref_path in ((False, '/different/model'), (True, '/model')):
            algorithm.use_kl_loss, algorithm.use_kl_in_reward = use_loss, False
            cfg.trainer.ref.model.path = ref_path
            with patch.object(skyrl, 'read', return_value=b'unknown model'), self.assertRaisesRegex(
                    Refusal, 'skyrl_model_config_unsupported'):
                skyrl._admit_recipe(cfg)

    def test_missing_transformers_reports_framework_unavailable(self):
        cfg = Config()
        cfg.trainer.policy.model.path = cfg.trainer.ref.model.path = 'Qwen/Qwen3-0.6B'
        with patch.dict(sys.modules, {'transformers.utils.hub': None}), self.assertRaisesRegex(
                Refusal, '^UNSUPPORTED:skyrl_framework_unavailable$'):
            skyrl._admit_recipe(cfg)

    def test_missing_framework_and_custom_experiment_diagnostics(self):
        with patch.dict(sys.modules, {'torch': None}), self.assertRaisesRegex(Refusal, 'skyrl_framework_unavailable'):
            skyrl._coordinator_types()

        class Custom(Experiment):
            pass

        class CustomRun(Experiment):
            def run(self):
                return

        for cls, reason in ((Custom, 'skyrl_custom_experiment_unsupported'),
                            (CustomRun, 'skyrl_entrypoint_requires_base_experiment_run')):
            with tempfile.TemporaryDirectory() as temp, patch.object(skyrl, '_coordinator_types',
                    return_value=(Experiment, Trainer, Config, object)), patch.object(skyrl, '_admit_recipe'):
                @akavion.optimize(strategy='local/baseline@1', adapter='skyrl', run_dir=Path(temp) / 'sdk')
                def train(cfg):
                    cls(cfg).run()
                with self.assertRaisesRegex(Refusal, reason):
                    train(Config())

    def test_public_projection_and_failures_release_all_hooks(self):
        from akavion import _skyrl_megatron
        original_run = Experiment.run
        for stages, fail_step, reason in ((1, None, None), (0, None, 'skyrl_projection_unused'),
                                          (2, None, 'skyrl_projection_unused'), (1, 2, 'customer exception')):
            with (self.subTest(stages=stages, fail_step=fail_step), tempfile.TemporaryDirectory() as temp,
                  patch.object(skyrl, '_coordinator_types', return_value=(Experiment, Trainer, Config, object)),
                  patch.object(skyrl, '_admit_recipe'), patch.object(_skyrl_megatron, '_admit_dispatch'),
                  patch.object(_skyrl_megatron, 'project_policy_batch',
                               side_effect=lambda data: {'advantages': data['advantages']})):
                path = Path(temp) / 'sdk'
                cfg = Config()
                cfg.stages_per_step, cfg.fail_at_step = stages, fail_step
                exp = Experiment(cfg)

                @akavion.optimize(strategy='local/policy-input-projection@1', adapter='skyrl', run_dir=path)
                def train(config):
                    exp.run()

                if reason is None:
                    train(cfg)
                else:
                    with self.assertRaisesRegex(RuntimeError if fail_step else Refusal, reason):
                        train(cfg)
                report = json.loads((path / 'cpp-run.json').read_text())
                self.assertEqual(report['status'], 'failed' if reason else 'complete')
                self.assertEqual(report['skyrl']['completed_steps'], 1 if fail_step else 2)
                self.assertEqual(report['skyrl']['counters'], {
                    'policy_batches_projected': 2 * stages, 'return_elements_omitted': 12 * stages})
                self.assertNotIn('private content', json.dumps(report))
                self.assertIs(Experiment.run, original_run)
                self.assertNotIn('_setup_trainer', vars(exp))
                self.assertEqual(exp.trainer._callback_handler.callbacks, [])
                self.assertNotIn('stage_data', vars(exp.trainer.dispatch))
                self.assertEqual(len(exp.trainer.dispatch.staged), 2 * stages)
                self.assertTrue(all(set(batch) == {'advantages'} for batch in exp.trainer.dispatch.staged))

    def test_worker_admission_refusal_preserves_wrapped_error_and_has_no_counters(self):
        from akavion import _skyrl_megatron
        refusal = Refusal('UNSUPPORTED', 'skyrl_projection_worker_stack')

        def failing_probe(trainer):
            raise RuntimeError('remote worker failed') from refusal

        cfg = Config()
        exp = Experiment(cfg)
        original_run = Experiment.run
        with (tempfile.TemporaryDirectory() as temp,
              patch.object(skyrl, '_coordinator_types', return_value=(Experiment, Trainer, Config, object)),
              patch.object(skyrl, '_admit_recipe'), patch.object(_skyrl_megatron, '_admit_dispatch', failing_probe)):
            path = Path(temp) / 'sdk'

            @akavion.optimize(strategy='local/policy-input-projection@1', adapter='skyrl', run_dir=path)
            def train(config):
                try:
                    exp.run()
                except RuntimeError:
                    pass

            with self.assertRaisesRegex(RuntimeError, 'remote worker failed') as failed:
                train(cfg)
            self.assertIs(failed.exception.__cause__, refusal)
            record = json.loads((path / 'cpp-run.json').read_text())
            self.assertEqual(record['status'], 'failed')
            self.assertNotIn('skyrl', record)
            self.assertIs(Experiment.run, original_run)
            self.assertNotIn('_setup_trainer', vars(exp))
            self.assertNotIn('stage_data', vars(exp.trainer.dispatch))
            self.assertEqual(exp.trainer._callback_handler.callbacks, [])

    def test_incompatible_selector_fails_before_entrypoint(self):
        for selector, adapter in (('local/policy-input-projection@1', 'trl'),
                                  ('local/policy-input-projection@1', 'verl')):
            with self.subTest(adapter=adapter), self.assertRaisesRegex(Refusal, 'local_strategy_adapter_unsupported'):
                akavion.optimize(strategy=selector, adapter=adapter)

        # policy-input-projection on skyrl + fsdp refuses at recipe admission.
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(skyrl, '_coordinator_types', return_value=(Experiment, Trainer, Config, object)), \
             patch.object(skyrl, 'read', return_value=_VALID_QWEN3_CONFIG):
            @akavion.optimize(strategy='local/policy-input-projection@1', adapter='skyrl',
                              run_dir=Path(temp) / 'sdk')
            def train_fsdp(cfg):
                Experiment(cfg).run()

            with self.assertRaisesRegex(Refusal, 'skyrl_recipe_unsupported'):
                train_fsdp(Config(strategy='fsdp', gpus=2, tp=1))

        # local/composed-exact@1 and V4 JSON configs (B, C, D, E) decorate cleanly on skyrl.
        for selector in (
                'local/composed-exact@1',
                _v4_selector(False, False, False, False),
                _v4_selector(True, True, False, False),
                _v4_selector(False, False, True, True),
                _v4_selector(True, True, True, True)):
            with self.subTest(selector=selector):
                decorated = akavion.optimize(strategy=selector, adapter='skyrl')(lambda cfg: None)
                self.assertTrue(callable(decorated))


class ScheduleTests(unittest.TestCase):
    def _run_arm(self, selector, *, strategy, gpus=2, tp=2, step_batches=None,
                 lora_rank=0, weight_decay=0.0, momentum=0.0, fail_at_step=None):
        if step_batches is None:
            # Step 1: all-zero batch (4 rows); Step 2: mixed microbatches ([1, 0], [0, 0]).
            step_batches = [_make_batch([0.0, 0.0, 0.0, 0.0]), _make_batch([1.0, 0.0, 0.0, 0.0])]
        cfg = Config(strategy=strategy, gpus=gpus, tp=tp, use_kl_loss=False,
                     lora_rank=lora_rank, weight_decay=weight_decay,
                     micro_bsz=2, train_bsz=len(step_batches[0]))
        exp = ScheduleExperiment(cfg, step_batches, weight_decay=weight_decay,
                                 momentum=momentum, fail_at_step=fail_at_step)
        original_run = ScheduleExperiment.run
        with (tempfile.TemporaryDirectory() as temp,
              patch.dict(sys.modules, _fake_skyrl_modules()),
              patch.object(skyrl, '_coordinator_types',
                           return_value=(ScheduleExperiment, ScheduleTrainer, Config, object)),
              patch.object(skyrl, 'read', return_value=_VALID_QWEN3_CONFIG),
              patch.object(_skyrl_schedule, '_admit_schedule')):
            path = Path(temp) / 'sdk'

            @akavion.optimize(strategy=selector, adapter='skyrl', run_dir=path)
            def train(config):
                exp.run()
                return exp

            error = None
            try:
                train(cfg)
            except BaseException as exc:
                error = exc
            report = json.loads((path / 'cpp-run.json').read_text())

        # Assert complete hook restoration on BOTH normal exit and exception.
        self.assertIs(ScheduleExperiment.run, original_run)
        self.assertNotIn('_setup_trainer', vars(exp))
        trainer = exp.trainer
        self.assertEqual(trainer._callback_handler.callbacks, [])
        for attr in ('_skip_policy_forward', 'fwd_logprobs_values_reward',
                     '_execute_training_step', 'train_critic_and_policy'):
            self.assertNotIn(attr, vars(trainer))
        for attr in ('empty_cache', 'save_weights_for_sampler', 'optim_step'):
            self.assertNotIn(attr, vars(trainer.dispatch))
        self.assertNotIn('sleep', vars(trainer.inference_engine_client))
        for info in trainer.policy_model.actor_infos:
            actor = info.handle.actor
            self.assertFalse(hasattr(actor, '_akavion_orig_policy_loss_fn'))
            self.assertFalse(hasattr(actor, '_akavion_orig_model_policy_loss_fn'))
        return exp, report, error

    def test_v4_arms_b_c_d_e_on_megatron_and_fsdp(self):
        configs = [
            ('megatron', 2, 2),  # DP=1, TP=2
            ('fsdp', 1, 1),      # DP=1
            ('fsdp', 2, 1),      # DP=2
        ]
        for strategy, gpus, tp in configs:
            with self.subTest(strategy=strategy, gpus=gpus, tp=tp):
                # --- Arm B: [0, 0, 0, 0] baseline ---
                exp_b, rep_b, err_b = self._run_arm(_v4_selector(False, False, False, False),
                                                    strategy=strategy, gpus=gpus, tp=tp)
                self.assertIsNone(err_b)
                self.assertEqual(rep_b['status'], 'complete')
                self.assertEqual(rep_b['skyrl']['backend'], strategy)
                self.assertEqual(rep_b['skyrl']['counters'], {})
                self.assertEqual(exp_b.trainer.policy_forward_runs, 2)
                self.assertEqual(exp_b.trainer.dispatch.broadcasts, 3)
                self.assertEqual(exp_b.trainer.inference_engine_client.sleep_levels, [2, 2])

                # --- Arm C: [1, 1, 0, 0] rescore_fusion + row_packing (witness forward kept) ---
                exp_c, rep_c, err_c = self._run_arm(_v4_selector(True, True, False, False),
                                                    strategy=strategy, gpus=gpus, tp=tp)
                self.assertIsNone(err_c)
                self.assertEqual(rep_c['status'], 'complete')
                cc = rep_c['skyrl']['counters']
                self.assertEqual(cc['rescore_forwards_elided'], 2)
                self.assertEqual(cc['empty_cache_rpcs_elided'], 2)
                self.assertEqual(cc['policy_batches_projected'], 2)
                self.assertEqual(cc['all_zero_windows'], 1)
                self.assertEqual(cc['gradient_rows'], 1)
                self.assertEqual(cc['witness_rows'], 7)
                self.assertEqual(cc['witness_forwards'], 2)
                self.assertEqual(cc['elided_witness_rows'], 0)
                self.assertEqual(cc['probe_windows'], 2)
                self.assertEqual(cc['initial_syncs_elided'], 0)
                self.assertEqual(cc['stationary_sync_skips'], 0)
                self.assertEqual(exp_c.trainer.policy_forward_runs, 0)
                self.assertEqual(exp_c.trainer.dispatch.broadcasts, 3)

                # --- Arm D: [0, 0, 1, 1] witness_elision (unpacked) + fast_weight_sync ---
                # Use 8 rows (4 per DP rank when DP=2, micro_bsz=2 -> 2 slots per rank).
                # Step 1: all-zero (8 zero rows); Step 2: slot 0 mixed ([1,0],[0,0]), slot 1 all-zero ([0,0],[0,0]).
                step_batches_d = [
                    _make_batch([0.0] * 8),
                    _make_batch([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                ]
                exp_d, rep_d, err_d = self._run_arm(_v4_selector(False, False, True, True),
                                                    strategy=strategy, gpus=gpus, tp=tp,
                                                    step_batches=step_batches_d)
                self.assertIsNone(err_d)
                self.assertEqual(rep_d['status'], 'complete')
                cd = rep_d['skyrl']['counters']
                self.assertEqual(cd['rescore_forwards_elided'], 0)
                self.assertEqual(cd['empty_cache_rpcs_elided'], 2)  # from train_critic_and_policy
                self.assertEqual(cd['all_zero_windows'], 1)
                self.assertEqual(cd['witness_forwards'], 0)
                self.assertEqual(cd['elided_witness_rows'], cd['witness_rows'])
                self.assertGreater(cd['elided_witness_rows'], 0)
                self.assertEqual(cd['probe_windows'], 2)
                self.assertEqual(cd['initial_syncs_elided'], 1)
                self.assertEqual(cd['stationary_sync_skips'], 0)
                self.assertEqual(cd['mutated_syncs'], 2)
                self.assertEqual(exp_d.trainer.policy_forward_runs, 2)
                self.assertEqual(exp_d.trainer.dispatch.broadcasts, 2)
                self.assertEqual(exp_d.trainer.inference_engine_client.weight_version, 2)
                self.assertEqual(exp_d.trainer.inference_engine_client.sleep_levels, [2, 2])
                if strategy == 'fsdp' and gpus == 2:
                    # DP=2, per_dp=4, mbs=2 -> slot 0 has row 0 active (kept on both ranks = 4 rows), slot 1 all-zero (4 dropped).
                    self.assertEqual(cd['gradient_rows'], 4)
                    self.assertEqual(cd['elided_witness_rows'], 8 + 4)
                else:
                    # DP=1, mbs=2 -> slot 0 [1,0] kept (2 rows), slots 1..3 dropped (6 rows).
                    self.assertEqual(cd['gradient_rows'], 2)
                    self.assertEqual(cd['elided_witness_rows'], 8 + 6)

                # --- Arm E: [1, 1, 1, 1] all four toggles ---
                exp_e, rep_e, err_e = self._run_arm(_v4_selector(True, True, True, True),
                                                    strategy=strategy, gpus=gpus, tp=tp)
                self.assertIsNone(err_e)
                self.assertEqual(rep_e['status'], 'complete')
                ce = rep_e['skyrl']['counters']
                self.assertEqual(ce['rescore_forwards_elided'], 2)
                self.assertEqual(ce['empty_cache_rpcs_elided'], 4)  # 2 fwd + 2 post-train
                self.assertEqual(ce['all_zero_windows'], 1)
                self.assertEqual(ce['gradient_rows'], 1)
                self.assertEqual(ce['witness_rows'], 7)
                self.assertEqual(ce['elided_witness_rows'], 7)
                self.assertEqual(ce['witness_forwards'], 0)
                self.assertEqual(ce['probe_windows'], 2)
                self.assertEqual(ce['initial_syncs_elided'], 1)
                self.assertEqual(ce['stationary_sync_skips'], 0)
                self.assertEqual(ce['mutated_syncs'], 2)
                self.assertEqual(exp_e.trainer.policy_forward_runs, 0)
                self.assertEqual(exp_e.trainer.dispatch.broadcasts, 2)
                self.assertEqual(exp_e.trainer.inference_engine_client.weight_version, 2)
                self.assertEqual(exp_e.trainer.inference_engine_client.sleep_levels, [2, 2])
                self.assertEqual(exp_e.trainer.dispatch.empty_cache_calls, 0)

    def test_weight_decay_and_momentum_force_optim_step_and_sync_on_all_zero_step(self):
        batches = [_make_batch([0.0, 0.0, 0.0, 0.0])]
        for strategy, gpus, tp in (('megatron', 2, 2), ('fsdp', 1, 1)):
            for wd, mom, expect_stationary in ((0.0, 0.0, True), (1e-2, 0.0, False), (0.0, 0.5, False)):
                with self.subTest(strategy=strategy, wd=wd, mom=mom):
                    exp, rep, err = self._run_arm(
                        _v4_selector(True, True, True, True),
                        strategy=strategy, gpus=gpus, tp=tp,
                        step_batches=batches, lora_rank=16, weight_decay=wd, momentum=mom,
                    )
                    self.assertIsNone(err)
                    self.assertEqual(rep['status'], 'complete')
                    c = rep['skyrl']['counters']
                    self.assertEqual(c['all_zero_windows'], 1)
                    self.assertTrue(c['witness_metrics_surrogate'])
                    actor = exp.trainer.policy_model.actor_infos[0].handle.actor
                    # P1-2: optim_step always runs on all-zero windows so AdamW step & scheduler match Baseline.
                    self.assertEqual(exp.trainer.dispatch.optim_steps, 1)
                    self.assertEqual(actor.scheduler_steps, [(1,)] if strategy == 'megatron' else [()])
                    if expect_stationary:
                        self.assertEqual(exp.trainer.inference_engine_client.sleep_levels, [1])
                        self.assertEqual(c['stationary_sync_skips'], 1)
                        self.assertEqual(c['mutated_syncs'], 0)
                        self.assertEqual(exp.trainer.dispatch.broadcasts, 0)
                    else:
                        self.assertEqual(exp.trainer.inference_engine_client.sleep_levels, [1])
                        self.assertEqual(c['stationary_sync_skips'], 0)
                        self.assertEqual(c['mutated_syncs'], 1)
                        self.assertEqual(exp.trainer.dispatch.broadcasts, 1)
                        if strategy == 'fsdp':
                            self.assertIsNotNone(actor.param.grad)
                            self.assertEqual(actor.param.grad.tolist(), [0.0, 0.0])
                        else:
                            self.assertGreaterEqual(actor.zero_grad_buffer_calls, 1)

    def test_full_ft_avoids_speculative_hashing_and_preloads_gpu_on_late_nonprobe_windows(self):
        # 10 steps: steps 1..8 trigger _PROBE_FIRST=8 probes; step 9 is a mixed non-probe window
        # where both rescore_fusion and witness_elision elide forwards; step 10 is all-zero.
        batches = [_make_batch([1.0, 0.0, 0.0, 0.0]) for _ in range(9)] + [_make_batch([0.0, 0.0, 0.0, 0.0])]
        for strategy, gpus, tp in (('megatron', 2, 2), ('fsdp', 2, 1)):
            with self.subTest(strategy=strategy):
                cfg = Config(strategy=strategy, gpus=gpus, tp=tp, use_kl_loss=False,
                             lora_rank=0, weight_decay=0.0, micro_bsz=2, train_bsz=4)
                tr = ScheduleTrainer(cfg, batches)
                digest_calls = []
                residency_during_step_checks = []
                orig_digest = _skyrl_schedule._worker_digest_and_finite
                orig_finite = _skyrl_schedule._worker_check_params_finite
                orig_zero_inspect = _skyrl_schedule._worker_zero_step_inspect

                def tracked_digest(actor):
                    digest_calls.append(tr.global_step)
                    return orig_digest(actor)

                def tracked_finite(actor):
                    if tr.global_step >= 1:
                        residency_during_step_checks.append(
                            (tr.global_step, 'finite', tr.dispatch._gpu_state['policy'].model_on_gpu,
                             tr.inference_engine_client.sleeping)
                        )
                    return orig_finite(actor)

                def tracked_zero_inspect(actor):
                    residency_during_step_checks.append(
                        (tr.global_step, 'zero_inspect', tr.dispatch._gpu_state['policy'].model_on_gpu,
                         tr.inference_engine_client.sleeping)
                    )
                    return orig_zero_inspect(actor)

                plan = {
                    'composition': 'configured_schedule',
                    'rescore_fusion': True,
                    'zero_advantage_row_packing': True,
                    'witness_elision': True,
                    'fast_weight_sync': True,
                }
                with (patch.object(_skyrl_schedule, '_admit_schedule', return_value=None),
                      patch.object(_skyrl_schedule, '_worker_digest_and_finite', side_effect=tracked_digest),
                      patch.object(_skyrl_schedule, '_worker_check_params_finite', side_effect=tracked_finite),
                      patch.object(_skyrl_schedule, '_worker_zero_step_inspect', side_effect=tracked_zero_inspect),
                      patch.dict(sys.modules, _fake_skyrl_modules())):
                    with _skyrl_schedule.configured_schedule(tr, plan) as counts:
                        tr.add_callback(SimpleNamespace(
                            on_train_start=lambda *_a: None,
                            on_log=lambda *_a: None,
                            on_train_end=lambda *_a: None,
                        ))
                        tr.train()

                self.assertEqual(digest_calls, [], 'Full-FT must never run speculative parameter SHA-256 digests')
                self.assertEqual(tr.inference_engine_client.sleep_levels, [2] * 10)
                self.assertEqual(counts['probe_windows'], 8)
                self.assertEqual(counts['all_zero_windows'], 1)
                self.assertEqual(counts['initial_syncs_elided'], 1)
                self.assertEqual(counts['stationary_sync_skips'], 0)
                self.assertEqual(counts['mutated_syncs'], 10)
                # Every step>=1 finiteness / zero-inspect check (including non-probe step 9 and all-zero step 10)
                # must see policy weights preloaded on GPU rather than scanning offloaded CPU buffers.
                self.assertTrue(any(step == 9 and kind == 'finite' for step, kind, *_ in residency_during_step_checks))
                self.assertTrue(any(step == 10 and kind == 'zero_inspect' for step, kind, *_ in residency_during_step_checks))
                for step, kind, on_gpu, engine_sleeping in residency_during_step_checks:
                    self.assertTrue(on_gpu, f'Expected GPU residency during {kind} at step {step}')
                    self.assertTrue(engine_sleeping, f'Expected vLLM sleeping when policy on GPU at step {step}')

    def test_step_zero_sync_not_elided_if_engine_already_sleeping_and_probe_checks_grads(self):
        # P1-5: if vLLM client is sleeping at step 0, do not elide initial sync.
        cfg = Config(strategy='megatron', gpus=2, tp=2, use_kl_loss=False)
        batches = [_make_batch([1.0, -1.0, 0.0, 0.0])]
        tr = ScheduleTrainer(cfg, batches)
        tr.inference_engine_client.sleeping = True
        plan = {
            'composition': 'configured_schedule',
            'rescore_fusion': True,
            'zero_advantage_row_packing': True,
            'witness_elision': True,
            'fast_weight_sync': True,
        }
        with patch.object(_skyrl_schedule, '_admit_schedule', return_value=None), \
             patch.dict(sys.modules, _fake_skyrl_modules()):
            with _skyrl_schedule.configured_schedule(tr, plan) as counts:
                asyncio.run(tr.dispatch.save_weights_for_sampler())
                self.assertEqual(counts['initial_syncs_elided'], 0)
                self.assertEqual(counts['mutated_syncs'], 1)
                self.assertEqual(tr.dispatch.broadcasts, 1)

        # P2-1: nonzero gradient during probe fails with skyrl_probe_failed.
        tr_probe = ScheduleTrainer(cfg, batches)
        tr_probe.dispatch.probe_corrupt_grad = 0.25
        with patch.object(_skyrl_schedule, '_admit_schedule', return_value=None), \
             patch.dict(sys.modules, _fake_skyrl_modules()):
            with _skyrl_schedule.configured_schedule(tr_probe, plan) as counts:
                with self.assertRaisesRegex(Refusal, 'skyrl_probe_failed'):
                    tr_probe.train_critic_and_policy(batches[0])
                self.assertEqual(counts['probe_failures'], 1)

    def test_exception_mid_training_restores_all_coordinator_and_worker_hooks(self):
        for strategy, gpus, tp in (('megatron', 2, 2), ('fsdp', 2, 1)):
            with self.subTest(strategy=strategy):
                _, rep, err = self._run_arm(
                    _v4_selector(True, True, True, True),
                    strategy=strategy, gpus=gpus, tp=tp,
                    fail_at_step=2,
                )
                self.assertIsInstance(err, RuntimeError)
                self.assertIn('customer exception', str(err))
                self.assertEqual(rep['status'], 'failed')
                self.assertEqual(rep['skyrl']['completed_steps'], 1)
                self.assertEqual(rep['skyrl']['counters']['rescore_forwards_elided'], 2)

    def test_unpacked_elision_planner_dp1_and_dp2(self):
        # DP=1, mbs=2: slot 0 [F, T] kept, slot 1 [T, T] dropped, slot 2 [T, F] kept.
        active, zero = _skyrl_schedule._plan_unpacked_elision([False, True, True, True, True, False], 1, 2)
        self.assertEqual(active, [0, 1, 4, 5])
        self.assertEqual(zero, [2, 3])

        # DP=2, 8 rows -> rank 0: [0,1],[2,3]; rank 1: [4,5],[6,7].
        # Slot 0: rank 0 [T,T], rank 1 [T,T] -> dropped!
        # Slot 1: rank 0 [T,F], rank 1 [T,T] -> kept on both ranks ([2,3] + [6,7]).
        is_zero = [True, True, True, False, True, True, True, True]
        active2, zero2 = _skyrl_schedule._plan_unpacked_elision(is_zero, 2, 2)
        self.assertEqual(active2, [2, 3, 6, 7])
        self.assertEqual(zero2, [0, 1, 4, 5])

    def test_worker_fused_loss_detaches_log_probs_and_restores_cleanly(self):
        for strategy in ('megatron', 'fsdp'):
            with self.subTest(strategy=strategy):
                actor = FakeWorkerActor(strategy)
                orig_actor_fn = actor.policy_loss_fn
                orig_model_fn = actor.model.policy_loss_fn if strategy == 'megatron' else None
                _skyrl_schedule._worker_install_rescore_fusion(actor)
                self.assertIsNot(actor.policy_loss_fn, orig_actor_fn)
                lp = FakeTensor([[-0.4, -0.6]], requires_grad=True)
                adv = FakeTensor([[1.0, 0.5]])
                mask = FakeTensor([[1.0, 1.0]])
                fn = actor.model.policy_loss_fn if strategy == 'megatron' else actor.policy_loss_fn
                loss, _ = fn(lp, None, adv, config=None, loss_mask=mask)
                self.assertAlmostEqual(loss, -1.5)
                self.assertEqual(actor.loss_calls, [(True, (1, 2))])
                _skyrl_schedule._worker_restore_rescore_fusion(actor)
                self.assertIs(actor.policy_loss_fn, orig_actor_fn)
                if strategy == 'megatron':
                    self.assertIs(actor.model.policy_loss_fn, orig_model_fn)

    def test_unwrap_registered_policy_loss_verifies_decorator_chain(self):
        from functools import wraps

        def register_policy_loss(name):
            def decorator(func):
                @wraps(func)
                def wrapper(*args, **kwargs):
                    return func(*args, **kwargs)
                return wrapper
            return decorator

        def raw_loss(lp, old_lp, adv):
            return 0.0, {}

        wrapped = register_policy_loss('regular')(register_policy_loss('dual_clip')(raw_loss))
        fake_mod = SimpleNamespace(register_policy_loss=register_policy_loss, ppo_policy_loss=wrapped)
        self.assertIs(_skyrl_schedule._unwrap_registered_policy_loss(fake_mod), raw_loss)

        def foreign_decorator(func):
            @wraps(func)
            def sneaky(*args, **kwargs):
                return func(*args, **kwargs)
            return sneaky

        tampered = SimpleNamespace(
            register_policy_loss=register_policy_loss,
            ppo_policy_loss=foreign_decorator(raw_loss),
        )
        with self.assertRaisesRegex(Refusal, '^UNSUPPORTED:skyrl_loaded_method_mismatch$'):
            _skyrl_schedule._unwrap_registered_policy_loss(tampered)

    def test_offloaded_megatron_ddp_buffers_skip_zero_gpu_storage_and_read_cpu_data(self):
        class ZeroStorageParam:
            requires_grad = True
            grad = None
            main_grad = None
            def detach(self): return self
            def numel(self): return 4
            def untyped_storage(self): return SimpleNamespace(size=lambda: 0)
            def __iter__(self): raise RuntimeError('must not read zero-sized GPU storage')

        cpu_buf = FakeTensor([1.5, -2.5, 3.0, 0.0])
        chunk = SimpleNamespace(
            parameters=lambda: [ZeroStorageParam()],
            buffers=[SimpleNamespace(param_data_cpu=cpu_buf)],
            expert_parallel_buffers=[],
        )
        actor = SimpleNamespace(
            cfg=SimpleNamespace(strategy='megatron'),
            actor_module=[chunk],
        )
        with patch.dict(sys.modules, _fake_skyrl_modules()):
            self.assertTrue(_skyrl_schedule._worker_check_params_finite(actor))
            ok, digest = _skyrl_schedule._worker_digest_and_finite(actor)
            self.assertTrue(ok)
            self.assertEqual(len(digest), 64)

            bad_chunk = SimpleNamespace(
                parameters=lambda: [ZeroStorageParam()],
                buffers=[SimpleNamespace(param_data_cpu=FakeTensor([1.0, float('nan')]))],
                expert_parallel_buffers=[],
            )
            bad_actor = SimpleNamespace(
                cfg=SimpleNamespace(strategy='megatron'),
                actor_module=[bad_chunk],
            )
            self.assertFalse(_skyrl_schedule._worker_check_params_finite(bad_actor))
            ok_bad, _ = _skyrl_schedule._worker_digest_and_finite(bad_actor)
            self.assertFalse(ok_bad)


if __name__ == '__main__':
    unittest.main()
