"""Slime coordinator and 4-toggle worker schedule contract tests using pure-stdlib test doubles.

Admission, worker schedule and coordinator tests drive the real ``akavion.slime``
and ``akavion._slime_schedule`` code against fake torch/ray/Slime modules.
Tests through the public decorator need the installed C++ SDK wheel and are
skipped (reported) when ``akavion_runtime._native`` is unavailable.
"""
import argparse
import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import akavion
from akavion import ACTIVE, _miles_slime_common, _slime_schedule, slime
from akavion_runtime.status import Refusal


def _native_available():
    try:
        from akavion_runtime import native
        native.module()
        return True
    except Exception:
        return False


NATIVE = _native_available()
ACTOR_MOD = 'slime.backends.megatron_utils.actor'


# ---------------------------------------------------------------------------
# Fake torch (1-D float tensors only)
# ---------------------------------------------------------------------------

class T:
    def __init__(self, data):
        self._d = [float(x) for x in data]

    def numel(self):
        return len(self._d)

    @property
    def shape(self):
        return (len(self._d),)

    def __len__(self):
        return len(self._d)

    def tolist(self):
        return list(self._d)

    def item(self):
        return self._d[0]

    def detach(self):
        return T(self._d)

    contiguous = cpu = clone = detach

    def all(self):
        return T([1.0 if all(self._d) else 0.0])

    def any(self):
        return T([1.0 if any(self._d) else 0.0])

    def mean(self):
        return T([sum(self._d) / len(self._d)])

    def _op(self, other, fn):
        values = other._d if isinstance(other, T) else [other] * len(self._d)
        return T([1.0 if fn(a, b) else 0.0 for a, b in zip(self._d, values, strict=True)])

    def __eq__(self, other):
        return self._op(other, lambda a, b: a == b)

    def __ne__(self, other):
        return self._op(other, lambda a, b: a != b)

    def __or__(self, other):
        return self._op(other, lambda a, b: bool(a) or bool(b))

    __hash__ = object.__hash__

    def __getitem__(self, key):
        if isinstance(key, slice):
            return T(self._d[key])
        if isinstance(key, list):
            return T([self._d[i] for i in key])
        return self._d[key]

    def tobytes(self):
        return struct.pack(f'{len(self._d)}d', *self._d)


class Param(T):
    def __init__(self, data):
        super().__init__(data)
        self.requires_grad = True
        self.main_grad = None
        self.grad = None


def _fake_torch():
    torch = ModuleType('torch')
    torch.isfinite = lambda t: T([1.0 if math.isfinite(x) else 0.0 for x in t._d])
    torch.zeros_like = lambda t: T([0.0] * len(t))
    torch.cat = lambda items: T([x for t in items for x in t._d])
    torch.count_nonzero = lambda t: T([sum(1 for x in t._d if x != 0)])
    dist = ModuleType('torch.distributed')
    dist.is_available = lambda: False
    dist.is_initialized = lambda: False
    torch.distributed = dist
    return torch, dist


# ---------------------------------------------------------------------------
# Fake Slime / Megatron / Ray
# ---------------------------------------------------------------------------

FAKE = SimpleNamespace()


def reset_fake(**overrides):
    FAKE.__dict__.clear()
    FAKE.__dict__.update(
        batches={}, train_calls=[], probe_calls=0, probe_grad_bias=0.0, probe_loss_bias=0.0,
        witness_calls=0, witness_nan=False, nan_adv=False, force_no_reuse=False, momentum=0.0,
        broadcasts=0, new_engines=0, env_seen=None, log_prob_forwards=0, workers=[], nonfinite_param=False,
    )
    FAKE.__dict__.update(overrides)


class DataIterator:
    def __init__(self, rollout_data, micro_batch_indices):
        self.rollout_data, self.micro_batch_indices, self.offset = rollout_data, micro_batch_indices, 0


class Chunk:
    def __init__(self, param):
        self.param = param

    def parameters(self):
        return [self.param]

    def zero_grad_buffer(self):
        self.param.main_grad = T([0.0] * len(self.param))


class Optimizer:
    def __init__(self, param, weight_decay, momentum):
        self.param = param
        self.param_groups = [{'weight_decay': weight_decay}]
        self.state = {0: {'exp_avg': T([momentum] * len(param))}}
        self.steps = 0
        self.zero_grads = 0

    def zero_grad(self):
        self.zero_grads += 1

    def step(self, grad=0.0):
        self.steps += 1
        moved = grad != 0 or self.param_groups[0]['weight_decay'] or self.state[0]['exp_avg']._d[0]
        if moved:
            self.param._d[0] -= 1e-3 * (grad or 1.0)
        return True, 0.0, 0


class Scheduler:
    def __init__(self):
        self.increments = []

    def step(self, increment=None):
        self.increments.append(increment)


def _fake_compute_advantages(args, data):
    nan = float('nan')
    data['advantages'] = [T([nan if FAKE.nan_adv else a] * 2) for a in data['_adv']]


def _fake_train(rollout_id, model, optimizer, scheduler, data_iterator, nmb, gbs):
    it = data_iterator[0]
    data = it.rollout_data
    assert nmb[0] == len(it.micro_batch_indices)
    grad = sum(data['advantages'][i].tolist()[0] for mb in it.micro_batch_indices for i in mb) / gbs[0]
    FAKE.train_calls.append(dict(rollout_id=rollout_id, mbs=[list(mb) for mb in it.micro_batch_indices],
                                 nmb=list(nmb), gbs=list(gbs), grad=grad))
    optimizer.step(grad=grad)
    scheduler.step(increment=gbs[0])


def _fake_train_one_step(args, rollout_id, step_id, data_iterator, model, optimizer, scheduler, nmb, gbs,
                         microbatch_pbar=None):
    for chunk in model:
        chunk.zero_grad_buffer()
    optimizer.zero_grad()
    it = data_iterator[0]
    loss = sum(it.rollout_data['advantages'][i].tolist()[0] for i in it.micro_batch_indices[0])
    for chunk in model:
        for p in chunk.parameters():
            p.main_grad = T([loss + FAKE.probe_grad_bias] * len(p))
    optimizer.step()
    scheduler.step(increment=gbs)
    for chunk in model:
        chunk.zero_grad_buffer()
    FAKE.probe_calls += 1
    return {'loss': loss + FAKE.probe_loss_bias}, 0.0


def _fake_forward_only(f, args, model, data_iterator, nmb, store_prefix='', use_rollout_top_p_replay=False):
    FAKE.witness_calls += 1
    rows = sum(len(mb) for mb in data_iterator[0].micro_batch_indices)
    value = float('nan') if FAKE.witness_nan else -0.5
    return {f'{store_prefix}log_probs': [T([value]) for _ in range(rows)]}


class MegatronTrainRayActor:
    def __init__(self, world_size=1, rank=0, master_addr=None, master_port=None):
        self._world_size, self._rank = world_size, rank

    def init(self, args, role, with_ref=False, with_opd_teacher=False):
        self.args, self.role = args, role
        nan = float('nan')
        self.param = Param([nan if FAKE.nonfinite_param else 0.5, -0.25])
        self.model = [Chunk(self.param)]
        self.optimizer = Optimizer(self.param, args.weight_decay, FAKE.momentum)
        self.opt_param_scheduler = Scheduler()
        FAKE.workers.append(self)
        return 0

    def compute_log_prob(self, data_iterator, num_microbatches, store_prefix='', use_rollout_top_p_replay=True):
        if store_prefix == '':
            FAKE.log_prob_forwards += 1
        rows = len(data_iterator[0].rollout_data['tokens'])
        return {f'{store_prefix}log_probs': [T([-1.0, -1.0]) for _ in range(rows)]}

    def train(self, rollout_id, rollout_data_ref, external_data=None):
        self.train_actor(rollout_id, FAKE.batches[rollout_id](), external_data=external_data)

    def train_actor(self, rollout_id, rollout_data, external_data=None):
        mod, args = sys.modules[ACTOR_MOD], self.args
        it = mod.get_data_iterator(rollout_data)
        nmb, gbs = rollout_data['num_microbatches'], rollout_data['global_batch_sizes']
        can_reuse = (len(nmb) == 1 and args.loss_type == 'policy_loss' and args.kl_coef == 0
                     and not args.use_rollout_logprobs and not args.get_mismatch_metrics
                     and not args.use_critic and not args.use_opd
                     and (not args.use_routing_replay or args.use_rollout_routing_replay)
                     and args.advantage_estimator != 'gspo' and not FAKE.force_no_reuse)
        if (not args.use_rollout_logprobs or args.get_mismatch_metrics) and not can_reuse:
            rollout_data.update(self.compute_log_prob(it, nmb, store_prefix=''))
        mod.compute_advantages_and_returns(args, rollout_data)
        mod.train(rollout_id, self.model, self.optimizer, self.opt_param_scheduler, it, nmb, gbs)


class Remote:
    def __init__(self, fn):
        self.remote = fn


class Handle:
    def __init__(self, actor):
        self.actor = actor

    def __getattr__(self, name):
        if name == '__ray_call__':
            return Remote(lambda fn, *a: fn(self.actor, *a))
        return Remote(getattr(self.actor, name))


class RolloutManager:
    get_updatable_engines_and_lock = Remote(lambda: (['engine'], 'lock', FAKE.new_engines, [1], [0], [{}]))


class FakeGroup:
    def __init__(self, args, actor_cls, world, manager):
        self.args = copy.deepcopy(args)
        self.role = 'actor'
        self._rollout_manager = manager
        cls = actor_cls or MegatronTrainRayActor
        FAKE.env_seen = dict(args.train_env_vars or {})
        self._actor_handlers = []
        for rank in range(world):
            worker = cls(world, rank, None, None)
            worker.init(self.args, 'actor')
            self._actor_handlers.append(Handle(worker))

    def async_train(self, rollout_id, rollout_data_ref, external_data=None):
        return [h.train.remote(rollout_id, rollout_data_ref, external_data=external_data)
                for h in self._actor_handlers]

    def update_weights(self):
        FAKE.broadcasts += 1


def _fake_create_training_models(args, pgs, rollout_manager, actor_cls=None):
    group = FakeGroup(args, actor_cls, args.actor_num_gpus_per_node, rollout_manager)
    if args.start_rollout_id is None:
        args.start_rollout_id = 0
    return group, None


def _fake_modules():
    torch, dist = _fake_torch()
    mods = {}

    def module(name, **attrs):
        mod = ModuleType(name)
        mod.__dict__.update(attrs)
        mods[name] = mod
        parent, _, child = name.rpartition('.')
        if parent in mods:
            setattr(mods[parent], child, mod)
        return mod

    for name in ('slime', 'slime.backends', 'slime.backends.megatron_utils', 'slime.ray',
                 'megatron', 'megatron.training'):
        module(name)
    module('slime.backends.megatron_utils.data', DataIterator=DataIterator,
           get_data_iterator=lambda data: [DataIterator(data, data['micro_batch_indices'])])
    module('slime.backends.megatron_utils.loss', get_log_probs_and_entropy=lambda *a, **k: {},
           compute_advantages_and_returns=_fake_compute_advantages)
    module('slime.backends.megatron_utils.model', train=_fake_train, train_one_step=_fake_train_one_step,
           forward_only=_fake_forward_only)
    module(ACTOR_MOD, MegatronTrainRayActor=MegatronTrainRayActor, DataIterator=DataIterator,
           get_data_iterator=lambda data: [DataIterator(data, data['micro_batch_indices'])],
           compute_advantages_and_returns=_fake_compute_advantages, train=_fake_train)
    module('slime.ray.placement_group', create_training_models=_fake_create_training_models)
    module('megatron.training.global_vars', get_args=lambda: SimpleNamespace())
    mods['torch'], mods['torch.distributed'] = torch, dist
    mods['ray'] = SimpleNamespace(get=lambda refs, timeout=None: refs)
    return mods


def make_batch(adv, *, world=1, micro=2):
    def build():
        n = len(adv)
        return dict(tokens=[T([1, 2, 3]) for _ in range(n)], loss_masks=[T([1, 1]) for _ in range(n)],
                    total_lengths=[3] * n, response_lengths=[2] * n, _adv=list(adv), rewards=list(adv),
                    micro_batch_indices=[list(range(i, min(i + micro, n))) for i in range(0, n, micro)],
                    num_microbatches=[(n + micro - 1) // micro], global_batch_sizes=[n * world])
    return build


_QWEN3_CONFIG = {'model_type': 'qwen3', 'architectures': ['Qwen3ForCausalLM'], 'attention_dropout': 0.0,
                 'torch_dtype': 'bfloat16', 'hidden_size': 1024}


def make_args(model_dir, **overrides):
    values = dict(
        train_backend='megatron', advantage_estimator='grpo', loss_type='policy_loss', use_critic=False,
        use_opd=False, debug_rollout_only=False, debug_train_only=False, release_train=False,
        start_rollout_id=None, num_rollout=2, actor_num_nodes=1, actor_num_gpus_per_node=1,
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=1,
        expert_model_parallel_size=1, virtual_pipeline_model_parallel_size=None, train_env_vars={},
        rollout_batch_size=2, n_samples_per_prompt=2, global_batch_size=4, num_steps_per_rollout=None,
        kl_coef=0.0, use_kl_loss=False, entropy_coef=0.0, use_rollout_logprobs=False, get_mismatch_metrics=False,
        use_routing_replay=False, use_rollout_routing_replay=False, use_tis=False, use_opsm=False,
        enable_mtp_training=False, calculate_per_token_loss=False, reset_optimizer_states=False,
        overlap_grad_reduce=False, overlap_param_gather=False, rollout_data_postprocess_path=None,
        custom_megatron_before_train_step_hook_path=None, custom_megatron_before_log_prob_hook_path=None,
        hf_checkpoint=str(model_dir), load=str(model_dir), bf16=True, micro_batch_size=2,
        use_dynamic_batch_size=False, max_tokens_per_gpu=None, weight_decay=0.0, colocate=False,
        rollout_num_gpus=1, offload_rollout=False, offload_train=False, rollout_external=False,
        use_fault_tolerance=False, update_weight_mode='full', update_weight_transport='nccl',
        check_weight_update_equal=False,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def plan_for(rf, rp, we, fws):
    composition = ('baseline' if not (rf or rp or we or fws) else
                   'composed_exact' if (rf, rp, we, fws) == (True, True, False, False) else 'configured_schedule')
    return dict(composition=composition, rescore_fusion=rf, zero_advantage_row_packing=rp,
                witness_elision=we, fast_weight_sync=fws)


class Context:
    def __init__(self, plan, directory):
        self.plan, self.directory = plan, directory
        self.report_interval, self.telemetry_id = 60, '00000000-0000-4000-8000-000000000001'
        self.telemetry_persistent = self.telemetry_state_fallback = False
        self.verified_client = None
        self.constructed = self.final_validated = False
        self.guard_failure = self.slime_report = self.monitor = None
        self.completed = 0


def slime_train(args):
    """Mirror of Slime train.py's actor-only GRPO loop (module attribute lookup)."""
    import ray
    pg = sys.modules['slime.ray.placement_group']
    actor_model, critic = pg.create_training_models(args, {}, RolloutManager())
    actor_model.update_weights()
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        ray.get(actor_model.async_train(rollout_id, rollout_id))
        actor_model.update_weights()
    return actor_model


class _Harness(unittest.TestCase):
    def setUp(self):
        reset_fake()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.model_dir = self.root / 'model'
        self.model_dir.mkdir()
        (self.model_dir / 'config.json').write_text(json.dumps(_QWEN3_CONFIG))
        _slime_schedule._ACTOR_CLASS = None

    def tearDown(self):
        _slime_schedule._ACTOR_CLASS = None
        self._tmp.cleanup()

    @contextlib.contextmanager
    def fakes(self):
        mods = _fake_modules()
        with patch.dict(sys.modules, mods), \
             patch.object(slime, '_coordinator_modules',
                          return_value=(mods['slime.ray.placement_group'], FakeGroup)), \
             patch('akavion._profile.check_sources', return_value={}), \
             patch('akavion_runtime.native.binding', return_value={'artifact_sha256': 'a' * 64}):
            yield mods

    def run_arm(self, plan, step_advs, *, world=1, entry=slime_train, admit_worker=None, **arg_overrides):
        args = make_args(self.model_dir, num_rollout=len(step_advs), actor_num_gpus_per_node=world,
                         global_batch_size=len(step_advs[0]) * world, rollout_batch_size=len(step_advs[0]) * world // 2,
                         **arg_overrides)
        customer_env = args.train_env_vars
        FAKE.batches = {i: make_batch(adv, world=world) for i, adv in enumerate(step_advs)}
        ctx = Context(plan, self.root / f'sdk-{len(os.listdir(self.root))}')
        ctx.directory.mkdir()
        error = None
        with self.fakes() as mods, patch.object(_slime_schedule, 'admit_worker',
                                                admit_worker or (lambda: dict(plan))):
            original = mods['slime.ray.placement_group'].create_training_models
            token = ACTIVE.set(ctx)
            try:
                slime.run(entry, (args,), {}, ctx)
            except BaseException as exc:
                error = exc
            finally:
                ACTIVE.reset(token)
            # Hooks restored on success and failure; customer's env dict never mutated.
            self.assertIs(mods['slime.ray.placement_group'].create_training_models, original)
            self.assertIs(mods[ACTOR_MOD].train, _fake_train)
            self.assertIs(mods[ACTOR_MOD].compute_advantages_and_returns, _fake_compute_advantages)
        self.assertIs(args.train_env_vars, customer_env)
        self.assertEqual(customer_env, {})
        self.assertFalse(slime._COORDINATOR_LOCK.locked())
        return ctx, error


class Admission(_Harness):
    def test_recipe_admits_supported_and_refuses_unknown_capabilities(self):
        for gpus in (1, 2, 4, 8):
            slime.admit_recipe(make_args(self.model_dir, actor_num_gpus_per_node=gpus, tensor_model_parallel_size=1))
        slime.admit_recipe(make_args(self.model_dir, actor_num_gpus_per_node=2, tensor_model_parallel_size=2))
        refusals = [
            (dict(use_critic=True), 'slime_recipe_unsupported'),
            (dict(advantage_estimator='ppo'), 'slime_recipe_unsupported'),
            (dict(loss_type='sft_loss'), 'slime_recipe_unsupported'),
            (dict(use_opd=True), 'slime_recipe_unsupported'),
            (dict(debug_rollout_only=True), 'slime_recipe_unsupported'),
            (dict(debug_train_only=True), 'slime_recipe_unsupported'),
            (dict(release_train=True), 'slime_recipe_unsupported'),
            (dict(train_backend='fsdp'), 'slime_recipe_unsupported'),
            (dict(start_rollout_id=3), 'fresh_horizon_required'),
            (dict(num_rollout=0), 'fresh_horizon_required'),
            (dict(actor_num_nodes=2), 'slime_actor_topology'),
            (dict(actor_num_gpus_per_node=3), 'slime_actor_topology'),
            (dict(pipeline_model_parallel_size=2), 'slime_actor_topology'),
            (dict(context_parallel_size=2), 'slime_actor_topology'),
            (dict(train_env_vars={'AKAVION_SLIME_PLAN': '{}'}), 'slime_recipe_unsupported'),
        ]
        for overrides, reason in refusals:
            with self.subTest(**overrides), self.assertRaisesRegex(Refusal, reason):
                slime.admit_recipe(make_args(self.model_dir, **overrides))
        with self.assertRaisesRegex(Refusal, 'fresh_horizon_required'):
            slime.admit_recipe(make_args(self.model_dir, num_rollout=None), require_horizon=True)

    def test_moe_dropout_and_remote_code_models_refuse(self):
        for config in ({**_QWEN3_CONFIG, 'num_experts': 8}, {**_QWEN3_CONFIG, 'attention_dropout': 0.1},
                       {**_QWEN3_CONFIG, 'auto_map': {'a': 'b'}},
                       {'model_type': 'qwen3_moe', 'architectures': ['Qwen3MoeForCausalLM']}):
            (self.model_dir / 'config.json').write_text(json.dumps(config))
            with self.subTest(config=config), self.assertRaisesRegex(Refusal, 'slime_model_config_unsupported'):
                slime.admit_recipe(make_args(self.model_dir))

    def test_toggle_specific_admission(self):
        rf, rp, we = plan_for(True, False, False, False), plan_for(False, True, False, False), plan_for(False, False, True, False)
        slime.admit_recipe(make_args(self.model_dir), plan_for(True, True, True, True))
        for overrides in (dict(global_batch_size=2), dict(kl_coef=0.1), dict(use_rollout_logprobs=True),
                          dict(get_mismatch_metrics=True), dict(use_routing_replay=True)):
            with self.subTest(rf=overrides), self.assertRaisesRegex(Refusal, 'slime_recipe_unsupported'):
                slime.admit_recipe(make_args(self.model_dir, **overrides), rf)
        slime.admit_recipe(make_args(self.model_dir, use_routing_replay=True, use_rollout_routing_replay=True), rf)
        for plan in (rp, we):
            for overrides in (dict(use_kl_loss=True), dict(kl_coef=0.1), dict(entropy_coef=0.01)):
                with self.subTest(plan=plan, kl=overrides), \
                        self.assertRaisesRegex(Refusal, 'slime_kl_or_entropy_blocks_elision'):
                    slime.admit_recipe(make_args(self.model_dir, **overrides), plan)
            for overrides in (dict(use_tis=True), dict(use_opsm=True), dict(enable_mtp_training=True),
                              dict(use_score_centering=True), dict(calculate_per_token_loss=True),
                              dict(global_batch_size=2), dict(rollout_data_postprocess_path='x.y'),
                              dict(overlap_grad_reduce=True)):
                with self.subTest(plan=plan, other=overrides), self.assertRaisesRegex(Refusal, 'slime_recipe_unsupported'):
                    slime.admit_recipe(make_args(self.model_dir, **overrides), plan)
        # The KL coefficient alone does not block the Baseline or weight-sync toggle.
        slime.admit_recipe(make_args(self.model_dir, kl_coef=0.1), plan_for(False, False, False, True))

    def test_source_and_loaded_method_guards(self):
        body = b'class X:\n    def update(self): return 123\n'
        path = self.root / 'm.py'
        path.write_bytes(body)
        module = ModuleType('m')
        module.__file__ = str(path)
        exec(compile(body, str(path), 'exec', dont_inherit=True), vars(module))
        expected = _miles_slime_common.digest(body)
        _miles_slime_common.verify_module(module, expected, ('X.update',), **slime._mismatch())
        module.X.update = lambda self: 123
        with self.assertRaisesRegex(Refusal, 'slime_loaded_method_mismatch'):
            _miles_slime_common.verify_module(module, expected, ('X.update',), **slime._mismatch())
        path.write_text('pass')
        with self.assertRaisesRegex(Refusal, 'slime_source_mismatch'):
            _miles_slime_common.verify_module(module, expected, **slime._mismatch())
        with patch.dict(sys.modules, {'slime': None, 'slime.ray': None}), \
                self.assertRaisesRegex(Refusal, 'slime_framework_unavailable'):
            slime._coordinator_modules()
        with patch.dict(sys.modules, {'slime': None, 'slime.backends': None,
                                      'slime.backends.megatron_utils': None}):
            with self.assertRaisesRegex(Refusal, 'slime_framework_unavailable'):
                _slime_schedule.verify_worker_modules()

    def test_p1_p2_review_regressions(self):
        # P1 #3: _SAMPLE_KEYS includes rollout_top_p_token_ids and rollout_top_p_token_offsets.
        self.assertIn('rollout_top_p_token_ids', _slime_schedule._SAMPLE_KEYS)
        self.assertIn('rollout_top_p_token_offsets', _slime_schedule._SAMPLE_KEYS)
        batch = {
            'tokens': [[1, 2], [3, 4]],
            'total_lengths': [2, 2],
            'response_lengths': [2, 2],
            'loss_masks': [T([1.0, 1.0]), T([1.0, 1.0])],
            'advantages': [T([1.0, 1.0]), T([2.0, 2.0])],
            'rollout_top_p_token_ids': [[1, 2], [3, 4]],
            'rollout_top_p_token_offsets': [[0, 2], [0, 2]],
        }
        with patch.dict(sys.modules, {'torch': SimpleNamespace(zeros_like=lambda x: T([0.0] * len(x)))}):
            padded, syn = _slime_schedule.view_with_zero_pad(batch, 0)
        self.assertEqual(syn, 2)
        self.assertEqual(len(padded['rollout_top_p_token_ids']), 3)
        self.assertEqual(len(padded['rollout_top_p_token_offsets']), 3)

        # P1 #4: Megatron hidden_dropout / attention_dropout refused for rf, rp, we.
        for plan in (plan_for(True, False, False, False),
                     plan_for(False, True, False, False),
                     plan_for(False, False, True, False)):
            for field in ('hidden_dropout', 'attention_dropout'):
                with self.subTest(plan=plan, field=field), \
                        self.assertRaisesRegex(Refusal, 'slime_recipe_unsupported'):
                    slime.admit_recipe(make_args(self.model_dir, **{field: 0.1}), plan)

        # P1 #8 & P2: flush_cache_interval != 1, buffer_sort_by_staleness, and straw transport disable sync elision.
        base = make_args(self.model_dir, offload_rollout=False, offload_train=False)
        self.assertTrue(slime._sync_elision_allowed(base, _QWEN3_CONFIG))
        for overrides in (dict(flush_cache_interval=2), dict(buffer_sort_by_staleness=True),
                          dict(update_weight_transport='straw')):
            with self.subTest(sync_block=overrides):
                self.assertFalse(slime._sync_elision_allowed(
                    make_args(self.model_dir, offload_rollout=False, offload_train=False, **overrides),
                    _QWEN3_CONFIG))

        # P2: compute_advantages_and_returns=False refused at admission for rp / we.
        for plan in (plan_for(False, True, False, False), plan_for(False, False, True, False)):
            with self.assertRaisesRegex(Refusal, 'slime_recipe_unsupported'):
                slime.admit_recipe(make_args(self.model_dir, compute_advantages_and_returns=False), plan)
            with self.assertRaisesRegex(Refusal, 'slime_framework_unavailable'):
                _slime_schedule.build_slime_actor_class()

    def test_worker_plan_env_is_required_and_bounded(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('AKAVION_SLIME_PLAN', None)
            with self.assertRaisesRegex(Refusal, 'slime_schedule_worker'):
                _slime_schedule.admit_worker()
        env = _slime_schedule.worker_env(plan_for(True, True, True, True), 'b' * 64)
        self.assertEqual(set(env), {'AKAVION_SLIME_PLAN', 'AKAVION_SLIME_ARTIFACT_SHA256'})
        with patch.dict(os.environ, env):
            plan, sha = _miles_slime_common.decode_worker_env(env_prefix='AKAVION_SLIME', reason='x')
        self.assertEqual((plan['composition'], sha), ('configured_schedule', 'b' * 64))


class Schedule(_Harness):
    STEPS = [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, -1.0]]

    def test_arms_b_c_d_e_preserve_normalizer_gradient_and_scheduler(self):
        for world in (1, 2):
            reports = {}
            for arm, toggles in (('B', (False, False, False, False)), ('C', (True, True, False, False)),
                                 ('D', (False, False, True, True)), ('E', (True, True, True, True))):
                with self.subTest(world=world, arm=arm):
                    reset_fake()
                    ctx, error = self.run_arm(plan_for(*toggles), self.STEPS, world=world)
                    self.assertIsNone(error)
                    self.assertTrue(ctx.final_validated)
                    report = ctx.slime_report
                    self.assertEqual((report['source_commit'], report['backend'], report['world_size'],
                                      report['completed_steps']), (slime.SOURCE_COMMIT, 'megatron', world, 2))
                    self.assertEqual(ctx.monitor.framework, 'slime_grpo')
                    workers = FAKE.workers
                    self.assertEqual(len(workers), world)
                    # Upstream already reuses log-probs for this recipe in every arm.
                    self.assertEqual(FAKE.log_prob_forwards, 0)
                    # Scheduler increments always use Slime's global batch size (never the packed subset).
                    for w in workers:
                        self.assertEqual(w.opt_param_scheduler.increments, [4 * world, 4 * world])
                        self.assertEqual(w.optimizer.steps, 2)
                    grads = sorted(c['grad'] for c in FAKE.train_calls)
                    self.assertTrue(all(c['gbs'] == [4 * world] for c in FAKE.train_calls))
                    counters = report['counters']
                    reports[arm] = (counters, grads, FAKE.train_calls, FAKE.broadcasts)
                    if arm == 'B':
                        self.assertTrue(all(isinstance(v, (int, bool)) and not v for v in counters.values()))
                        self.assertEqual(len(FAKE.train_calls), 2 * world)
                        self.assertEqual(FAKE.broadcasts, 3)
                    if arm in ('C', 'E'):
                        self.assertEqual(counters['rescore_forwards_already_absent'], 2)
                        self.assertEqual(counters['rescore_forwards_elided'], 0)
                    # Packed arms witness every zero row; unpacked Arm D keeps mixed microbatches intact.
                    witness_rows = (4 if arm == 'D' else 6) * world
                    if arm != 'B':
                        self.assertEqual(counters['policy_steps'], 2)
                        self.assertEqual(counters['all_zero_windows'], 1)
                        self.assertEqual(counters['witness_rows'], witness_rows)
                        self.assertEqual(counters['probe_windows'], 1 if arm == 'D' else 2)
                        self.assertEqual(len(FAKE.train_calls), world)  # all-zero step skipped train()
                    if arm == 'C':
                        self.assertEqual(counters['witness_forwards'], 2)
                        self.assertEqual(counters['elided_witness_rows'], 0)
                        self.assertEqual([c['mbs'] for c in FAKE.train_calls], [[[0, 3]]] * world)
                        self.assertEqual(FAKE.broadcasts, 3)
                    if arm in ('D', 'E'):
                        self.assertEqual(counters['witness_forwards'], 0)
                        self.assertEqual(counters['elided_witness_rows'], witness_rows)
                        self.assertTrue(counters['witness_metrics_surrogate'])
                        self.assertEqual(counters['sync_calls'], 3)
                        self.assertEqual(counters['initial_syncs_elided'], 1)
                        self.assertEqual(counters['stationary_sync_skips'], 1)
                        self.assertEqual(counters['mutated_syncs'], 1)
                        self.assertEqual(FAKE.broadcasts, 1)
                    if arm == 'D':
                        # Unpacked: mixed microbatches stay intact; only all-zero microbatches are elided.
                        self.assertEqual([c['mbs'] for c in FAKE.train_calls], [[[0, 1], [2, 3]]] * world)
                    if arm == 'E':
                        self.assertEqual([c['mbs'] for c in FAKE.train_calls], [[[0, 3]]] * world)
            # Exact gradient (sum over rows / global batch size) is identical across arms.
            nonzero = {arm: [g for g in grads if g != 0] for arm, (_, grads, _, _) in reports.items()}
            self.assertEqual(nonzero['B'], nonzero['C'])
            self.assertEqual(nonzero['B'], nonzero['D'])
            self.assertEqual(nonzero['B'], nonzero['E'])

    def test_rescore_fusion_cooperates_with_upstream_reuse(self):
        # Upstream skips the standalone forward: Akavion only records it as already absent.
        ctx, error = self.run_arm(plan_for(True, False, False, False), [[1.0, 0.0, 0.0, 1.0]] * 2)
        self.assertIsNone(error)
        self.assertEqual(FAKE.log_prob_forwards, 0)
        self.assertEqual((ctx.slime_report['counters']['rescore_forwards_already_absent'],
                          ctx.slime_report['counters']['rescore_forwards_elided']), (2, 0))
        # If upstream would run an eligible standalone forward, Arm B keeps it; rf elides it.
        reset_fake(force_no_reuse=True)
        ctx, error = self.run_arm(plan_for(False, False, False, False), [[1.0, 0.0, 0.0, 1.0]] * 2)
        self.assertIsNone(error)
        self.assertEqual(FAKE.log_prob_forwards, 2)
        reset_fake(force_no_reuse=True)
        with patch.object(_slime_schedule, 'upstream_can_reuse', return_value=False):
            ctx, error = self.run_arm(plan_for(True, False, False, False), [[1.0, 0.0, 0.0, 1.0]] * 2)
        self.assertIsNone(error)
        self.assertEqual(FAKE.log_prob_forwards, 0)
        self.assertEqual((ctx.slime_report['counters']['rescore_forwards_already_absent'],
                          ctx.slime_report['counters']['rescore_forwards_elided']), (0, 2))
        # Multi-update geometry would make fusion inexact: fail closed at runtime too.
        reset_fake(force_no_reuse=True)
        with patch.object(_slime_schedule, 'fusion_eligible', return_value=False), \
                patch.object(_slime_schedule, 'upstream_can_reuse', return_value=False):
            ctx, error = self.run_arm(plan_for(True, False, False, False), [[1.0, 0.0, 0.0, 1.0]])
        self.assertRegex(str(error), 'slime_schedule_geometry')
        self.assertFalse(ctx.final_validated)

    def test_all_zero_step_advances_optimizer_and_scheduler_and_sync_stationarity(self):
        for wd, momentum, stationary in ((0.0, 0.0, True), (0.01, 0.0, False), (0.0, 0.5, False)):
            with self.subTest(wd=wd, momentum=momentum):
                reset_fake(momentum=momentum)
                ctx, error = self.run_arm(plan_for(True, True, True, True), [[0.0] * 4], weight_decay=wd)
                self.assertIsNone(error)
                worker = FAKE.workers[0]
                self.assertEqual(worker.optimizer.steps, 1)
                self.assertEqual(worker.opt_param_scheduler.increments, [4])
                self.assertEqual(FAKE.train_calls, [])
                c = ctx.slime_report['counters']
                self.assertEqual((c['all_zero_windows'], c['initial_syncs_elided']), (1, 1))
                self.assertEqual((c['stationary_sync_skips'], c['mutated_syncs']),
                                 (1, 0) if stationary else (0, 1))
                self.assertEqual(FAKE.broadcasts, 0 if stationary else 1)

    def test_sync_elision_respects_offload_new_engines_and_initial_identity(self):
        for overrides, fake, expect in (
                (dict(offload_rollout=True), {}, (0, 0, 2)),
                (dict(offload_train=True), {}, (0, 0, 2)),
                (dict(load='/elsewhere'), {}, (0, 1, 1)),
                (dict(), {'new_engines': 1}, (1, 0, 1))):
            with self.subTest(overrides=overrides, fake=fake):
                reset_fake(**fake)
                ctx, error = self.run_arm(plan_for(False, True, True, True), [[0.0] * 4], **overrides)
                self.assertIsNone(error)
                c = ctx.slime_report['counters']
                self.assertEqual((c['initial_syncs_elided'], c['stationary_sync_skips'], c['mutated_syncs']), expect)
                self.assertEqual(FAKE.broadcasts, expect[2])

    def test_probe_failure_refuses_and_restores_hooks(self):
        for fake in ({'probe_grad_bias': 1e-3}, {'probe_loss_bias': 1e-3}):
            with self.subTest(**fake):
                reset_fake(**fake)
                ctx, error = self.run_arm(plan_for(False, True, False, False), [[1.0, 0.0, 0.0, 1.0]])
                self.assertRegex(str(error), 'slime_probe_failed')
                self.assertFalse(ctx.final_validated)
                self.assertEqual(ctx.slime_report['completed_steps'], 0)

    def test_nonfinite_advantages_parameters_and_witness_refuse(self):
        cases = (({'nan_adv': True}, plan_for(False, True, False, False), [1.0, 0.0, 0.0, 1.0],
                  'slime_nonfinite_advantages'),
                 # Witness elision replaces the zero-row forward with a parameter finiteness check.
                 ({'nonfinite_param': True}, plan_for(False, False, True, False), [1.0, 1.0, 0.0, 0.0],
                  'slime_nonfinite_parameters'),
                 # The exact zero-gradient update first checks parameters and momentum.
                 ({'nonfinite_param': True}, plan_for(False, True, False, False), [0.0] * 4,
                  'slime_nonfinite_parameters'),
                 ({'witness_nan': True}, plan_for(False, True, False, False), [1.0, 0.0, 0.0, 1.0],
                  'slime_nonfinite_witness'))
        for fake, plan, adv, reason in cases:
            steps = [adv]
            with self.subTest(reason=reason, plan=plan):
                reset_fake(**fake)
                ctx, error = self.run_arm(plan, steps)
                self.assertRegex(str(error), reason)
                self.assertFalse(ctx.final_validated)

    def test_dp_count_padding_never_duplicates_an_active_sample(self):
        reset_fake()
        # Another DP rank has two packed microbatches; this rank has one and no zero rows.
        with patch.object(_slime_schedule, '_all_ranks',
                          side_effect=lambda values, op: [max(v, 2) for v in values] if op == 'max' else values):
            ctx, error = self.run_arm(plan_for(False, True, False, False), [[1.0, 1.0]])
        self.assertIsNone(error)
        (call,) = FAKE.train_calls
        self.assertEqual(call['mbs'], [[0, 1], [2]])
        self.assertEqual(call['grad'], 2.0 / 2)
        self.assertEqual(ctx.slime_report['counters']['dp_padded_microbatches'], 1)
        with self.fakes():
            view, pad = _slime_schedule.view_with_zero_pad(
                dict(make_batch([1.0, 2.0])(), advantages=[T([1.0, 1.0]), T([2.0, 2.0])],
                     rollout_mask_sums=T([2.0, 2.0])), 1)
        self.assertEqual(pad, 2)
        self.assertEqual(view['advantages'][2].tolist(), [0.0, 0.0])
        self.assertEqual(view['tokens'][2].tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(view['rollout_mask_sums'].tolist(), [2.0, 2.0, 2.0])

    def test_owner_refusals_and_update_order(self):
        def custom_actor(args):
            sys.modules['slime.ray.placement_group'].create_training_models(args, {}, None, actor_cls=object)

        def twice(args):
            pg = sys.modules['slime.ray.placement_group']
            pg.create_training_models(args, {}, RolloutManager())
            pg.create_training_models(args, {}, RolloutManager())

        def out_of_order(args):
            import ray
            group, _ = sys.modules['slime.ray.placement_group'].create_training_models(args, {}, RolloutManager())
            ray.get(group.async_train(1, 1))

        def incomplete(args):
            import ray
            group, _ = sys.modules['slime.ray.placement_group'].create_training_models(args, {}, RolloutManager())
            ray.get(group.async_train(0, 0))

        def swallowed(args):
            try:
                out_of_order(args)
            except Refusal:
                pass

        def never(args):
            return None

        for entry, reason in ((custom_actor, 'slime_custom_actor_unsupported'),
                              (twice, 'akavion_multiple_trainers'),
                              (out_of_order, 'slime_update_order'),
                              (swallowed, 'slime_update_order'),
                              (incomplete, 'slime_incomplete_training'),
                              (never, 'slime_entrypoint_requires_create_training_models')):
            with self.subTest(entry=entry.__name__):
                reset_fake()
                ctx, error = self.run_arm(plan_for(False, False, False, False), [[1.0, 0.0]] * 2, entry=entry)
                self.assertRegex(str(error), reason)
                self.assertFalse(ctx.final_validated)

    def test_entrypoint_bound_by_name_is_intercepted_and_env_injected_without_mutation(self):
        module = ModuleType('customer_train')
        source = ('import ray\n'
                  'from slime.ray.placement_group import create_training_models\n'
                  'def train(args):\n'
                  '    group, _ = create_training_models(args, {}, Manager())\n'
                  '    group.update_weights()\n'
                  '    for rid in range(args.start_rollout_id, args.num_rollout):\n'
                  '        ray.get(group.async_train(rid, rid))\n'
                  '        group.update_weights()\n')
        reset_fake()
        with self.fakes():
            sys.modules['customer_train'] = module
            module.Manager = RolloutManager
            exec(compile(source, 'customer_train.py', 'exec'), vars(module))
        with patch.dict(sys.modules, {'customer_train': module}):
            ctx, error = self.run_arm(plan_for(True, True, True, True), [[1.0, 0.0, 0.0, 1.0]], entry=module.train)
        self.assertIsNone(error)
        self.assertTrue(ctx.final_validated)
        self.assertEqual(json.loads(FAKE.env_seen['AKAVION_SLIME_PLAN'])['composition'], 'configured_schedule')
        self.assertEqual(FAKE.env_seen['AKAVION_SLIME_ARTIFACT_SHA256'], 'a' * 64)
        self.assertIs(vars(module)['create_training_models'], _fake_create_training_models)

    def test_worker_admission_refusal_surfaces_and_baseline_uses_upstream_actor(self):
        def refuse():
            raise Refusal('UNSUPPORTED', 'slime_source_mismatch')

        ctx, error = self.run_arm(plan_for(False, True, False, False), [[1.0, 0.0]], admit_worker=refuse)
        self.assertRegex(str(error), 'slime_source_mismatch')
        reset_fake()
        ctx, error = self.run_arm(plan_for(False, False, False, False), [[1.0, 0.0]])
        self.assertIsNone(error)
        self.assertIs(type(FAKE.workers[0]), MegatronTrainRayActor)
        self.assertEqual(FAKE.env_seen, {})


# ---------------------------------------------------------------------------
# Public decorator (requires the installed C++ SDK wheel)
# ---------------------------------------------------------------------------

class _AuthHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        ok = self.headers.get('Authorization') == 'Bearer slime-test-token' and '/training-runs' in self.path
        body = b'{"items":[]}' if ok else b'{"error":{"code":"invalid_api_key"}}'
        self.send_response(200 if ok else 401)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get('Content-Length') or 0)
        self.rfile.read(length)
        body = b'{}'
        self.send_response(503)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@unittest.skipUnless(NATIVE, 'installed C++ SDK wheel (akavion_runtime._native) required')
class PublicDecorator(_Harness):
    def setUp(self):
        super().setUp()
        self.server = HTTPServer(('127.0.0.1', 0), _AuthHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        token = self.root / 'token'
        token.write_text('slime-test-token', encoding='ascii')
        token.chmod(0o600)
        self.env = dict(AKAVION_ENDPOINT=f'http://127.0.0.1:{self.server.server_port}',
                        AKAVION_ORG_ID='00000000-0000-4000-8000-000000000001',
                        AKAVION_TOKEN_FILE=str(token), AKAVION_DEV_LOOPBACK='1')

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        super().tearDown()

    def _clean_env(self):
        return {k: v for k, v in os.environ.items() if not k.startswith('AKAVION_')}

    def test_baseline_and_schedule_runs_with_gpu_only_telemetry(self):
        consent = self.root / 'consent.json'
        consent.write_text(json.dumps(dict(schema='akavion.telemetry-consent.v1',
                                           categories=['accounting', 'lifecycle'])))
        consent.chmod(0o600)
        for strategy in ('local/baseline@1', json.dumps({'schema': 'akavion.strategy-config.v4', 'optimizations': {
                'rescore_fusion': True, 'zero_advantage_row_packing': True, 'witness_elision': True,
                'fast_weight_sync': True}})):
            with self.subTest(strategy=strategy[:20]):
                reset_fake()
                run_dir = self.root / f'sdk-{len(os.listdir(self.root))}'
                env = {**self._clean_env(), **self.env, 'AKAVION_CONSENT_FILE': str(consent)}
                args = make_args(self.model_dir, num_rollout=2)
                FAKE.batches = {i: make_batch(a) for i, a in enumerate(Schedule.STEPS)}
                with patch.dict(os.environ, env, clear=True), self.fakes(), \
                        patch.object(_slime_schedule, 'admit_worker',
                                     side_effect=lambda: json.loads(os.environ.get('AKAVION_SLIME_PLAN', '{}')) or
                                     plan_for(True, True, True, True)):
                    decorated = akavion.optimize(strategy=strategy, adapter='slime', run_dir=run_dir)(slime_train)
                    decorated(args)
                record = json.loads((run_dir / 'cpp-run.json').read_text())
                self.assertEqual((record['status'], record['completed_steps']), ('complete', 2))
                self.assertEqual(record['slime']['source_commit'], slime.SOURCE_COMMIT)
                self.assertEqual(record['telemetry']['framework'], 'slime_grpo')
                registration = json.loads((run_dir / 'registration.json').read_text())
                self.assertEqual(sorted(registration['consent_categories']), ['accounting', 'lifecycle'])
                self.assertFalse(registration.get('declared_metric_ids'))
                self.assertFalse(registration.get('declared_eval_ids'))

    def test_invalid_dashboard_token_does_not_disable_local_selection(self):
        reset_fake()
        bad = self.root / 'bad-token'
        bad.write_text('wrong', encoding='ascii')
        bad.chmod(0o600)
        env = {**self._clean_env(), **self.env, 'AKAVION_TOKEN_FILE': str(bad)}
        run_dir = self.root / 'sdk-local'
        seen = []

        def entry(args):
            seen.append(sys.modules['slime.ray.placement_group'].create_training_models)
            return slime_train(args)

        stderr = io.StringIO()
        args = make_args(self.model_dir, num_rollout=1)
        FAKE.batches = {0: make_batch([1.0, 0.0, 0.0, 1.0])}
        with patch.dict(os.environ, env, clear=True), self.fakes(), contextlib.redirect_stderr(stderr):
            decorated = akavion.optimize(strategy='local/baseline@1', adapter='slime', run_dir=run_dir)(entry)
            decorated(args)
        self.assertEqual(len(seen), 1)
        self.assertIsNot(seen[0], _fake_create_training_models)
        self.assertNotIn('optimizations disabled', stderr.getvalue())
        record = json.loads((run_dir / 'cpp-run.json').read_text())
        self.assertEqual(record['status'], 'complete')
        self.assertEqual(record['plan']['composition'], 'baseline')
        self.assertEqual(len(FAKE.train_calls), 1)


if __name__ == '__main__':
    unittest.main()
