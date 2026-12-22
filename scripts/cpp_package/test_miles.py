"""Miles coordinator and 4-toggle schedule contract tests using pure-stdlib test doubles.

Run with the installed C++ SDK (``python -m unittest scripts/cpp_package/test_miles.py``)
or, for local development without the Linux wheel, directly from source with
``PYTHONPATH=python``. In the latter case only a selector/binding double stands in
for the native extension; GPU telemetry export tests then skip because they need
the real native sealing path.

The fake Miles tree mirrors the pinned eeff042b call structure (TrainerSpec routing,
create_components/update_weights in the orchestration loop, actor train/_train_actor,
torch-native _score_rollout/_optimizer_steps) with exact dyadic arithmetic, so the
optimized arms must reproduce the Baseline parameters bitwise.
"""
from contextlib import ExitStack, redirect_stderr
import asyncio
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import threading
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import akavion
from akavion import _miles_schedule, _miles_slime_common, _profile, miles
from akavion_runtime import native
from akavion_runtime.status import Refusal

try:
    REAL_NATIVE = native.module().implementation() == 'cpp23'
except Refusal:
    REAL_NATIVE = False

_AUTH_SERVER = None
_AUTH_THREAD = None
_AUTH_TMP = None
_SAVED_AKV_ENV = None
_NATIVE_PATCHES = None
_TOKEN = 'miles-test-token'
_FAKE_ARTIFACT = 'a' * 64


class _FakeNative:
    """Selector/binding double mirroring ``binding.cc`` parse_local_strategy (local runs only)."""

    @staticmethod
    def implementation():
        return 'cpp23'

    @staticmethod
    def local_strategy(selector):
        toggles = (False, False, False, False)
        composition = 'baseline'
        if selector.lstrip().startswith('{'):
            opts = json.loads(selector)['optimizations']
            toggles = tuple(bool(opts[k]) for k in _miles_slime_common.SCHEDULE_TOGGLES)
            if any(toggles):
                composition = 'composed_exact' if toggles == (True, True, False, False) else 'configured_schedule'
        elif selector != 'local/baseline@1':
            raise ValueError('invalid_local_strategy')
        return json.dumps(dict(schema='akavion.local-strategy.v1', composition=composition,
                               **dict(zip(_miles_slime_common.SCHEDULE_TOGGLES, toggles)),
                               authority='local_selection', verification='runtime_checked_unverified'))


def setUpModule():
    global _AUTH_SERVER, _AUTH_THREAD, _AUTH_TMP, _SAVED_AKV_ENV, _NATIVE_PATCHES

    class _AuthHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.headers.get('Authorization') == f'Bearer {_TOKEN}' and '/training-runs' in self.path:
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
    token_path.write_text(_TOKEN, encoding='ascii')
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
    if not REAL_NATIVE:
        _NATIVE_PATCHES = ExitStack()
        _NATIVE_PATCHES.enter_context(patch.object(native, 'module', lambda: _FakeNative))
        _NATIVE_PATCHES.enter_context(patch.object(native, 'binding', lambda: dict(
            artifact_sha256=_FAKE_ARTIFACT, build_identity='local-test-double')))
        _NATIVE_PATCHES.enter_context(patch.object(_profile, 'check_sources', lambda: {}))


def tearDownModule():
    if _NATIVE_PATCHES is not None:
        _NATIVE_PATCHES.close()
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


ARMS = {
    'B': _v4_selector(False, False, False, False),
    'C': _v4_selector(True, True, False, False),
    'D': _v4_selector(False, False, True, True),
    'E': _v4_selector(True, True, True, True),
}
_VALID_QWEN3_CONFIG = json.dumps({
    'model_type': 'qwen3',
    'architectures': ['Qwen3ForCausalLM'],
    'attention_dropout': 0.0,
    'hidden_size': 1024,
}).encode('utf-8')


# ---------------------------------------------------------------------------
# Fake torch (1-D float tensors with exact arithmetic)
# ---------------------------------------------------------------------------

class FakeTensor:
    def __init__(self, data):
        self._data = list(data)
        self.grad = None
        self.main_grad = None
        self.requires_grad = True

    @property
    def shape(self):
        return (len(self._data),)

    def __len__(self):
        return len(self._data)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return FakeTensor(self._data[item])
        if isinstance(item, list):
            return FakeTensor([self._data[i] for i in item])
        return self._data[item]

    def numel(self):
        return len(self._data)

    def tolist(self):
        return list(self._data)

    def detach(self):
        return FakeTensor(self._data)

    def contiguous(self):
        return self

    def cpu(self):
        return self

    def item(self):
        return self._data[0]

    def _binop(self, other, fn):
        values = other._data if isinstance(other, FakeTensor) else [other] * len(self._data)
        return FakeTensor([fn(a, b) for a, b in zip(self._data, values, strict=True)])

    def __eq__(self, other):
        return self._binop(other, lambda a, b: a == b)

    def __ne__(self, other):
        return self._binop(other, lambda a, b: a != b)

    def __or__(self, other):
        return self._binop(other, lambda a, b: bool(a) or bool(b))

    __hash__ = object.__hash__

    def all(self):
        return FakeTensor([all(bool(x) for x in self._data)])

    def any(self):
        return FakeTensor([any(bool(x) for x in self._data)])

    def __bool__(self):
        return all(bool(x) for x in self._data)


def _fake_torch():
    torch = ModuleType('torch')
    torch.isfinite = lambda t: FakeTensor([math.isfinite(x) for x in t._data]) if isinstance(t, FakeTensor) \
        else math.isfinite(t)
    torch.zeros_like = lambda t: FakeTensor([0.0] * len(t))
    torch.cat = lambda ts, dim=0: FakeTensor([x for t in ts for x in t._data])
    torch.cuda = SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
    dist = ModuleType('torch.distributed')
    dist.is_available = lambda: True
    dist.is_initialized = lambda: False
    dist.get_rank = lambda: _CURRENT['rank']
    dist.get_world_size = lambda: _CURRENT['world']
    torch.distributed = dist
    return {'torch': torch, 'torch.distributed': dist}


_CURRENT = {'rank': 0, 'world': 1}

# ---------------------------------------------------------------------------
# Fake Miles tree (sources exec'd into ModuleType namespaces so global lookups,
# from-imports and attribute rebinding behave exactly as in the real modules)
# ---------------------------------------------------------------------------

_WORLD_SRC = '''
WORLD = None
COEFF = (1.0, 0.5)

def row_terms(adv, mask, normalizer):
    s = sum(a * m for a, m in zip(adv._data, mask._data))
    return s / normalizer, [s * c / normalizer for c in COEFF]
'''

_TYPES_SRC = '''
from dataclasses import dataclass
from enum import StrEnum, auto

class TrainStepOutcome(StrEnum):
    NORMAL = auto()
    DISCARDED_SHOULD_RETRY = auto()

@dataclass(frozen=True)
class TrainStepOutput:
    outcome: TrainStepOutcome
    values: object = None

@dataclass(frozen=True)
class WeightUpdateOutput:
    weight_version: object
    failed_cell_ids: tuple
'''

_ROLLOUT_SRC = '''
class DataIterator:
    def __init__(self, rollout_data, micro_batch_size=None, micro_batch_indices=None):
        self.rollout_data = rollout_data
        self.micro_batch_size = micro_batch_size
        self.micro_batch_indices = micro_batch_indices
        assert micro_batch_size is None or micro_batch_indices is None
        self.offset = 0

    def get_next(self, keys):
        rows, next_offset = self._rows_at(self.offset)
        batch = {}
        for key in keys:
            vals = self.rollout_data.get(key, None)
            if vals is None:
                batch[key] = None
            elif isinstance(rows, slice):
                batch[key] = vals[rows]
            else:
                batch[key] = [vals[i] for i in rows]
        self.offset = next_offset
        return batch

    def microbatch_indices(self, count):
        indices, offset = [], 0
        for _ in range(count):
            rows, offset = self._rows_at(offset)
            indices.append(list(range(rows.start, rows.stop)) if isinstance(rows, slice) else rows)
        return indices

    def _rows_at(self, offset):
        if self.micro_batch_indices is not None:
            return self.micro_batch_indices[offset], offset + 1
        return slice(offset, offset + self.micro_batch_size), offset + self.micro_batch_size

    def reset(self):
        self.offset = 0
        return self


def get_data_iterator(args, model, rollout_data, *, max_samples_per_microbatch=None):
    n = len(rollout_data["total_lengths"])
    mbs = args.backend.micro_batch_size
    return [DataIterator(rollout_data, mbs)], [n // mbs]


def get_num_rollouts(args, rollout_data, num_steps):
    return [args.global_batch_size] * num_steps
'''

_OBJECTIVE_SRC = '''
import torch

def compute_advantages_and_returns(args, rollout_data, *, whiten_group=None):
    allow_missing = args.skip_actor_forward_only and not args.use_rollout_logprobs
    if rollout_data.get("log_probs") is None and not allow_missing:
        return
    rollout_data["advantages"] = [a for a in rollout_data["raw_advantages"]]
    rollout_data["returns"] = rollout_data["advantages"]

def count_loss_tokens(loss_masks):
    return sum(max(sum(m._data), 1) for m in loss_masks)

def loss_function(*args, **kwargs):
    raise AssertionError("not used by the fake")
'''

_MEGATRON_MODEL_SRC = '''
import miles_fake_world as fw
from miles.backends.training_utils.data.rollout import DataIterator
from miles.backends.training_utils.loss.objective import loss_function

DumperPhase = type("DumperPhase", (), {"FWD_BWD": "fwd_bwd", "FWD_ONLY": "fwd_only"})

class DumperMegatronUtil:
    def __init__(self, *args, **kwargs):
        pass

def should_disable_forward_pre_hook(args):
    return False

def setup_train_iteration_config(args, model, optimizer, disable_optimizer):
    fw.WORLD.iteration_configs += 1

def _zero_grads(model, optimizer, disable_optimizer):
    for chunk in model:
        chunk.zero_grad_buffer()
    if not disable_optimizer:
        optimizer.zero_grad()

def run_forward_backward_pass(args, dumper, data_iterator, model, num_microbatches, num_rollouts, forward_only=False):
    it = data_iterator[0].reset()
    logs = []
    for _ in range(num_microbatches):
        batch = it.get_next(["advantages", "loss_masks", "log_probs", "sample_ids"])
        if not args.skip_actor_forward_only and batch["log_probs"] is None:
            raise ValueError("policy loss requires old-policy log-probs")
        total = 0.0
        for adv, mask, sid in zip(batch["advantages"], batch["loss_masks"], batch["sample_ids"]):
            loss, grad = fw.row_terms(adv, mask, num_rollouts)
            if fw.WORLD.poison_zero_loss and not any(adv._data):
                loss += 1.0
            total += loss
            for p in model[0].parameters():
                p.main_grad._data = [g + d for g, d in zip(p.main_grad._data, grad)]
        logs.append({"keys": ["loss"], "values": [len(batch["advantages"]), total]})
    return logs

def train(args, rollout_id, model, optimizer, opt_param_scheduler, data_iterator, num_microbatches,
          num_rollouts, witness_info=None, attempt=0):
    assert len(num_microbatches) == len(num_rollouts)
    fw.WORLD.megatron_num_rollouts.append(list(num_rollouts))
    rows = [r for mb in data_iterator[0].microbatch_indices(num_microbatches[0]) for r in mb]
    fw.WORLD.fb_calls.append([data_iterator[0].rollout_data["sample_ids"][r] for r in rows])
    _zero_grads(model, optimizer, False)
    run_forward_backward_pass(args, None, data_iterator, model, num_microbatches[0], num_rollouts[0])
    optimizer.step()
    model[0].version += 1
    opt_param_scheduler.step(increment=num_rollouts[0])
    _zero_grads(model, optimizer, False)
    return "normal"

def forward_only(*args, **kwargs):
    raise AssertionError("not used by the fake")

def train_one_step(*args, **kwargs):
    raise AssertionError("not used by the fake")
'''

_MEGATRON_ACTOR_SRC = '''
import miles_fake_world as fw
from miles.backends.megatron_utils.model import train
from miles.backends.training_utils.data.rollout import get_data_iterator, get_num_rollouts
from miles.backends.training_utils.loss.objective import compute_advantages_and_returns
from miles.backends.training_utils.types import TrainStepOutput, WeightUpdateOutput
import torch


class MegatronTrainRayActor:
    def __init__(self, *, args, world_size, rank, role, cell_index):
        self.args = args
        self._world_size, self._rank = world_size, rank

    def init(self, args, role, **kwargs):
        self.args, self.role = args, role
        self.model = [fw.FakeChunk(fw.WORLD.initial_params())]
        self.optimizer = fw.FakeOptimizer(self.model[0].parameters(), weight_decay=fw.WORLD.weight_decay)
        self.opt_param_scheduler = fw.FakeScheduler()
        fw.WORLD.workers.append(self)
        return 0

    def _compute_log_prob(self, data_iterator, num_microbatches, rollout_id, store_prefix=""):
        fw.WORLD.forward_calls[store_prefix] = fw.WORLD.forward_calls.get(store_prefix, 0) + 1
        it = data_iterator[0].reset()
        out = []
        for _ in range(num_microbatches[0]):
            batch = it.get_next(["loss_masks"])
            out.extend(torch.zeros_like(m) for m in batch["loss_masks"])
        if store_prefix and fw.WORLD.poison_witness:
            out[0] = fw.FakeTensor([float("nan")] * len(out[0]))
        return {f"{store_prefix}log_probs": out}

    def train(self, rollout_id, rollout_data_ref, witness_info=None, attempt=0, external_data=None):
        rollout_data = dict(rollout_data_ref)
        return self._train_actor(rollout_id, rollout_data)

    def _train_actor(self, rollout_id, rollout_data):
        data_iterator, num_microbatches = get_data_iterator(self.args, self.model, rollout_data)
        if self.args.skip_actor_forward_only:
            assert len(num_microbatches) == 1 and rollout_data.get("log_probs") is None
        else:
            rollout_data.update(self._compute_log_prob(data_iterator, num_microbatches, rollout_id=rollout_id,
                                                       store_prefix=""))
        compute_advantages_and_returns(self.args, rollout_data)
        num_rollouts = get_num_rollouts(self.args, rollout_data, len(num_microbatches))
        outcome = train(self.args, rollout_id, self.model, self.optimizer, self.opt_param_scheduler,
                        data_iterator, num_microbatches, num_rollouts, witness_info=None, attempt=0)
        return TrainStepOutput(outcome)

    def update_weights(self, info, debug_weight_update_id, rollout_id):
        fw.WORLD.worker_broadcasts += 1
        return WeightUpdateOutput(weight_version=self._get_actor_weight_version(), failed_cell_ids=())

    def _get_actor_weight_version(self):
        return self.model[0].version
'''

_TORCH_NATIVE_SRC = '''
import miles_fake_world as fw
from miles.backends.training_utils.data.rollout import get_data_iterator, DataIterator
from miles.backends.training_utils.loss.objective import compute_advantages_and_returns, count_loss_tokens, loss_function
from miles.backends.training_utils.types import TrainStepOutput, WeightUpdateOutput
import torch

TRAIN_KEYS = ["tokens", "loss_masks", "total_lengths", "response_lengths", "log_probs", "advantages", "sample_ids"]


class _Replay:
    FALLTHROUGH = "fallthrough"

    def attach(self, *args, **kwargs):
        pass

    def rewind(self):
        pass

    def stage(self, name):
        import contextlib
        return contextlib.nullcontext()

    def log_prob_stage(self, args):
        return "record"

routing_replay = _Replay()


def response_layout_type(args):
    return type("Layout", (), {"sample_device": None})


def get_parallel_state():
    group = type("G", (), {"gloo_group": None, "size": 1})
    return type("PS", (), {"effective_dp": group, "cp": group})


def _count_step_loss_tokens(data_iterator, num_microbatches):
    data_iterator.reset()
    counts = []
    for microbatches in num_microbatches:
        masks = []
        for _ in range(microbatches):
            masks.extend(data_iterator.get_next(["loss_masks"])["loss_masks"])
        counts.append(float(count_loss_tokens(masks)))
    return counts


def _step_loss(args, num_microbatches, num_step_tokens, logits, batch):
    if not args.skip_actor_forward_only and batch.get("log_probs") is None:
        raise ValueError("policy loss requires old-policy log-probs")
    normalizer = num_step_tokens if args.backend.calculate_per_token_loss else args.global_batch_size
    fw.WORLD.fsdp_normalizers.append(normalizer)
    total, grads = 0.0, [0.0 for _ in fw.COEFF]
    for adv, mask in zip(batch["advantages"], batch["loss_masks"]):
        loss, grad = fw.row_terms(adv, mask, normalizer)
        if fw.WORLD.poison_zero_loss and not any(adv._data):
            loss += 1.0
        total += loss
        grads = [g + d for g, d in zip(grads, grad)]
    return fw.FakeLoss(grads), {"keys": ["loss"], "values": [len(batch["advantages"]), total]}


class TorchNativeTrainRayActor:
    max_samples_per_microbatch = None
    ref_runner = None
    align_token_side_channel = None
    output_store = None

    def train(self, rollout_id, rollout_data_ref, witness_info=None, attempt=0, external_data=None):
        rollout_data = dict(rollout_data_ref)
        runner = self._step_runner()
        data_iterator, num_microbatches = self._score_rollout(runner, rollout_data)
        self._optimizer_steps(runner, data_iterator, num_microbatches, rollout_id)
        return TrainStepOutput("normal")

    def _train_core(self, rollout_id, rollout_data):
        raise AssertionError("not used by the fake")

    def _score_rollout(self, runner, rollout_data):
        data_iterators, num_microbatches = get_data_iterator(self.args, self.model_parts, rollout_data)
        data_iterator = data_iterators[0]
        rollout_data.update(self._log_probs(runner, data_iterator, num_microbatches))
        compute_advantages_and_returns(self.args, rollout_data, whiten_group=None)
        return data_iterator, num_microbatches

    def _log_probs(self, runner, data_iterator, num_microbatches, store_prefix=""):
        fw.WORLD.forward_calls[store_prefix] = fw.WORLD.forward_calls.get(store_prefix, 0) + 1
        data_iterator.reset()
        out = []
        for _ in range(num_microbatches[0]):
            batch = data_iterator.get_next(["loss_masks"])
            out.extend(torch.zeros_like(m) for m in batch["loss_masks"])
        if store_prefix and fw.WORLD.poison_witness:
            out[0] = fw.FakeTensor([float("nan")] * len(out[0]))
        return {f"{store_prefix}log_probs": out}

    def _optimizer_steps(self, runner, data_iterator, num_microbatches, rollout_id):
        self._forward_backward_steps(runner, data_iterator, num_microbatches)

    def _forward_backward_steps(self, runner, data_iterator, num_microbatches):
        num_step_tokens = _count_step_loss_tokens(data_iterator, num_microbatches)
        data_iterator.reset()
        for step_id, microbatches in enumerate(num_microbatches):
            runner.zero_grad()
            rows = [r for mb in data_iterator.microbatch_indices(microbatches) for r in mb]
            fw.WORLD.fb_calls.append([data_iterator.rollout_data["sample_ids"][r] for r in rows])
            batches = self._fetch_batches(range(microbatches), data_iterator, TRAIN_KEYS)
            import functools
            runner.forward_backward_step(batches, functools.partial(_step_loss, self.args, microbatches,
                                                                    num_step_tokens[step_id]))
            runner.apply_step()
        runner.zero_grad()

    def _fetch_batches(self, progress, data_iterator, keys):
        for _ in progress:
            yield data_iterator.get_next(keys)

    def update_weights(self, info, debug_weight_update_id, rollout_id):
        fw.WORLD.worker_broadcasts += 1
        self._published_weight_version += 1
        return WeightUpdateOutput(weight_version=self._published_weight_version, failed_cell_ids=())
'''

_FSDP_ACTOR_SRC = '''
import contextlib
import miles_fake_world as fw
from miles.backends.training_utils.torch_native.actor import TorchNativeTrainRayActor


class FSDPTrainRayActor(TorchNativeTrainRayActor):
    def __init__(self, *, args, world_size, rank, role, cell_index):
        self.args = args
        self._world_size, self._rank = world_size, rank

    def init(self, args, role, **kwargs):
        self.args, self.role = args, role
        self.model = fw.FakeChunk(fw.WORLD.initial_params(), megatron=False)
        self.optimizer = fw.FakeOptimizer(self.model.parameters(), weight_decay=fw.WORLD.weight_decay)
        self.lr_scheduler = fw.FakeScheduler()
        self.model_parts = [self.model]
        self.max_tokens_per_gpu = args.max_tokens_per_gpu
        self._published_weight_version = 0
        fw.WORLD.workers.append(self)
        return 0

    def _ref_context(self):
        return contextlib.nullcontext()

    def _step_runner(self):
        return fw.FakeRunner(self)

    def _zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)

    def _apply_step(self):
        self.optimizer.step()
        self.lr_scheduler.step()
        return type("M", (), {"grad_norm": 0.0, "extra_metrics": {}})
'''

_SPECS_SRC = '''
ACTOR_ROLE = "actor"
_TRAINER_ACTOR_CLASSES = {
    "megatron": "miles.backends.megatron_utils.actor.MegatronTrainRayActor",
    "fsdp": "miles.backends.fsdp_utils.actor.FSDPTrainRayActor",
}

def compute_trainer_configs(args):
    return args.raw_megatron.trainers

def compute_trainer_pool_id(trainer_id):
    return f"trainer-engine-{trainer_id}"

def compute_trainer_env_vars(args, ctx=None, *, fp8_scales=""):
    return {"NCCL_CUMEM_ENABLE": "0", **args.train_env_vars}


class TrainerSpec:
    def __init__(self, **fields):
        self.__dict__.update(fields)

    def model_copy(self, *, update):
        out = TrainerSpec(**self.__dict__)
        out.__dict__.update(update)
        return out

    @classmethod
    def create(cls, config):
        return cls(args=config, name=compute_trainer_pool_id(config.trainer_id),
                   worker_class=_TRAINER_ACTOR_CLASSES[config.train_backend])
'''

_ORCH_SRC = '''
from dataclasses import dataclass
import miles_fake_world as fw
from miles.ray.specs.train import TrainerSpec


@dataclass(frozen=True)
class ArgvOrchestratorStartupInfo:
    args: object
    all_args: object


@dataclass(frozen=True)
class PayloadOrchestratorStartupInfo:
    args: object
    static_connections: object


def init_orchestration_script(startup_info, *, disposer):
    # The real script computes every spec here (TrainerSpec.create) and launches workers.
    spec = TrainerSpec.create(startup_info.args)
    fw.WORLD.spawn(spec)
    return fw.FakeCapability()
'''

_PLACEMENT_SRC = '''
from collections import namedtuple
import miles_fake_world as fw

RolloutComponents = namedtuple("RolloutComponents", "inference_controller rollout_executor num_rollout_per_epoch")


async def create_components(args, *, capability, trainer_handles, disposer):
    components = RolloutComponents(fw.FakeInferenceController(), fw.FakeRolloutExecutor(), None)
    actor_model = fw.FakeController()
    args.start_rollout_id = 0
    return components, actor_model, None


async def update_weights(args, actor_model, rollout_executor, inference_controller, *, rollout_id=None,
                         trainer_model_id=None):
    fw.WORLD.sync_broadcasts += 1
    output = await actor_model.update_weights(info=None, rollout_id=rollout_id)
    if output.weight_version is not None:
        await rollout_executor.set_weight_version(output.weight_version, trainer_model_id=trainer_model_id)
'''

_TRAIN_SCRIPT_SRC = '''
from miles.ray.placement_group import create_components, update_weights
from miles.utils.orchestration_utils import init_orchestration_script


async def train(startup_info, *, disposer):
    args = startup_info.args
    capability = init_orchestration_script(startup_info, disposer=disposer)
    components, actor_model, critic_model = await create_components(
        args, capability=capability, trainer_handles={}, disposer=disposer)
    inference_controller, rollout_executor, _ = components
    await update_weights(args, actor_model, rollout_executor, inference_controller)
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        rollout_data_pack = await rollout_executor.get(rollout_id)
        await actor_model.train(rollout_id, rollout_data_pack)
        if rollout_id + 1 < args.num_rollout:
            await update_weights(args, actor_model, rollout_executor, inference_controller, rollout_id=rollout_id)
'''


class FakeParam(FakeTensor):
    pass


class FakeChunk:
    def __init__(self, params, megatron=True):
        self._params = params
        self.version = 0
        self.megatron = megatron
        if megatron:
            for p in params:
                p.main_grad = FakeTensor([0.0] * len(p))

    def parameters(self):
        return list(self._params)

    def zero_grad_buffer(self):
        assert self.megatron
        for p in self._params:
            p.main_grad = FakeTensor([0.0] * len(p))

    def train(self):
        pass


class FakeOptimizer:
    """AdamW-shaped update with exact dyadic coefficients; params without grads are skipped."""

    def __init__(self, params, *, lr=0.25, beta=0.5, weight_decay=0.0):
        self.params, self.lr, self.beta, self.weight_decay = params, lr, beta, weight_decay
        self.state = {}
        self.steps = 0

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    def step(self):
        self.steps += 1
        for i, p in enumerate(self.params):
            grad = p.grad if p.grad is not None else p.main_grad
            if grad is None:
                continue
            state = self.state.setdefault(i, {'exp_avg': FakeTensor([0.0] * len(p))})
            m = [self.beta * a + (1 - self.beta) * g for a, g in zip(state['exp_avg']._data, grad._data)]
            state['exp_avg'] = FakeTensor(m)
            p._data = [x - self.lr * (mi + self.weight_decay * x) for x, mi in zip(p._data, m)]
        return True, 0.0, 0


class FakeScheduler:
    def __init__(self):
        self.increments = []

    def step(self, increment=1):
        self.increments.append(increment)


class FakeLoss:
    def __init__(self, grads):
        self.grads = grads


class FakeRunner:
    def __init__(self, actor):
        self.actor = actor

    def zero_grad(self):
        self.actor._zero_grad()

    def forward_backward_step(self, batches, loss_closure):
        logs = []
        for batch in batches:
            loss, log = loss_closure(None, batch)
            for p in self.actor.model.parameters():
                current = p.grad._data if p.grad is not None else [0.0] * len(p)
                p.grad = FakeTensor([c + g for c, g in zip(current, loss.grads)])
            logs.append(log)
        return logs

    def apply_step(self):
        return self.actor._apply_step()


class FakeWorkerHandle:
    def __init__(self, world, rank):
        self.world, self.rank = world, rank

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        worker = self.world.workers[self.rank]
        method = getattr(worker, name)

        async def call(*args, **kwargs):
            with self.world.as_rank(self.rank):
                return method(*args, **kwargs)

        return call


class FakeCapability:
    def cell_operations(self):
        async def cell_infos(*, pool_ids, category):
            return {'c0': SimpleNamespace(cell_id='c0', alive=True)}

        return SimpleNamespace(cell_infos=cell_infos)

    def dynamic_worker_provider(self, *, pool_ids):
        world = _WORLD_MODULE.WORLD
        return SimpleNamespace(
            get_worker_infos=lambda *, cell_ids: [[SimpleNamespace(name=f'w{r}') for r in range(world.size)]],
            get_handles_of_worker_infos=lambda infos: {i.name: FakeWorkerHandle(world, int(i.name[1:]))
                                                       for i in infos},
        )


class FakeController:
    """The TrainerController handle the orchestration loop drives."""

    def __init__(self):
        self.world = _WORLD_MODULE.WORLD

    async def train(self, rollout_id, rollout_data_pack, external_data=None):
        results = []
        for rank, worker in enumerate(self.world.workers):
            with self.world.as_rank(rank):
                results.append(worker.train(rollout_id, rollout_data_pack[rank], external_data=external_data))
        return results

    async def update_weights(self, info, rollout_id=None):
        outputs = []
        for rank, worker in enumerate(self.world.workers):
            with self.world.as_rank(rank):
                outputs.append(worker.update_weights(info=info, debug_weight_update_id='u',
                                                     rollout_id=rollout_id))
        return outputs[0]


class FakeRolloutExecutor:
    def __init__(self):
        self.world = _WORLD_MODULE.WORLD

    async def get(self, rollout_id):
        return self.world.packs[rollout_id]

    async def set_weight_version(self, version, trainer_model_id=None):
        self.world.weight_versions.append(version)


class FakeInferenceController:
    pass


class FakeWorld:
    def __init__(self, *, backend, size, steps, weight_decay=0.0):
        self.backend, self.size, self.weight_decay = backend, size, weight_decay
        self.packs = steps
        self.workers = []
        self.forward_calls = {}
        self.fb_calls = []
        self.megatron_num_rollouts = []
        self.fsdp_normalizers = []
        self.weight_versions = []
        self.sync_broadcasts = 0
        self.worker_broadcasts = 0
        self.iteration_configs = 0
        self.poison_zero_loss = False
        self.poison_witness = False
        self.poison_params_at_step = None
        self.spec = None

    @staticmethod
    def initial_params():
        return [FakeParam([1.0, 2.0])]

    def as_rank(self, rank):
        world = self

        class _Rank:
            def __enter__(self):
                self.saved = dict(_CURRENT)
                _CURRENT.update(rank=rank, world=world.size)

            def __exit__(self, *exc):
                _CURRENT.update(self.saved)

        return _Rank()

    def spawn(self, spec):
        import importlib

        self.spec = spec
        module_name, _, class_name = spec.worker_class.rpartition('.')
        cls = getattr(importlib.import_module(module_name), class_name)
        specs = sys.modules['miles.ray.specs.train']
        env = specs.compute_trainer_env_vars(spec.args)
        for rank in range(self.size):
            with patch.dict(os.environ, env), self.as_rank(rank):
                worker = cls(args=spec.args, world_size=self.size, rank=rank, role='actor', cell_index=0)
                worker.init(spec.args, 'actor', ckpt_load_config=None, with_ref=False)

    def params(self, rank=0):
        worker = self.workers[rank]
        chunk = worker.model[0] if isinstance(worker.model, list) else worker.model
        return [p.tolist() for p in chunk.parameters()]


_WORLD_MODULE = ModuleType('miles_fake_world')
exec(compile(_WORLD_SRC, 'miles_fake_world.py', 'exec'), vars(_WORLD_MODULE))
for _name, _value in dict(FakeChunk=FakeChunk, FakeOptimizer=FakeOptimizer, FakeScheduler=FakeScheduler,
                          FakeLoss=FakeLoss, FakeRunner=FakeRunner, FakeCapability=FakeCapability,
                          FakeController=FakeController, FakeRolloutExecutor=FakeRolloutExecutor,
                          FakeInferenceController=FakeInferenceController, FakeTensor=FakeTensor).items():
    setattr(_WORLD_MODULE, _name, _value)

_FAKE_SOURCES = (
    ('miles.backends.training_utils.types', _TYPES_SRC),
    ('miles.backends.training_utils.data.rollout', _ROLLOUT_SRC),
    ('miles.backends.training_utils.loss.objective', _OBJECTIVE_SRC),
    ('miles.backends.megatron_utils.model', _MEGATRON_MODEL_SRC),
    ('miles.backends.megatron_utils.actor', _MEGATRON_ACTOR_SRC),
    ('miles.backends.training_utils.torch_native.actor', _TORCH_NATIVE_SRC),
    ('miles.backends.fsdp_utils.actor', _FSDP_ACTOR_SRC),
    ('miles.ray.specs.train', _SPECS_SRC),
    ('miles.utils.orchestration_utils', _ORCH_SRC),
    ('miles.ray.placement_group', _PLACEMENT_SRC),
)


def _fake_miles_modules(root):
    """Materialize the fake Miles tree as file-backed modules under ``root``."""
    modules = {'miles_fake_world': _WORLD_MODULE, **_fake_torch()}
    for package in ('miles', 'miles.ray', 'miles.ray.specs', 'miles.utils', 'miles.backends',
                    'miles.backends.training_utils', 'miles.backends.training_utils.data',
                    'miles.backends.training_utils.loss', 'miles.backends.training_utils.torch_native',
                    'miles.backends.megatron_utils', 'miles.backends.fsdp_utils'):
        pkg = ModuleType(package)
        pkg.__path__ = []
        modules[package] = pkg
    modules['miles.backends.megatron_utils.optimizer_utils'] = SimpleNamespace(
        is_chunked_optimizer_state_offload_enabled=lambda args: False)
    with patch.dict(sys.modules, modules):
        for name, source in _FAKE_SOURCES:
            path = Path(root) / (name.replace('.', '_') + '.py')
            path.write_text(textwrap.dedent(source))
            module = ModuleType(name)
            module.__file__ = str(path)
            sys.modules[name] = module
            exec(compile(path.read_bytes(), str(path), 'exec', dont_inherit=True), vars(module))
            modules[name] = module
        train_path = Path(root) / 'miles_train_script.py'
        train_path.write_text(textwrap.dedent(_TRAIN_SCRIPT_SRC))
        script = ModuleType('miles_train_script')
        script.__file__ = str(train_path)
        exec(compile(train_path.read_bytes(), str(train_path), 'exec', dont_inherit=True), vars(script))
        modules['miles_train_script'] = script
    return modules


def _fake_coordinator(modules):
    return miles._Modules({name: modules[name] for name in (
        'miles.ray.placement_group', 'miles.ray.specs.train', 'miles.utils.orchestration_utils',
        'miles.backends.training_utils.types')})


class Config:
    """Union of the Miles OrchestratorConfig / TrainerConfig fields the adapter reads."""

    def __init__(self, *, train_backend='megatron', gpus=1, steps=4, backend_cfg=None, **overrides):
        self.train_backend = train_backend
        self.advantage_estimator = 'grpo'
        self.loss_type = 'policy_loss'
        self.compute_advantages_and_returns = True
        for name in ('use_critic', 'fully_async', 'use_opd', 'debug_rollout_only', 'debug_train_only', 'multi_lora',
                     'rollout_external', 'indep_dp', 'use_fault_tolerance', 'use_dynamic_global_batch_size',
                     'use_rollout_logprobs', 'get_mismatch_metrics', 'keep_old_actor', 'use_tis',
                     'use_routing_replay', 'use_rollout_routing_replay', 'use_rollout_entropy',
                     'true_on_policy_mode', 'log_correct_samples', 'use_kl_loss', 'use_opsm',
                     'enable_mtp_training', 'use_sampling_support_replay', 'check_weight_update_equal', 'ci_test',
                     'skip_actor_forward_only', 'enable_witness', 'enable_sample_ownership_checker',
                     'debug_disable_optimizer', 'reset_optimizer_states', 'use_dynamic_batch_size'):
            setattr(self, name, False)
        for name in ('debug_exit_after_rollout', 'trainer_controller_addrs', 'num_steps_per_rollout',
                     'rollout_data_postprocess_path', 'custom_model_provider_path',
                     'custom_megatron_before_train_step_hook_path', 'custom_megatron_before_log_prob_hook_path',
                     'dumper_source_patcher_config_train', 'custom_pg_loss_reducer_function_path',
                     'worker_comm_backend', 'max_tokens_per_gpu'):
            setattr(self, name, None)
        self.lora_rank = 0
        self.start_rollout_id = 0
        self.num_rollout = steps
        self.cluster_backend = 'ray'
        self.deploy_component = 'all'
        self.colocate = True
        self.offload_rollout = True  # Miles' colocate default: engines release weights between syncs
        self.offload_train = True  # Miles' colocate default: actor pauses GPU allocations on sleep()
        self.rollout_batch_size = 2
        self.n_samples_per_prompt = 2
        self.global_batch_size = 4
        self.kl_coef = 0.0
        self.entropy_coef = 0.0
        self.hf_checkpoint = '/models/Qwen3-0.6B'
        self.qkv_format = 'thd'
        self.train_env_vars = {}
        self.trainer_role = 'actor'
        self.trainer_id = 'actor'
        self.raw_megatron = SimpleNamespace(trainers=[SimpleNamespace(role='actor', trainer_id='actor')])
        self.backend = SimpleNamespace(micro_batch_size=2, calculate_per_token_loss=False,
                                       pipeline_model_parallel_size=1, context_parallel_size=1,
                                       expert_model_parallel_size=1, hidden_dropout=0.0, attention_dropout=0.0,
                                       load=None) if backend_cfg is None else backend_cfg
        self.gpus = gpus
        for key, value in overrides.items():
            setattr(self, key, value)

    def model_copy(self, *, update):
        out = Config.__new__(Config)
        out.__dict__.update(self.__dict__)
        out.__dict__.update(update)
        return out


def _scaling(gpus=1, nodes=1, *, hidden_dropout=0.0, attention_dropout=0.0):
    raw_megatron = SimpleNamespace(
        base_args={'hidden_dropout': hidden_dropout, 'attention_dropout': attention_dropout},
        trainers=[],
    )
    return SimpleNamespace(actor_num_nodes=nodes, actor_num_gpus_per_node=gpus, raw_megatron=raw_megatron)


def _sample(adv, sid):
    """One response with two loss-masked tokens and a constant per-token advantage."""
    return dict(adv=FakeTensor([adv, adv]), mask=FakeTensor([1.0, 1.0]), sid=sid)


def _rank_pack(advantages, prefix):
    rows = [_sample(a, f'{prefix}{i}') for i, a in enumerate(advantages)]
    return dict(
        total_lengths=[6] * len(rows), response_lengths=[2] * len(rows), tokens=[[1] * 6 for _ in rows],
        loss_masks=[r['mask'] for r in rows], raw_advantages=[r['adv'] for r in rows],
        sample_ids=[r['sid'] for r in rows],
    )


# Step 0: all-zero (stationary: fresh optimizer, zero momentum, no decay).
# Step 1: mixed rows, both microbatches nonzero. Step 2: all-zero with momentum
# (parameters move). Step 3: one mixed and one all-zero microbatch.
_DEFAULT_STEPS = ([0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0])


def _packs(step_advantages, size=1):
    per_rank = len(step_advantages[0]) // size
    return [[_rank_pack(adv[r * per_rank:(r + 1) * per_rank], f's{s}r{r}_') for r in range(size)]
            for s, adv in enumerate(step_advantages)]


class _Harness(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.modules = _fake_miles_modules(self.root)
        self.model = self.model_dir(_VALID_QWEN3_CONFIG)
        _miles_schedule._BUILT.clear()
        for name in ('AkavionMilesMegatronActor', 'AkavionMilesFSDPActor'):
            vars(_miles_schedule).pop(name, None)

    def model_dir(self, config_bytes):
        directory = Path(tempfile.mkdtemp(dir=self.root, prefix='model-'))
        (directory / 'config.json').write_bytes(config_bytes)
        return str(directory)

    def tearDown(self):
        _miles_schedule._BUILT.clear()
        for name in ('AkavionMilesMegatronActor', 'AkavionMilesFSDPActor'):
            vars(_miles_schedule).pop(name, None)
        _WORLD_MODULE.WORLD = None
        self._temp.cleanup()

    def run_arm(self, selector, *, backend, steps=_DEFAULT_STEPS, size=1, weight_decay=0.0,
                world_setup=None, worker_modules=None, **config):
        config.setdefault('hf_checkpoint', self.model)
        cfg = Config(train_backend=backend, gpus=size, steps=len(steps), **config)
        world = _WORLD_MODULE.WORLD = FakeWorld(backend=backend, size=size, steps=_packs(steps, size),
                                                weight_decay=weight_decay)
        if world_setup is not None:
            world_setup(world)
        orch = self.modules['miles.utils.orchestration_utils']
        startup = orch.ArgvOrchestratorStartupInfo(args=cfg, all_args=_scaling(size))
        placement = self.modules['miles.ray.placement_group']
        originals = (placement.create_components, placement.update_weights,
                     vars(self.modules['miles.ray.specs.train'].TrainerSpec)['create'])
        script = self.modules['miles_train_script']
        path = self.root / f'sdk-{len(list(self.root.iterdir()))}'
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, self.modules))
            stack.enter_context(patch.object(miles, '_coordinator_modules',
                                             return_value=_fake_coordinator(self.modules)))
            stack.enter_context(patch.object(_miles_schedule, 'admit_worker_modules',
                                             return_value=worker_modules or {}))

            @akavion.optimize(strategy=selector, adapter='miles', run_dir=path)
            def entry(startup_info):
                return asyncio.run(script.train(startup_info, disposer=None))

            error = None
            try:
                entry(startup)
            except BaseException as exc:
                error = exc
        report = json.loads((path / 'cpp-run.json').read_text()) if (path / 'cpp-run.json').exists() else None
        # Every coordinator hook is restored on success and on failure.
        self.assertEqual((placement.create_components, placement.update_weights,
                          vars(self.modules['miles.ray.specs.train'].TrainerSpec)['create']), originals)
        self.assertIs(script.create_components, placement.create_components)
        self.assertIs(script.update_weights, placement.update_weights)
        self.assertFalse(any(k.startswith('AKAVION_MILES') for k in os.environ))
        return world, report, error


class Admission(_Harness):
    def test_recipe_admits_megatron_and_fsdp_single_node_and_refuses_unknown_capabilities(self):
        plan_all = json.loads(_FakeNative.local_strategy(ARMS['E']))
        for backend in ('megatron', 'fsdp'):
            for gpus in (1, 2, 4, 8):
                cfg = Config(train_backend=backend, gpus=gpus, hf_checkpoint=self.model)
                facts = miles._admit_recipe(cfg, _scaling(gpus), plan_all, cfg.raw_megatron.trainers)
                self.assertEqual((facts['backend'], facts['world'], facts['horizon'], facts['resident']),
                                 (backend, gpus, 4, False))

        cases = (
            (dict(use_critic=True), {}, 'miles_recipe_unsupported'),
            (dict(train_backend='torchtitan'), {}, 'miles_recipe_unsupported'),
            (dict(advantage_estimator='ppo'), {}, 'miles_recipe_unsupported'),
            (dict(fully_async=True), {}, 'miles_recipe_unsupported'),
            (dict(lora_rank=8), {}, 'miles_recipe_unsupported'),
            (dict(start_rollout_id=3), {}, 'fresh_horizon_required'),
            (dict(num_rollout=None), {}, 'fresh_horizon_required'),
            (dict(colocate=False), {}, 'miles_placement_unsupported'),
            (dict(cluster_backend='kubernetes'), {}, 'miles_placement_unsupported'),
            ({}, dict(nodes=2), 'miles_actor_topology'),
            ({}, dict(gpus=3), 'miles_actor_topology'),
            (dict(global_batch_size=2), {}, 'miles_recipe_unsupported'),
            (dict(kl_coef=0.1), {}, 'miles_recipe_unsupported'),
            (dict(keep_old_actor=True), {}, 'miles_recipe_unsupported'),
        )
        for overrides, scaling, reason in cases:
            cfg = Config(**overrides)
            with self.subTest(overrides=overrides, scaling=scaling), \
                    patch.object(miles, 'load_model_config_bytes') as reader, self.assertRaisesRegex(Refusal, reason):
                miles._admit_recipe(cfg, _scaling(**scaling), plan_all, cfg.raw_megatron.trainers)
            reader.assert_not_called()

        for plan_name in ('C', 'D'):
            plan = json.loads(_FakeNative.local_strategy(ARMS[plan_name]))
            for overrides in (dict(use_kl_loss=True), dict(entropy_coef=0.01)):
                cfg = Config(**overrides)
                with self.subTest(plan=plan_name, overrides=overrides), \
                        self.assertRaisesRegex(Refusal, 'miles_kl_or_entropy_blocks_elision'):
                    miles._admit_recipe(cfg, _scaling(), plan, cfg.raw_megatron.trainers)
        # Baseline does not require the single-optimizer-step geometry.
        baseline = json.loads(_FakeNative.local_strategy('local/baseline@1'))
        cfg = Config(global_batch_size=2, use_kl_loss=True, hf_checkpoint=self.model)
        miles._admit_recipe(cfg, _scaling(), baseline, cfg.raw_megatron.trainers)

        for bad in (b'not json',
                    json.dumps({'model_type': 'qwen3', 'architectures': ['Qwen3ForCausalLM'], 'num_experts': 8}).encode(),
                    json.dumps({'model_type': 'qwen3', 'architectures': ['Qwen3ForCausalLM'],
                                'attention_dropout': 0.1}).encode(),
                    json.dumps({'model_type': 'qwen2_moe', 'architectures': ['Qwen2MoeForCausalLM']}).encode()):
            cfg = Config(hf_checkpoint=self.model_dir(bad))
            with self.subTest(model=bad[:40]), self.assertRaisesRegex(Refusal, 'miles_model_config_unsupported'):
                miles._admit_recipe(cfg, _scaling(), plan_all, cfg.raw_megatron.trainers)

    def test_worker_args_admission(self):
        plan = json.loads(_FakeNative.local_strategy(ARMS['E']))
        with patch.dict(sys.modules, self.modules):
            for backend in ('megatron', 'fsdp'):
                _miles_schedule.admit_worker_args(Config(train_backend=backend), 'actor', plan, backend)
            for overrides, reason in (
                    (dict(backend_cfg=SimpleNamespace(micro_batch_size=2, calculate_per_token_loss=True)),
                     'miles_recipe_unsupported'),
                    (dict(backend_cfg=SimpleNamespace(micro_batch_size=2, pipeline_model_parallel_size=2)),
                     'miles_actor_topology'),
                    (dict(backend_cfg=SimpleNamespace(micro_batch_size=2, hidden_dropout=0.1)),
                     'miles_recipe_unsupported'),
                    (dict(qkv_format='bshd'), 'miles_recipe_unsupported'),
                    (dict(use_kl_loss=True), 'miles_kl_or_entropy_blocks_elision'),
                    (dict(use_critic=True), 'miles_schedule_worker')):
                with self.subTest(overrides=overrides), self.assertRaisesRegex(Refusal, reason):
                    _miles_schedule.admit_worker_args(Config(**overrides), 'actor', plan, 'megatron')
            # FSDP admits per-token losses: its normaliser is locked explicitly.
            per_token = Config(train_backend='fsdp')
            per_token.backend.calculate_per_token_loss = True
            _miles_schedule.admit_worker_args(per_token, 'actor', plan, 'fsdp')

    def test_source_and_loaded_method_mismatch_detection(self):
        body = (b'import functools\n'
                b'def deco(fn):\n    @functools.wraps(fn)\n    def wrapper(*a, **k):\n        return fn(*a, **k)\n'
                b'    return wrapper\n'
                b'class X:\n    @deco\n    def update(self):\n        return 123\n'
                b'    @classmethod\n    def create(cls):\n        return cls()\n')
        path = self.root / 'm.py'
        path.write_bytes(body)
        module = ModuleType('m')
        module.__file__ = str(path)
        exec(compile(body, str(path), 'exec', dont_inherit=True), vars(module))
        expected = _miles_slime_common.digest(body)
        _miles_schedule.verify_miles_module(module, expected, ('X.update', 'X.create'))
        module.X.update = lambda self: 123
        with self.assertRaisesRegex(Refusal, 'miles_loaded_method_mismatch'):
            _miles_schedule.verify_miles_module(module, expected, ('X.update',))
        path.write_text('pass')
        with self.assertRaisesRegex(Refusal, 'miles_source_mismatch'):
            _miles_schedule.verify_miles_module(module, expected)

    def test_coordinator_and_worker_verification_against_pinned_digest_tables(self):
        modules = dict(self.modules, ray=ModuleType('ray'))
        modules['miles.ray.train.group'] = self._module_from('miles.ray.train.group', '''
            class TrainerController:
                async def train(self, rollout_id, pack, external_data=None):
                    return []
                async def update_weights(self, info, rollout_id=None):
                    return None
                async def _update_weights_on_first_alive_cell(self, info, *, debug_weight_update_id, rollout_id):
                    return None
        ''')
        modules['miles.ray.train.cell'] = self._module_from('miles.ray.train.cell', '''
            class TrainerCell:
                async def execute(self, fn_name, **kwargs):
                    return []
                async def _execute_raw(self, fn_name, compute_kwargs):
                    return []
        ''')
        modules['miles.ray.train_actor'] = self._module_from('miles.ray.train_actor', 'class TrainRayActor: pass\n')
        placement = modules['miles.ray.placement_group']
        placement.attach_trainers_to_rollout = None
        placement.create_training_model = None
        extra = self._module_from('miles_placement_extra', '''
            async def attach_trainers_to_rollout(args, rollout_executor, actor_model):
                return None
            async def create_training_model(*, handle, trainer_id, request, requested_start_rollout_id, resumed):
                return None
        ''')
        # Merge the extra functions into a single file-backed placement module.
        merged = Path(placement.__file__).read_text() + Path(extra.__file__).read_text()
        placement = self._module_from('miles.ray.placement_group', merged)
        modules['miles.ray.placement_group'] = placement
        digests = {name: _miles_slime_common.digest(Path(modules[name].__file__).read_bytes())
                   for name in miles.COORDINATOR_DIGESTS}
        with patch.dict(sys.modules, modules), patch.dict(miles.COORDINATOR_DIGESTS, digests):
            mods = miles._coordinator_modules()
            self.assertIs(mods.placement_group, placement)
            placement.update_weights = lambda *a, **k: None
            with self.assertRaisesRegex(Refusal, 'miles_loaded_method_mismatch'):
                miles._coordinator_modules()
        with patch.dict(sys.modules, modules), self.assertRaisesRegex(Refusal, 'miles_source_mismatch'):
            miles._coordinator_modules()

        worker_digests = {name: _miles_slime_common.digest(Path(self.modules[name].__file__).read_bytes())
                          for name in _miles_schedule.WORKER_DIGESTS if name in self.modules}
        worker_modules = dict(self.modules, **{'miles.ray.train_actor': modules['miles.ray.train_actor']})
        worker_digests['miles.ray.train_actor'] = digests['miles.ray.train_actor']
        worker_modules['miles.backends.training_utils.loss.hub.losses'] = self._module_from(
            'miles.backends.training_utils.loss.hub.losses', '''
            def policy_loss_function(args, batch, logits, sum_of_sample_mean):
                return None
            def get_loss_function(args, loss_fn=None):
                return policy_loss_function
        ''')
        worker_digests['miles.backends.training_utils.loss.hub.losses'] = _miles_slime_common.digest(
            Path(worker_modules['miles.backends.training_utils.loss.hub.losses'].__file__).read_bytes())
        worker_modules['miles.backends.training_utils.torch_native.step_runner'] = self._module_from(
            'miles.backends.training_utils.torch_native.step_runner', '''
            class LinearStepRunner:
                def forward_only_step(self, batches, compute):
                    return []
                def forward_backward_step(self, batches, loss_closure):
                    return []
                def zero_grad(self):
                    pass
                def apply_step(self):
                    pass
        ''')
        worker_digests['miles.backends.training_utils.torch_native.step_runner'] = _miles_slime_common.digest(
            Path(worker_modules['miles.backends.training_utils.torch_native.step_runner'].__file__).read_bytes())
        with patch.dict(sys.modules, worker_modules), patch.dict(_miles_schedule.WORKER_DIGESTS, worker_digests):
            for backend in ('megatron', 'fsdp'):
                _miles_schedule.admit_worker_modules(backend)
            actor = worker_modules['miles.backends.megatron_utils.actor']
            original = actor.MegatronTrainRayActor._train_actor
            try:
                actor.MegatronTrainRayActor._train_actor = lambda self, *a: None
                with self.assertRaisesRegex(Refusal, 'miles_loaded_method_mismatch'):
                    _miles_schedule.admit_worker_modules('megatron')
            finally:
                actor.MegatronTrainRayActor._train_actor = original
            # A rebound module alias (not the verified function) refuses too.
            with patch.object(actor, 'train', lambda *a, **k: None), \
                    self.assertRaisesRegex(Refusal, 'miles_loaded_method_mismatch'):
                _miles_schedule.admit_worker_modules('megatron')

    def _module_from(self, name, source):
        path = self.root / (name.replace('.', '_') + '.py')
        path.write_text(textwrap.dedent(source))
        module = ModuleType(name)
        module.__file__ = str(path)
        with patch.dict(sys.modules, self.modules):
            exec(compile(path.read_bytes(), str(path), 'exec', dont_inherit=True), vars(module))
        return module

    def test_importing_adapter_modules_does_not_import_miles(self):
        import subprocess

        code = ('import sys, akavion.miles, akavion._miles_schedule as s; '
                'assert not any(m == "miles" or m.startswith("miles.") for m in sys.modules), "miles imported"; '
                'print(s.WORKER_CLASS_PATHS["fsdp"])')
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        out = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), 'akavion._miles_schedule.AkavionMilesFSDPActor')


class Schedule(_Harness):
    def _baseline(self, backend, **kwargs):
        world, report, error = self.run_arm(ARMS['B'], backend=backend, **kwargs)
        self.assertIsNone(error)
        return world, report

    def test_arms_b_c_d_e_on_megatron_and_fsdp_are_bitwise_baseline_exact(self):
        for backend in ('megatron', 'fsdp'):
            base_world, base_report = self._baseline(backend)
            self.assertEqual(base_report['status'], 'complete')
            self.assertEqual(base_report['completed_steps'], 4)
            self.assertEqual(base_report['miles']['backend'], backend)
            self.assertEqual(base_report['miles']['counters'], {})
            self.assertEqual(base_world.forward_calls, {'': 4})
            self.assertEqual(base_world.sync_broadcasts, 4)
            self.assertEqual(type(base_world.workers[0]).__module__, f'miles.backends.{backend}_utils.actor')
            baseline_params = base_world.params()
            self.assertNotEqual(baseline_params, [[1.0, 2.0]])

            for arm in ('C', 'D', 'E'):
                with self.subTest(backend=backend, arm=arm):
                    world, report, error = self.run_arm(ARMS[arm], backend=backend)
                    self.assertIsNone(error)
                    self.assertEqual(report['status'], 'complete')
                    self.assertEqual(report['completed_steps'], 4)
                    self.assertEqual(world.params(), baseline_params)
                    self.assertEqual(type(world.workers[0]).__module__, 'akavion._miles_schedule')
                    counters = report['miles']['counters']
                    rf = arm in ('C', 'E')
                    we = arm in ('D', 'E')
                    rp = arm in ('C', 'E')
                    # Rescore fusion removes every standalone actor log-prob forward.
                    self.assertEqual(world.forward_calls.get('', 0), 0 if rf else 4)
                    self.assertEqual(counters['rescore_forwards_elided'], 4 if rf else 0)
                    self.assertEqual(counters['policy_steps'], 4)
                    # Steps 0 and 2 are all-zero windows. Packing removes every zero row (13);
                    # unpacked elision only removes all-zero microbatches (10 rows, 3 windows).
                    self.assertEqual(counters['all_zero_windows'], 2)
                    self.assertEqual(counters['witness_rows'], 13 if rp else 10)
                    self.assertEqual(counters['probe_windows'], 4 if rp else 3)
                    self.assertEqual(counters['probe_failures'], 0)
                    if we:
                        self.assertEqual(counters['elided_witness_rows'], counters['witness_rows'])
                        self.assertEqual(counters['witness_forwards'], 0)
                        self.assertEqual(world.forward_calls.get('akavion_witness_', 0), 0)
                    else:
                        self.assertEqual(counters['elided_witness_rows'], 0)
                        self.assertEqual(world.forward_calls['akavion_witness_'], 4)
                        self.assertEqual(counters['witness_forwards'], 4)
                    trained = world.fb_calls
                    if rp:
                        # Only nonzero-advantage rows reach gradient microbatches, packed in order.
                        self.assertEqual(counters['gradient_rows'], 3)
                        self.assertIn(['s1r0_0', 's1r0_3'], trained)
                        self.assertIn(['s3r0_1'], trained)
                    else:
                        # Unpacked elision keeps mixed microbatches intact and drops all-zero ones.
                        self.assertEqual(counters['gradient_rows'], 6)
                        self.assertIn(['s3r0_0', 's3r0_1'], trained)
                    if arm in ('D', 'E'):
                        # Colocated engines release their weights between syncs: never elide.
                        self.assertEqual((counters['sync_calls'], counters['initial_syncs_elided'],
                                          counters['stationary_sync_skips'], counters['mutated_syncs']),
                                         (4, 0, 0, 4))
                        self.assertFalse(report['miles']['weights_resident'])
                    else:
                        self.assertEqual(counters['sync_calls'], 0)
                    self.assertEqual(world.sync_broadcasts, 4)

    def test_fast_weight_sync_elides_stationary_syncs_with_resident_weights(self):
        for backend in ('megatron', 'fsdp'):
            base_world, _ = self._baseline(backend, offload_rollout=False, offload_train=False)
            for arm in ('D', 'E'):
                with self.subTest(backend=backend, arm=arm):
                    world, report, error = self.run_arm(
                        ARMS[arm], backend=backend, offload_rollout=False, offload_train=False)
                    self.assertIsNone(error)
                    counters = report['miles']['counters']
                    self.assertEqual(world.params(), base_world.params())
                    # Initial step-0 sync is never elided on Miles (SGLang starts at
                    # version "default" which assert_samples_weight_version_sane rejects).
                    # Step 0 is an all-zero window with zero momentum: provably stationary.
                    # Step 2 is all-zero but momentum moves the weights: broadcast.
                    self.assertEqual((counters['sync_calls'], counters['initial_syncs_elided'],
                                      counters['stationary_sync_skips'], counters['mutated_syncs']),
                                     (4, 0, 1, 3))
                    self.assertEqual(world.sync_broadcasts, 3)
                    # The rollout side's version bookkeeping is preserved on every elided sync.
                    self.assertEqual(len(world.weight_versions), 4)

    def test_weight_decay_moves_all_zero_steps_and_forces_broadcasts(self):
        for backend in ('megatron', 'fsdp'):
            base_world, _ = self._baseline(backend, offload_rollout=False, offload_train=False, weight_decay=0.5)
            world, report, error = self.run_arm(
                ARMS['E'], backend=backend, offload_rollout=False, offload_train=False, weight_decay=0.5)
            self.assertIsNone(error)
            self.assertEqual(world.params(), base_world.params())
            counters = report['miles']['counters']
            self.assertEqual(counters['stationary_sync_skips'], 0)
            # Every all-zero step still runs the exact optimizer and scheduler step.
            self.assertEqual(world.workers[0].optimizer.steps, base_world.workers[0].optimizer.steps)

    def test_normalizer_is_locked_to_the_original_full_batch(self):
        world, _, error = self.run_arm(ARMS['C'], backend='megatron')
        self.assertIsNone(error)
        self.assertTrue(world.megatron_num_rollouts)
        self.assertTrue(all(value == [4] for value in world.megatron_num_rollouts))

        def per_token():
            return SimpleNamespace(micro_batch_size=2, calculate_per_token_loss=True, load=None)

        base_world, _, error = self.run_arm(ARMS['B'], backend='fsdp', backend_cfg=per_token())
        self.assertIsNone(error)
        full = set(base_world.fsdp_normalizers)
        self.assertEqual(full, {8.0})  # 4 rows x 2 loss tokens per step
        for arm in ('C', 'D', 'E'):
            with self.subTest(arm=arm):
                world, _, error = self.run_arm(ARMS[arm], backend='fsdp', backend_cfg=per_token())
                self.assertIsNone(error)
                self.assertEqual(world.params(), base_world.params())
                # Packed or elided microbatches never shrink the per-token normaliser.
                self.assertEqual(set(world.fsdp_normalizers), full)

    def test_all_zero_step_advances_optimizer_and_scheduler_exactly_like_baseline(self):
        steps = ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
        for backend in ('megatron', 'fsdp'):
            base_world, _ = self._baseline(backend, steps=steps)
            for arm in ('C', 'D', 'E'):
                with self.subTest(backend=backend, arm=arm):
                    world, report, error = self.run_arm(ARMS[arm], backend=backend, steps=steps)
                    self.assertIsNone(error)
                    base_worker, worker = base_world.workers[0], world.workers[0]
                    self.assertEqual(worker.optimizer.steps, base_worker.optimizer.steps)
                    scheduler = 'opt_param_scheduler' if backend == 'megatron' else 'lr_scheduler'
                    self.assertEqual(getattr(worker, scheduler).increments,
                                     getattr(base_worker, scheduler).increments)
                    self.assertEqual(report['miles']['counters']['all_zero_windows'], 2)
                    self.assertEqual(report['miles']['counters']['gradient_rows'], 0)

    def test_probe_failure_refuses_and_records_failed_run(self):
        def poison(world):
            world.poison_zero_loss = True

        for backend in ('megatron', 'fsdp'):
            with self.subTest(backend=backend):
                world, report, error = self.run_arm(ARMS['E'], backend=backend, world_setup=poison)
                self.assertIsInstance(error, Refusal)
                self.assertEqual(error.reason, 'miles_probe_failed')
                self.assertEqual(report['status'], 'failed')
                self.assertEqual(report['miles']['completed_steps'], 0)

    def test_nonfinite_witness_advantage_and_parameter_refusals(self):
        def poison_witness(world):
            world.poison_witness = True

        world, report, error = self.run_arm(ARMS['C'], backend='fsdp', world_setup=poison_witness)
        self.assertEqual(getattr(error, 'reason', None), 'miles_nonfinite_witness_logprobs')
        self.assertEqual(report['status'], 'failed')

        nan_steps = ([1.0, float('nan'), 0.0, 0.0],)
        for backend in ('megatron', 'fsdp'):
            world, report, error = self.run_arm(ARMS['D'], backend=backend, steps=nan_steps)
            self.assertEqual(getattr(error, 'reason', None), 'miles_nonfinite_advantages')
            self.assertEqual(report['status'], 'failed')

        def nan_params(world):
            world.initial_params = lambda: [FakeParam([float('nan'), 1.0])]

        for backend in ('megatron', 'fsdp'):
            world, report, error = self.run_arm(ARMS['D'], backend=backend, world_setup=nan_params,
                                                steps=([0.0, 0.0, 0.0, 0.0],))
            self.assertEqual(getattr(error, 'reason', None), 'miles_nonfinite_parameters')
            self.assertEqual(report['status'], 'failed')

    def test_worker_source_mismatch_refuses_before_training(self):
        for backend in ('megatron', 'fsdp'):
            with self.subTest(backend=backend), patch.object(
                    _miles_schedule, 'admit_worker_args',
                    side_effect=Refusal('UNSUPPORTED', 'miles_source_mismatch')):
                world, report, error = self.run_arm(ARMS['E'], backend=backend)
            self.assertEqual(getattr(error, 'reason', None), 'miles_source_mismatch')
            self.assertEqual(world.fb_calls, [])
            self.assertEqual(world.forward_calls, {})
            self.assertEqual(world.sync_broadcasts, 0)
            self.assertEqual(report['status'], 'failed')
            # A refused worker cannot train even if driven directly.
            with patch.dict(sys.modules, self.modules), self.assertRaisesRegex(Refusal, 'miles_source_mismatch'):
                world.workers[0].train(0, world.packs[0][0])

    def test_entrypoint_without_startup_info_or_components_refuses(self):
        cfg = Config()
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, self.modules))
            stack.enter_context(patch.object(miles, '_coordinator_modules',
                                             return_value=_fake_coordinator(self.modules)))
            path = self.root / 'sdk-x'

            @akavion.optimize(strategy=ARMS['B'], adapter='miles', run_dir=path)
            def entry(config):
                return config

            with self.assertRaisesRegex(Refusal, 'miles_startup_info_required'):
                entry(cfg)

    def test_dp_padding_uses_a_synthetic_zero_row_never_a_real_row(self):
        pack = _rank_pack([1.0, 1.0, -1.0, 1.0], 'x')
        pack['advantages'] = list(pack['raw_advantages'])
        fake = _fake_torch()
        torch, dist = fake['torch'], fake['torch.distributed']
        torch.tensor = lambda values, dtype=None, device=None: FakeTensor(values)
        torch.int64 = 'int64'
        torch.device = lambda name: name
        dist.is_initialized = lambda: True
        dist.get_world_size = lambda group=None: 2
        dist.ReduceOp = SimpleNamespace(MAX='max')

        remote = iter((2, 0))  # another rank: two microbatches, no zero-advantage rows

        def all_reduce(tensor, op=None, group=None):
            tensor._data[0] = max(tensor._data[0], next(remote))

        dist.all_reduce = all_reduce
        with patch.dict(sys.modules, fake):
            view = _miles_schedule._RowView(pack)
            plan = _miles_schedule._ScheduleMixin._akavion_plan(
                SimpleNamespace(_akavion=SimpleNamespace(plan={'zero_advantage_row_packing': True})),
                view, [[0, 1], [2, 3]], lengths=pack['total_lengths'], micro_batch_size=4, max_tokens=None)
        self.assertEqual(plan['zero'], [])
        self.assertEqual(plan['mbs'], [[0, 1, 2, 3], [4]])
        self.assertEqual((plan['all_zero'], plan['padded'], plan['any_zero']), (False, 1, False))
        self.assertEqual(view.data['advantages'][4].tolist(), [0.0, 0.0])
        self.assertEqual(len(pack['advantages']), 4)  # the customer's rollout dict is not mutated
        self.assertEqual(_miles_schedule._chunk_rows([0, 1, 2], [3, 3, 3], micro_batch_size=2, max_tokens=None),
                         [[0, 1], [2]])
        self.assertEqual(_miles_schedule._chunk_rows([0, 1, 2], [3, 3, 3], micro_batch_size=None, max_tokens=6),
                         [[0, 1], [2]])


class StartupAndTelemetry(_Harness):
    def test_bad_dashboard_credentials_do_not_disable_local_optimizations(self):
        bad_token = self.root / 'bad-token'
        bad_token.write_text('wrong-token', encoding='ascii')
        bad_token.chmod(0o600)
        with patch.dict(os.environ, {'AKAVION_TOKEN_FILE': str(bad_token)}), \
                patch('akavion._usage.verify_startup_access',
                      side_effect=AssertionError('local optimization must not verify platform access')):
            world, report, error = self.run_arm(ARMS['E'], backend='megatron')
        self.assertIsNone(error)
        self.assertEqual(report['status'], 'complete')
        self.assertEqual(report['miles']['completed_steps'], 4)
        self.assertEqual(report['miles']['counters']['rescore_forwards_elided'], 4)
        self.assertEqual(type(world.workers[0]).__module__, 'akavion._miles_schedule')

    def test_p0_p1_review_regressions(self):
        # 2. P1 #2: _RowView extends and compacts tensor-valued per-sample keys (rollout_mask_sums).
        with patch.dict(sys.modules, _fake_torch()):
            rollout_data = {
                'total_lengths': [6, 6],
                'advantages': [FakeTensor([1.0, 1.0]), FakeTensor([2.0, 2.0])],
                'rollout_mask_sums': FakeTensor([2.0, 2.0]),
            }
            view = _miles_schedule._RowView(rollout_data)
            syn = view.synthetic_zero()
            self.assertEqual(syn, 2)
            self.assertEqual(len(view.data['rollout_mask_sums']), 3)
            self.assertEqual(view.data['rollout_mask_sums'][syn], 2.0)
            compacted = view.compact([syn])
            self.assertEqual(len(compacted['rollout_mask_sums']), 1)

        # 3. P1 #4 + P2: Megatron dropout refused on coordinator (raw_megatron.base_args / overrides)
        #    and worker for rf / rp / we.
        cfg_meg = Config(train_backend='megatron', hf_checkpoint=self.model)
        trainers = [SimpleNamespace(role='actor', trainer_id='actor-0')]
        raw_bad = SimpleNamespace(base_args={'hidden_dropout': 0.1, 'attention_dropout': 0.0}, trainers=[])
        raw_override_zero = SimpleNamespace(
            base_args={'hidden_dropout': 0.1, 'attention_dropout': 0.0},
            trainers=[SimpleNamespace(overrides={'hidden_dropout': 0.0})],
        )
        for arm in ('C', 'D', 'E'):
            plan_opts = json.loads(ARMS[arm])['optimizations']
            with self.subTest(coord_dropout_arm=arm):
                with self.assertRaisesRegex(Refusal, 'miles_recipe_unsupported'):
                    miles._admit_recipe(
                        cfg_meg, SimpleNamespace(actor_num_nodes=1, actor_num_gpus_per_node=1, raw_megatron=raw_bad),
                        plan_opts, trainers)
                facts = miles._admit_recipe(
                    cfg_meg,
                    SimpleNamespace(actor_num_nodes=1, actor_num_gpus_per_node=1, raw_megatron=raw_override_zero),
                    plan_opts, trainers)
                self.assertEqual(facts['backend'], 'megatron')
            bad_backend = SimpleNamespace(
                micro_batch_size=2, calculate_per_token_loss=False, pipeline_model_parallel_size=1,
                context_parallel_size=1, expert_model_parallel_size=1, hidden_dropout=0.1,
                attention_dropout=0.0, load=None,
            )
            with self.subTest(dropout_arm=arm):
                with self.assertRaisesRegex(Refusal, 'miles_recipe_unsupported'):
                    _miles_schedule.admit_worker_args(
                        Config(train_backend='megatron', backend_cfg=bad_backend),
                        'actor', plan_opts, 'megatron')

        # 4. P1 #6: offload_train=True with offload_rollout=False never elides syncs (no paused GPU read).
        world, report, error = self.run_arm(
            ARMS['E'], backend='megatron', offload_rollout=False, offload_train=True)
        self.assertIsNone(error)
        self.assertFalse(report['miles']['weights_resident'])
        self.assertEqual(report['miles']['counters']['stationary_sync_skips'], 0)
        self.assertEqual(report['miles']['counters']['mutated_syncs'], 4)

        # 5. P1 #7: keep_old_actor refused under fast_weight_sync (Arm D).
        _, _, error = self.run_arm(ARMS['D'], backend='megatron', keep_old_actor=True)
        self.assertIsInstance(error, Refusal)
        self.assertEqual(error.reason, 'miles_recipe_unsupported')

        # 6. P2: custom_tis_function_path refused under packing/elision.
        _, _, error = self.run_arm(ARMS['C'], backend='megatron', custom_tis_function_path='pkg.fn')
        self.assertIsInstance(error, Refusal)
        self.assertEqual(error.reason, 'miles_recipe_unsupported')

    @unittest.skipUnless(REAL_NATIVE, 'GPU telemetry sealing requires the installed C++ SDK')
    def test_gpu_only_telemetry_registers_miles_grpo_accounting_and_lifecycle_only(self):
        consent = self.root / 'consent.json'
        consent.write_text(json.dumps(dict(schema='akavion.telemetry-consent.v1',
                                           categories=['accounting', 'lifecycle', 'metrics', 'progress', 'evals'])))
        consent.chmod(0o600)
        gpu = ('GPU-11111111-2222-3333-4444-555555555555', 'NVIDIA H100 80GB HBM3', 80 * (1 << 30))
        with patch.dict(os.environ, {'AKAVION_CONSENT_FILE': str(consent)}), \
                patch.object(_miles_schedule, 'worker_gpu_descriptor', return_value=gpu), \
                patch('akavion._telemetry.Telemetry.start_reporter'):
            for arm in ('B', 'E'):
                world, report, error = self.run_arm(ARMS[arm], backend='fsdp')
                self.assertIsNone(error)
                self.assertTrue(report['telemetry']['enabled'])
                self.assertEqual(report['telemetry']['framework'], 'miles_grpo')
                self.assertEqual(report['telemetry']['completed_steps'], 4)
                self.assertEqual(report['evals'], [])
        for sdk in sorted(self.root.glob('sdk-*')):
            registration = json.loads((sdk / 'registration.json').read_text())
            self.assertEqual(sorted(registration['consent_categories']), ['accounting', 'lifecycle'])
            self.assertEqual(registration['framework'], 'miles_grpo')
            self.assertEqual(registration['declared_metric_ids'], [])
            self.assertEqual(registration['declared_eval_ids'], [])
            kinds = [json.loads(p.read_bytes())['kind'] for p in sorted((sdk / 'outbox').glob('*/seg-*.jsonl'))]
            for forbidden in ('metrics', 'progress', 'heartbeat', 'eval'):
                self.assertNotIn(forbidden, kinds)


if __name__ == '__main__':
    unittest.main()
