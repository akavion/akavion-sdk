"""SkyRL 4-toggle execution schedule for pinned GRPO trajectory updates."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import hashlib
import math
import time
from types import CodeType

from akavion_runtime.status import Refusal, invalid, require, unsupported


# SkyRL 0c1a0f02cd5726ffe28f41cb8f1e75f14c573a95.
_BATCH_SHA = 'd388446d5d862c6187a3660a7eea604485532ed0a89693bc648297c7e0937edf'
_DISPATCH_SHA = '1767ecc4d5b446798e746ebed8c1f55f7ff58822f9ee196390fae3e448357557'
_MESH_SHA = 'cc1eb0e4045850c8a5cc02cbce49675a8bc0692b2513ada6771f416d3ef9f407'
_WORKER_BASE_SHA = 'f3d607b1c18cfbb84a62d21dfab733ba1ff0545ed0a30825ce2a6b8c7585e368'
_ITERATOR_SHA = '72061628570924bbb0d495f4c0e950e7323255f7da00f29ebd72f99ea8fa07b8'
_FSDP_WORKER_SHA = 'da70b1bea2444367a66cdf2fc35857411686012eed4993df9c2578de069cb5aa'
_MEGATRON_WORKER_SHA = '186cbffcaa4961eb649271ce7127fdce35747d2b166f71e447b2c2ebc8f36a91'
_MEGATRON_MODEL_SHA = 'baad3e64a618491534045dd3b382dfabbe8b6ebab27951051ace9df6f697fb14'
_PPO_UTILS_SHA = 'ca2ee84f21a7c8c0f3169863fb3a304f1b680dc20f378657337e38308f7dea51'
_EXPERIENCE_SHA = '94af266e217c1e0a3155ebe144d83b00a92ea8fd162dea61f8052bccc48fc0d7'
_OFF_POLICY_SHA = '051891142daf67dec6dbf0ce2524a090979de117c0409c0ebca9ee4bc44e4a70'
_HF_WRAPPER_SHA = '10f42e93745a3673f894f8868cd9a6652021cd6064142f5d77dd04290c3b3744'
_QWEN35_MODEL_SHA = '788d4bad50a8d39be2fe79125f0f40134773cd23b1791606fb6b3ab0bc6d2263'
_QWEN35_MOE_MODEL_SHA = '682f99cb07b1df9d57b8a68006cc8e74cb4b1aa5263fd53f5f1bf4b886d6f55e'
_QWEN35_MOE_INTEGRATION_SHA = '2c8894f6d1392980a61ff265f90f7a99fa90678e0eec461d958b4d32fda9628c'

_PROBE_FIRST = 8
_PROBE_EVERY = 32
_TOGGLE_KEYS = (
    'rescore_fusion',
    'zero_advantage_row_packing',
    'witness_elision',
    'fast_weight_sync',
)
_WORKER_REFUSALS = frozenset({
    'skyrl_schedule_worker',
    'skyrl_schedule_worker_method',
    'skyrl_source_mismatch',
    'skyrl_loaded_method_mismatch',
    'runtime_source_changed',
    'skyrl_hybrid_model_path_unsupported',
    'skyrl_hybrid_stochastic_forward',
    'skyrl_moe_aux_loss_unsupported',
})


def _unwrap_ray_method(actor, name):
    """Unwrap Ray's tracing shim and reject other actor overrides."""
    from ray.util.tracing import tracing_helper

    method = getattr(actor, name)
    require(getattr(method, '__self__', None) is actor,
            unsupported('skyrl_schedule_worker_method'))
    function = method.__func__
    if getattr(function, '__ray_tracing_wrapped__', False):
        span_factory = next(code for code in tracing_helper._inject_tracing_into_class.__code__.co_consts
                            if isinstance(code, CodeType) and code.co_name == 'span_wrapper')
        span_body = next(code for code in span_factory.co_consts if isinstance(code, CodeType))
        require(function.__code__ == span_body and function.__code__.co_freevars == ('method',)
                and function.__closure__[0].cell_contents is function.__wrapped__,
                unsupported('skyrl_schedule_worker_method'))
        function = function.__wrapped__
    return function


def _unwrap_registered_policy_loss(ppo_utils):
    """Unwrap verified @register_policy_loss decorators on ppo_policy_loss."""
    reg = getattr(ppo_utils, 'register_policy_loss', None)
    fn = getattr(ppo_utils, 'ppo_policy_loss', None)
    require(callable(reg) and callable(fn), unsupported('skyrl_loaded_method_mismatch'))
    decorator_consts = [c for c in reg.__code__.co_consts if isinstance(c, CodeType) and c.co_name == 'decorator']
    require(len(decorator_consts) == 1, unsupported('skyrl_loaded_method_mismatch'))
    wrapper_consts = [c for c in decorator_consts[0].co_consts if isinstance(c, CodeType) and c.co_name == 'wrapper']
    require(len(wrapper_consts) == 1, unsupported('skyrl_loaded_method_mismatch'))
    wrapper_code = wrapper_consts[0]
    depth = 0
    while hasattr(fn, '__wrapped__'):
        depth += 1
        require(depth <= 4 and getattr(fn, '__code__', None) is wrapper_code
                and fn.__code__.co_freevars == ('func',)
                and fn.__closure__[0].cell_contents is fn.__wrapped__,
                unsupported('skyrl_loaded_method_mismatch'))
        fn = fn.__wrapped__
    require(depth >= 1, unsupported('skyrl_loaded_method_mismatch'))
    return fn


def _admit_worker(actor, expected_strategy):
    """Verify worker modules and methods once before training starts."""
    from skyrl.backends.skyrl_train import training_batch
    from skyrl.backends.skyrl_train.utils import ppo_utils
    from skyrl.backends.skyrl_train.workers import worker as worker_module, worker_utils
    from skyrl.train.dataset import replay_buffer
    from .skyrl import _verify_module

    require(expected_strategy in ('megatron', 'fsdp')
            and getattr(getattr(actor, 'cfg', None), 'strategy', None) == expected_strategy,
            unsupported('skyrl_schedule_worker'))
    _verify_module(training_batch, _BATCH_SHA, ('TensorBatch.chunk', 'pad_training_input_batch'))
    _verify_module(replay_buffer, _EXPERIENCE_SHA)
    _verify_module(worker_utils, _ITERATOR_SHA,
                   ('BaseBatchIterator.batch_to_experience', 'get_microbatch_iterator'))
    _verify_module(ppo_utils, _PPO_UTILS_SHA, ('ppo_policy_loss',),
                   function_overrides={'ppo_policy_loss': _unwrap_registered_policy_loss(ppo_utils)})
    _verify_module(worker_module, _WORKER_BASE_SHA,
                   ('PolicyWorkerBase.forward_backward', 'PolicyWorkerBase._forward_backward_micro',
                    'PolicyWorkerBase.optim_step', 'Worker._sync_weights_to_inference_engines'))

    if expected_strategy == 'megatron':
        from skyrl.backends.skyrl_train.workers.megatron import megatron_model_wrapper, megatron_worker
        require(getattr(type(actor), '__ray_actor_class__', None) is megatron_worker.MegatronPolicyWorkerBase,
                unsupported('skyrl_schedule_worker'))
        host = _unwrap_ray_method(actor, '_host_microbatch')
        counted_fb = _unwrap_ray_method(actor, 'forward_backward')
        fb_body = getattr(counted_fb, '__wrapped__', None)
        require(fb_body is not None and counted_fb.__code__ == megatron_worker._counts_train_compute(fb_body).__code__
                and counted_fb.__code__.co_freevars == ('method',)
                and counted_fb.__closure__[0].cell_contents is fb_body,
                unsupported('skyrl_schedule_worker_method'))
        counted_opt = _unwrap_ray_method(actor, 'optim_step')
        opt_body = getattr(counted_opt, '__wrapped__', None)
        require(opt_body is not None and counted_opt.__code__ == megatron_worker._counts_train_compute(opt_body).__code__
                and counted_opt.__code__.co_freevars == ('method',)
                and counted_opt.__closure__[0].cell_contents is opt_body,
                unsupported('skyrl_schedule_worker_method'))
        methods = {
            'MegatronWorker._host_microbatch': host,
            'MegatronPolicyWorkerBase.forward_backward': fb_body,
            'MegatronPolicyWorkerBase.optim_step': opt_body,
        }
        _verify_module(megatron_worker, _MEGATRON_WORKER_SHA, (*methods, '_counts_train_compute'),
                       function_overrides=methods)
        _verify_module(megatron_model_wrapper, _MEGATRON_MODEL_SHA,
                       ('MegatronModelWrapper.forward_backward_mini_batch',
                        'MegatronModelWrapper.run_pending_grad_sync'))
    else:
        from skyrl.backends.skyrl_train.workers.fsdp import fsdp_worker
        require(getattr(type(actor), '__ray_actor_class__', None) is fsdp_worker.FSDPPolicyWorkerBase,
                unsupported('skyrl_schedule_worker'))
        fb_fn = _unwrap_ray_method(actor, 'forward_backward')
        opt_fn = _unwrap_ray_method(actor, 'optim_step')
        require(fb_fn is worker_module.PolicyWorkerBase.forward_backward
                and opt_fn is worker_module.PolicyWorkerBase.optim_step,
                unsupported('skyrl_schedule_worker_method'))
        _verify_module(fsdp_worker, _FSDP_WORKER_SHA,
                       ('FSDPPolicyWorkerBase.forward', 'FSDPPolicyWorkerBase.broadcast_to_inference_engines'))
        _admit_hybrid_worker(actor)

    return actor._rank, actor._world_size


def _admit_hybrid_worker(actor):
    """Verify the independent text-only HF trajectory path before first update."""
    actor._akavion_single_trajectory_unpadding = False
    policy = getattr(getattr(actor, 'cfg', None), 'policy', None)
    if not getattr(policy, 'language_model_only', False):
        return
    from pathlib import Path
    from .skyrl import _admit_model_config, _hybrid_single_trajectory_unpadding, _verify_module
    from ._files import read
    hybrid_kind = _admit_model_config(
        read((Path(policy.model.path) / 'config.json').resolve(), 1 << 20, private=False))
    if not hybrid_kind:
        return
    from skyrl.backends.skyrl_train.workers import model_wrapper
    import transformers
    wrapper = actor.model
    model = wrapper.model
    if hasattr(model, 'get_base_model'):
        model = model.get_base_model()
    is_moe = hybrid_kind in ('qwen3_5_moe', 'qwen3_5_moe_text')
    if is_moe:
        from transformers.integrations import moe as moe_integration
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as modeling_module
        expected_model_type = 'qwen3_5_moe_text'
        causal_cls = modeling_module.Qwen3_5MoeForCausalLM
        text_cls = modeling_module.Qwen3_5MoeTextModel
        expected_sha = _QWEN35_MOE_MODEL_SHA
        methods = ('Qwen3_5MoeForCausalLM.forward', 'Qwen3_5MoeTextModel.forward')
    else:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling_module
        expected_model_type = 'qwen3_5_text'
        causal_cls = modeling_module.Qwen3_5ForCausalLM
        text_cls = modeling_module.Qwen3_5TextModel
        expected_sha = _QWEN35_MODEL_SHA
        methods = ('Qwen3_5ForCausalLM.forward', 'Qwen3_5TextModel.forward')
    single_trajectory = _hybrid_single_trajectory_unpadding(actor.cfg)
    require(transformers.__version__ == '5.16.1'
            and getattr(getattr(model, 'config', None), 'model_type', None) == expected_model_type
            and causal_cls in type(model).__mro__
            and text_cls in type(model.model).__mro__
            and model.config.use_cache is False
            and wrapper.remove_microbatch_padding is single_trajectory and wrapper.sequence_parallel_size == 1
            and not wrapper.is_vlm and 'forward' not in vars(model) and 'forward' not in vars(model.model),
            unsupported('skyrl_hybrid_model_path_unsupported'))
    if is_moe:
        cfg_aux = getattr(model.config, 'router_aux_loss_coef', None)
        mod_aux = getattr(model, 'router_aux_loss_coef', None)
        require(type(cfg_aux) in (int, float) and cfg_aux == 0.0
                and type(mod_aux) in (int, float) and mod_aux == 0.0,
                unsupported('skyrl_moe_aux_loss_unsupported'))
    # Inspect realized configuration at startup too: on-disk defaults alone do
    # not exclude stochastic config overrides or a nonzero Dropout module.
    _admit_hybrid_stochastic_config(model.config.to_dict())
    import torch
    require(all(not isinstance(child, torch.nn.Dropout) or child.p == 0
                for child in model.modules()), unsupported('skyrl_hybrid_stochastic_forward'))
    _verify_module(model_wrapper, _HF_WRAPPER_SHA, ('HFModelWrapper.forward',))
    import inspect
    _verify_module(modeling_module, expected_sha, methods,
                   function_overrides={name: inspect.unwrap(getattr(getattr(modeling_module, name.split('.')[0]),
                                                                  'forward')) for name in methods})
    if is_moe:
        _verify_module(moe_integration, _QWEN35_MOE_INTEGRATION_SHA,
                       ('grouped_mm_experts_forward', 'batched_mm_experts_forward',
                        'ExpertsInterface.get_interface', 'use_experts_implementation'))
    actor._akavion_single_trajectory_unpadding = single_trajectory


def _admit_hybrid_stochastic_config(config):
    pending = [config]
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(value for value in node if isinstance(value, (dict, list)))
            continue
        for key, value in node.items():
            if isinstance(value, (dict, list)):
                pending.append(value)
            # HF to_dict retains integer id2label keys, unlike on-disk JSON.
            # Still recurse through every value, including non-string keys.
            if type(key) is str and ('dropout' in key.lower() or 'jitter' in key.lower()):
                require(type(value) is not bool and value in (None, 0, 0.0),
                        unsupported('skyrl_hybrid_stochastic_forward'))


def _admission_failure(error):
    """Bounded startup diagnostics: SDK frame identities, never exception text."""
    import re

    def identifier(value, fallback, *, dotted=False):
        pattern = r'[A-Za-z_][A-Za-z0-9_.]{0,159}' if dotted else r'[A-Za-z_][A-Za-z0-9_]{0,79}'
        return value if type(value) is str and re.fullmatch(pattern, value) else fallback

    failure = {'exception_type': identifier(type(error).__name__, 'Exception'), 'sdk_frames': []}
    if isinstance(error, Refusal) and type(error.reason) is str and error.reason in _WORKER_REFUSALS:
        failure.update(refusal_status=error.status, refusal_reason=error.reason)
    trace = error.__traceback__
    while trace is not None:
        module = trace.tb_frame.f_globals.get('__name__', '')
        if type(module) is str and (module in ('akavion', 'akavion_runtime')
                                   or module.startswith(('akavion.', 'akavion_runtime.'))):
            failure['sdk_frames'].append({
                'module': identifier(module, 'akavion', dotted=True),
                'function': identifier(trace.tb_frame.f_code.co_name, 'unknown'),
                'line': trace.tb_lineno,
            })
            failure['sdk_frames'] = failure['sdk_frames'][-12:]
        trace = trace.tb_next
    return failure


def _write_admission_diagnostic(failures):
    """Keep admission failures exclusively in the coordinator's private run dir."""
    from . import ACTIVE
    from ._files import checked_dir, write

    context = ACTIVE.get()
    if context is None:
        return
    try:
        directory = checked_dir(context.directory)
        write(directory / 'skyrl-worker-admission.json', {
            'schema': 'akavion.skyrl-worker-admission-local.v1', 'failures': failures,
        }, 32 << 10)
    except Exception:
        # A diagnostic I/O failure must not replace the canonical admission refusal.
        pass


def _valid_admission_failure(value):
    """Reject malformed RPC data before retaining any of it locally."""
    import re

    if type(value) is not dict or set(value) not in (
            {'exception_type', 'sdk_frames'},
            {'exception_type', 'sdk_frames', 'refusal_status', 'refusal_reason'}):
        return False
    if (type(value['exception_type']) is not str
            or re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,79}', value['exception_type']) is None
            or type(value['sdk_frames']) is not list or len(value['sdk_frames']) > 12):
        return False
    if 'refusal_reason' in value and (type(value['refusal_reason']) is not str
                                    or value['refusal_reason'] not in _WORKER_REFUSALS
                                    or type(value['refusal_status']) is not str
                                    or value['refusal_status'] not in ('INVALID', 'REJECTED', 'UNSUPPORTED', 'FAILED')):
        return False
    for frame in value['sdk_frames']:
        if type(frame) is not dict or set(frame) != {'module', 'function', 'line'}:
            return False
        if (type(frame['module']) is not str
                or re.fullmatch(r'akavion(?:_runtime)?(?:\.[A-Za-z_][A-Za-z0-9_]*)*', frame['module']) is None
                or type(frame['function']) is not str
                or re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,79}', frame['function']) is None
                or type(frame['line']) is not int or not 0 < frame['line'] < 1 << 24):
            return False
    return True


def _worker_admit_receipt(actor, expected_strategy):
    """Return allowlisted startup facts from a live policy worker."""
    try:
        from akavion_runtime import native
        from ._profile import check_sources

        check_sources()
        identity = native.binding()['artifact_sha256']
        rank, world = _admit_worker(actor, expected_strategy)
        return rank, world, identity
    except Exception as error:
        failure = _admission_failure(error)
        if isinstance(error, ImportError):
            failure.update(refusal_status='UNSUPPORTED', refusal_reason='skyrl_schedule_worker')
        return {'admission_failure': failure}


def _ray_call_all(actors, fn, *args, timeout=None):
    """Run ``fn(actor, *args)`` on every policy actor and gather results."""
    import ray

    refs = [info.handle.__ray_call__.remote(fn, *args) for info in actors]
    if timeout is None:
        return ray.get(refs)
    return ray.get(refs, timeout=timeout)


def _check_policy_workers(actors, expected_strategy, identity, timeout):
    import ray

    end = time.monotonic() + timeout
    try:
        replies = _ray_call_all(actors, _worker_admit_receipt, expected_strategy,
                                timeout=max(0.0, end - time.monotonic()))
    except ray.exceptions.GetTimeoutError:
        raise unsupported('skyrl_schedule_worker_timeout') from None
    except Exception as error:
        _write_admission_diagnostic([{'rpc_failure': _admission_failure(error)}])
        raise unsupported('skyrl_schedule_worker_admission') from None

    size = len(actors)
    require(type(replies) is list and len(replies) == size, unsupported('skyrl_schedule_worker_admission'))
    failures = [{'worker_index': index, **reply} for index, reply in enumerate(replies)
                if type(reply) is dict and set(reply) == {'admission_failure'}
                and _valid_admission_failure(reply['admission_failure'])]
    if failures:
        _write_admission_diagnostic(failures)
    for reply in replies:
        if (type(reply) is dict and set(reply) == {'admission_failure'}
                and _valid_admission_failure(reply['admission_failure'])):
            reason = reply['admission_failure'].get('refusal_reason')
            if type(reason) is str and reason in _WORKER_REFUSALS:
                raise unsupported(reason)
        if type(reply) is str and reply in _WORKER_REFUSALS:
            raise unsupported(reply)
        require(type(reply) is tuple and len(reply) == 3 and type(reply[2]) is str,
                unsupported('skyrl_schedule_worker_admission'))
    require(all(reply[2] == identity for reply in replies), unsupported('skyrl_schedule_worker_artifact'))
    for actor, (rank, world, _) in zip(actors, replies, strict=True):
        require(type(rank) is int and type(world) is int and world == size,
                unsupported('skyrl_schedule_worker_ranks'))
        if expected_strategy == 'fsdp':
            expected_rank = actor.rank.dp
        else:
            tp_size = size // actor.rank.dp_size
            expected_rank = actor.rank.dp * tp_size + actor.rank.tp
        require(rank == expected_rank, unsupported('skyrl_schedule_worker_ranks'))
    require({rank for rank, _, _ in replies} == set(range(size)), unsupported('skyrl_schedule_worker_ranks'))


def _admit_schedule(trainer, plan):
    """Verify coordinator and worker modules/methods for the configured schedule."""
    from akavion_runtime import native
    from skyrl.backends.skyrl_train import training_batch
    from skyrl.backends.skyrl_train.distributed import dispatch as mesh
    from skyrl.backends.skyrl_train.utils import ppo_utils
    from skyrl.backends.skyrl_train.workers import worker_dispatch, worker_utils
    from skyrl.env_vars import SKYRL_RAY_PG_TIMEOUT_IN_S
    from skyrl.train.trainer import RayPPOTrainer
    from skyrl.train.utils import deadline
    from .skyrl import _async_coordinator_types, _async_enabled, _verify_module

    strategy = getattr(getattr(getattr(trainer, 'cfg', None), 'trainer', None), 'strategy', None)
    trainer_type = RayPPOTrainer
    if _async_enabled(trainer.cfg):
        _, trainer_type = _async_coordinator_types(trainer.cfg.trainer.placement.colocate_all)
    require(type(trainer) is trainer_type and strategy in ('megatron', 'fsdp')
            and trainer.cfg.trainer.algorithm.advantage_estimator == 'grpo',
            unsupported('skyrl_schedule_trainer'))
    dispatch = trainer.dispatch
    require(type(dispatch) is worker_dispatch.WorkerDispatch and dispatch.cfg is trainer.cfg
            and dispatch.stage_data.__func__ is worker_dispatch.WorkerDispatch.stage_data
            and 'stage_data' not in vars(dispatch)
            and dispatch.save_weights_for_sampler.__func__ is worker_dispatch.WorkerDispatch.save_weights_for_sampler
            and 'save_weights_for_sampler' not in vars(dispatch)
            and dispatch.empty_cache.__func__ is worker_dispatch.WorkerDispatch.empty_cache
            and 'empty_cache' not in vars(dispatch)
            and trainer._execute_training_step.__func__ is RayPPOTrainer._execute_training_step
            and '_execute_training_step' not in vars(trainer)
            and trainer._skip_policy_forward.__func__ is RayPPOTrainer._skip_policy_forward
            and '_skip_policy_forward' not in vars(trainer)
            and trainer.fwd_logprobs_values_reward.__func__ is RayPPOTrainer.fwd_logprobs_values_reward
            and 'fwd_logprobs_values_reward' not in vars(trainer)
            and trainer.train_critic_and_policy.__func__ is RayPPOTrainer.train_critic_and_policy
            and 'train_critic_and_policy' not in vars(trainer),
            unsupported('skyrl_schedule_dispatch'))

    group = trainer.policy_model
    if strategy == 'megatron':
        from skyrl.backends.skyrl_train.workers.megatron import megatron_worker
        expected_actor_type = megatron_worker.PolicyWorker
    else:
        from skyrl.backends.skyrl_train.workers.fsdp import fsdp_worker
        expected_actor_type = fsdp_worker.PolicyWorker
    require(dispatch._actor_groups.get('policy') is group and group.ray_actor_type is expected_actor_type,
            unsupported('skyrl_schedule_policy_group'))

    _verify_module(training_batch, _BATCH_SHA,
                   ('TensorBatch.select', 'TensorBatch.chunk', 'TensorBatch.__getitem__',
                    'pad_training_input_batch'))
    _verify_module(worker_dispatch, _DISPATCH_SHA,
                   ('WorkerDispatch.stage_data', 'WorkerDispatch.forward',
                    'WorkerDispatch.forward_backward_from_staged', 'WorkerDispatch.optim_step',
                    'WorkerDispatch.save_weights_for_sampler', 'WorkerDispatch._prepare_for_weight_sync',
                    'WorkerDispatch._finish_weight_sync', 'WorkerDispatch.empty_cache'))
    _verify_module(mesh, _MESH_SHA, ('MeshDispatch.stage_chunks', 'split_for_dp'),
                   function_overrides={'MeshDispatch.stage_chunks': mesh.MeshDispatch.stage_chunks.__func__})
    _verify_module(worker_utils, _ITERATOR_SHA,
                   ('reduce_metrics', 'BaseBatchIterator.batch_to_experience', 'get_microbatch_iterator'))
    _verify_module(ppo_utils, _PPO_UTILS_SHA, ('ppo_policy_loss',),
                   function_overrides={'ppo_policy_loss': _unwrap_registered_policy_loss(ppo_utils)})
    if getattr(trainer.cfg.trainer.algorithm.off_policy_correction, 'tis_ratio_type', None) is not None:
        from skyrl.backends.skyrl_train.utils import off_policy_correction_utils
        _verify_module(off_policy_correction_utils, _OFF_POLICY_SHA,
                       ('apply_off_policy_correction', 'compute_off_policy_correction', 'compute_tis_ratio'))

    actors = group.actor_infos
    require(0 < len(actors) and len(actors) == actors[0].rank.world_size,
            unsupported('skyrl_schedule_policy_group'))
    timeout = SKYRL_RAY_PG_TIMEOUT_IN_S
    remaining = deadline.remaining()
    if remaining is not None:
        timeout = min(timeout, remaining)
    require(timeout > 0, unsupported('skyrl_schedule_worker_timeout'))
    _check_policy_workers(actors, strategy, native.binding()['artifact_sha256'], timeout)


# ---------------------------------------------------------------------------
# Worker-side helpers (top-level so Ray can serialize them cleanly)
# ---------------------------------------------------------------------------

def _as_bool(value):
    return bool(value.item() if hasattr(value, 'item') else value)


def _iter_trainable_params(actor):
    """Yield trainable parameter tensors for both Megatron and FSDP policy workers."""
    strategy = getattr(getattr(actor, 'cfg', None), 'strategy', None)
    if strategy == 'megatron':
        modules = getattr(actor, 'actor_module', None) or ()
        for chunk in modules:
            for param in chunk.parameters():
                if getattr(param, 'requires_grad', True):
                    yield param
    else:
        model = getattr(actor, 'model', None)
        if model is not None:
            for param in model.parameters():
                if getattr(param, 'requires_grad', True):
                    yield param


def _iter_sub_optimizers(optimizer):
    """Yield all underlying optimizer objects (handles Chained/Distributed/Hybrid wrappers)."""
    if optimizer is None:
        return
    seen = set()
    stack = [optimizer]
    while stack:
        opt = stack.pop()
        if opt is None or id(opt) in seen:
            continue
        seen.add(id(opt))
        yield opt
        chained = getattr(opt, 'chained_optimizers', None)
        if chained:
            stack.extend(chained)
        inner = getattr(opt, 'optimizer', None)
        if inner is not None and inner is not opt:
            stack.append(inner)
        subs = getattr(opt, 'sub_optimizers', None)
        if subs:
            stack.extend(subs)


def _local_tensor(tensor):
    """Return rank-local tensor shard (avoids FSDP2 DTensor collectives)."""
    return tensor.to_local() if hasattr(tensor, 'to_local') else tensor


def _worker_install_rescore_fusion(actor):
    """Wrap policy_loss_fn so old_log_probs=None fuses with log_probs.detach()."""
    orig_actor_loss = getattr(actor, 'policy_loss_fn', None)
    require(callable(orig_actor_loss), unsupported('skyrl_schedule_worker_method'))
    single_trajectory = getattr(actor, '_akavion_single_trajectory_unpadding', False) is True

    def _make_fused(orig_fn):
        def fused_policy_loss(log_probs, old_log_probs, advantages, config=None,
                              loss_mask=None, rollout_logprobs=None, **kwargs):
            if single_trajectory:
                require(log_probs.ndim == 2 and log_probs.shape[0] == 1
                        and advantages.ndim == 2 and advantages.shape[0] == 1
                        and loss_mask is not None and loss_mask.ndim == 2 and loss_mask.shape[0] == 1,
                        invalid('skyrl_hybrid_microbatch_cardinality'))
            if old_log_probs is None:
                old_log_probs = log_probs.detach()
            return orig_fn(
                log_probs,
                old_log_probs,
                advantages,
                config=config,
                loss_mask=loss_mask,
                rollout_logprobs=rollout_logprobs,
                **kwargs,
            )
        return fused_policy_loss

    fused_actor = _make_fused(orig_actor_loss)
    actor._akavion_orig_policy_loss_fn = orig_actor_loss
    actor.policy_loss_fn = fused_actor

    if getattr(getattr(actor, 'cfg', None), 'strategy', None) == 'megatron':
        model = getattr(actor, 'model', None)
        orig_model_loss = getattr(model, 'policy_loss_fn', None) if model is not None else None
        require(callable(orig_model_loss), unsupported('skyrl_schedule_worker_method'))
        actor._akavion_orig_model_policy_loss_fn = orig_model_loss
        model.policy_loss_fn = fused_actor if orig_model_loss is orig_actor_loss else _make_fused(orig_model_loss)
    return True


def _worker_restore_rescore_fusion(actor):
    """Restore original policy_loss_fn on actor (and Megatron model wrapper)."""
    if hasattr(actor, '_akavion_orig_policy_loss_fn'):
        actor.policy_loss_fn = actor._akavion_orig_policy_loss_fn
        delattr(actor, '_akavion_orig_policy_loss_fn')
    if hasattr(actor, '_akavion_orig_model_policy_loss_fn'):
        model = getattr(actor, 'model', None)
        if model is not None:
            model.policy_loss_fn = actor._akavion_orig_model_policy_loss_fn
        delattr(actor, '_akavion_orig_model_policy_loss_fn')
    return True


def _iter_megatron_offloaded_cpu_buffers(actor):
    """Yield offloaded Megatron DDP CPU parameter buffers (param_data_cpu / param_data.cpu_data)."""
    for chunk_idx, chunk in enumerate(getattr(actor, 'actor_module', None) or ()):
        for group_idx, buf_group in enumerate((
            getattr(chunk, 'buffers', None) or (),
            getattr(chunk, 'expert_parallel_buffers', None) or (),
        )):
            for buf_idx, buf in enumerate(buf_group):
                cpu_data = getattr(buf, 'param_data_cpu', None)
                if cpu_data is None:
                    cpu_data = getattr(getattr(buf, 'param_data', None), 'cpu_data', None)
                if cpu_data is not None:
                    yield chunk_idx, group_idx, buf_idx, cpu_data


def _is_zero_storage(tensor):
    return hasattr(tensor, 'untyped_storage') and tensor.untyped_storage().size() == 0


def _worker_check_params_finite(actor):
    """Check finiteness of all trainable parameters on this worker (handles offloaded Megatron DDP)."""
    import torch

    saw_offloaded = False
    if hasattr(torch, 'stack'):
        checks = []
        for param in _iter_trainable_params(actor):
            local = _local_tensor(param)
            if getattr(local, 'numel', lambda: 1)() == 0:
                continue
            if _is_zero_storage(local):
                saw_offloaded = True
                continue
            checks.append(torch.isfinite(local).all())
        if checks:
            first_dev = getattr(checks[0], 'device', None)
            if first_dev is not None and all(getattr(c, 'device', None) == first_dev for c in checks):
                if not bool(torch.stack(checks).all().item()):
                    return False
            elif not all(_as_bool(c) for c in checks):
                return False
        if saw_offloaded:
            found_cpu = 0
            for _c, _g, _b, cpu_data in _iter_megatron_offloaded_cpu_buffers(actor):
                found_cpu += 1
                if not _as_bool(torch.isfinite(cpu_data).all()):
                    return False
            if found_cpu == 0:
                return False
        return True

    for param in _iter_trainable_params(actor):
        local = _local_tensor(param)
        if _is_zero_storage(local):
            saw_offloaded = True
            continue
        if not _as_bool(torch.isfinite(local).all()):
            return False
    if saw_offloaded:
        found_cpu = 0
        for _c, _g, _b, cpu_data in _iter_megatron_offloaded_cpu_buffers(actor):
            found_cpu += 1
            if not _as_bool(torch.isfinite(cpu_data).all()):
                return False
        if found_cpu == 0:
            return False
    return True


def _worker_check_zero_grads(actor):
    """Verify every attached trainable parameter gradient is finite and identically zero."""
    import torch

    for param in _iter_trainable_params(actor):
        grads = []
        main_grad = getattr(param, 'main_grad', None)
        if main_grad is not None:
            grads.append(_local_tensor(main_grad))
        grad = getattr(param, 'grad', None)
        if grad is not None:
            grads.append(_local_tensor(grad))
        for g in grads:
            if _is_zero_storage(g):
                continue
            if not _as_bool(torch.isfinite(g).all()) or _as_bool((g != 0).any()):
                return False
    return True


def _worker_clear_grads(actor):
    """Clear accumulated gradients and Megatron deferred sync state after a probe."""
    strategy = getattr(getattr(actor, 'cfg', None), 'strategy', None)
    optimizer = getattr(actor, 'optimizer', None)
    if optimizer is not None and hasattr(optimizer, 'zero_grad'):
        optimizer.zero_grad()
    if strategy == 'megatron':
        for chunk in getattr(actor, 'actor_module', None) or ():
            if hasattr(chunk, 'zero_grad_buffer'):
                chunk.zero_grad_buffer()
        model = getattr(actor, 'model', None)
        if model is not None:
            model._pending_grad_sync = None
        actor._micro_batches_accumulated = 0
    else:
        for param in _iter_trainable_params(actor):
            if getattr(param, 'grad', None) is not None:
                param.grad = None
    return True


def _worker_zero_step_inspect(actor):
    """Inspect trainable parameter finiteness, weight decay, and AdamW momentum."""
    import torch

    params_finite = _worker_check_params_finite(actor)
    momentum_finite = True

    for opt in _iter_sub_optimizers(getattr(actor, 'optimizer', None)):
        state = getattr(opt, 'state', None)
        if isinstance(state, dict):
            for entry in state.values():
                if not isinstance(entry, dict):
                    continue
                exp_avg = entry.get('exp_avg')
                if exp_avg is None:
                    continue
                local = _local_tensor(exp_avg)
                if _is_zero_storage(local):
                    continue
                if not _as_bool(torch.isfinite(local).all()):
                    momentum_finite = False

    lr_val = actor.get_lr() if hasattr(actor, 'get_lr') else 0.0
    lr_float = float(lr_val) if lr_val is not None else 0.0

    return {
        'params_finite': bool(params_finite and momentum_finite),
        'lr': lr_float,
    }


def _worker_zero_step_prepare_grads(actor):
    """Install exact zero gradients so optim_step applies weight decay and momentum decay."""
    import torch

    strategy = getattr(getattr(actor, 'cfg', None), 'strategy', None)
    if strategy == 'megatron':
        for chunk in getattr(actor, 'actor_module', None) or ():
            if hasattr(chunk, 'zero_grad_buffer'):
                chunk.zero_grad_buffer()
        model = getattr(actor, 'model', None)
        if model is not None:
            model._pending_grad_sync = None
        actor._micro_batches_accumulated = 0
    else:
        for param in _iter_trainable_params(actor):
            param.grad = torch.zeros_like(param)
    return True


def _worker_digest_and_finite(actor):
    """Return ``(params_finite, sha256_digest)`` of rank-local trainable parameter bytes."""
    import torch

    hasher = hashlib.sha256()
    if hasattr(torch, 'cat') and hasattr(torch, 'uint8'):
        chunk_limit = 32 * 1024 * 1024
        staged_views = []
        staged_bytes = 0
        finite_checks = []
        used_fallback = False
        saw_offloaded = False

        def _flush():
            nonlocal staged_bytes
            if not staged_views:
                return
            combined = torch.cat(staged_views).cpu().numpy().tobytes()
            hasher.update(combined)
            staged_views.clear()
            staged_bytes = 0

        with torch.no_grad() if hasattr(torch, 'no_grad') else ExitStack():
            for param in _iter_trainable_params(actor):
                local = _local_tensor(param).detach()
                if not hasattr(local, 'view') or not hasattr(local, 'contiguous'):
                    used_fallback = True
                    break
                n_elem = int(local.numel()) if hasattr(local, 'numel') else 1
                if n_elem == 0:
                    continue
                if _is_zero_storage(local):
                    saw_offloaded = True
                    continue
                finite_checks.append(torch.isfinite(local).all().reshape(1))
                flat_u8 = local.contiguous().view(-1).view(torch.uint8)
                nbytes = int(flat_u8.numel())
                if staged_views and (
                    staged_views[0].device != flat_u8.device
                    or staged_bytes + nbytes > chunk_limit
                ):
                    _flush()
                staged_views.append(flat_u8)
                staged_bytes += nbytes
            if not used_fallback:
                _flush()
                finite = bool(torch.cat([c.cpu() for c in finite_checks]).all()) if finite_checks else True
                if saw_offloaded:
                    found_cpu = 0
                    for c_idx, g_idx, b_idx, cpu_data in _iter_megatron_offloaded_cpu_buffers(actor):
                        found_cpu += 1
                        if not _as_bool(torch.isfinite(cpu_data).all()):
                            finite = False
                        raw = cpu_data.contiguous().view(-1).view(torch.uint8).numpy().tobytes()
                        hasher.update(f'offload:{c_idx}:{g_idx}:{b_idx}:'.encode())
                        hasher.update(raw)
                    if found_cpu == 0:
                        finite = False
                return finite, hasher.hexdigest()

    finite = True
    saw_offloaded = False
    hasher = hashlib.sha256()
    for param in _iter_trainable_params(actor):
        local = _local_tensor(param).detach()
        if _is_zero_storage(local):
            saw_offloaded = True
            continue
        if not _as_bool(torch.isfinite(local).all()):
            finite = False
        cpu_local = local.contiguous().cpu() if hasattr(local, 'contiguous') else local
        if hasattr(cpu_local, 'view') and hasattr(torch, 'uint8'):
            raw = cpu_local.view(torch.uint8).numpy().tobytes()
        elif hasattr(cpu_local, 'tobytes'):
            raw = cpu_local.tobytes()
        else:
            raw = repr(cpu_local.tolist()).encode('utf-8')
        hasher.update(raw)
    if saw_offloaded:
        found_cpu = 0
        for c_idx, g_idx, b_idx, cpu_data in _iter_megatron_offloaded_cpu_buffers(actor):
            found_cpu += 1
            if not _as_bool(torch.isfinite(cpu_data).all()):
                finite = False
            raw = (
                cpu_data.view(torch.uint8).numpy().tobytes()
                if hasattr(cpu_data, 'view') and hasattr(torch, 'uint8')
                else repr(cpu_data.tolist()).encode('utf-8')
            )
            hasher.update(f'offload:{c_idx}:{g_idx}:{b_idx}:'.encode())
            hasher.update(raw)
        if found_cpu == 0:
            finite = False
    return finite, hasher.hexdigest()


def _worker_param_digest(actor):
    """Compute a SHA-256 digest of rank-local trainable parameter bytes."""
    return _worker_digest_and_finite(actor)[1]


# ---------------------------------------------------------------------------
# Coordinator batch slicing, padding, and unpacked microbatch elision helpers
# ---------------------------------------------------------------------------

def _select_rows(batch, indices):
    """Select an ordered list of row indices from a TrainingInputBatch."""
    import torch

    idx = torch.tensor(indices, dtype=torch.long, device='cpu')
    selected = {}
    for key, value in batch.items():
        if value is None:
            selected[key] = None
        else:
            selected[key] = value[idx]
    out = type(batch)(selected)
    out.metadata = dict(batch.metadata) if isinstance(batch.metadata, dict) else batch.metadata
    return out


def _pad_batch_for_dp(batch, dp_size, pad_fn):
    """Pad batch to a multiple of dp_size with loss_mask=0 and advantages=0 on padded rows."""
    real_len = len(batch)
    pad_needed = (-real_len) % dp_size
    if pad_needed == 0:
        return batch
    padded = pad_fn(batch, pad_needed)
    if 'advantages' in padded and padded['advantages'] is not None:
        padded['advantages'][real_len:] = 0
    return padded


def _row_is_zero(adv, loss_mask, end):
    """Return a list[bool] of length ``end`` marking rows with zero gradient contribution."""
    active_adv = adv[:end]
    active_mask = loss_mask[:end]
    zero_mask = ((active_adv == 0) | (active_mask == 0)).all(dim=-1)
    return [bool(x) for x in zero_mask.tolist()]


def _check_finite_on_active(tensor, loss_mask, end, reason):
    """Verify tensor values are finite wherever loss_mask > 0."""
    import torch

    vals = tensor[:end]
    mask = loss_mask[:end]
    active = mask > 0
    if _as_bool(active.any()):
        require(_as_bool(torch.isfinite(vals[active]).all()), invalid(reason))


def _plan_unpacked_elision(is_zero, dp_size, micro_batch_size):
    """Keep mixed microbatches intact in original order; drop only all-zero aligned slots."""
    end = len(is_zero)
    require(dp_size >= 1 and micro_batch_size >= 1, invalid('skyrl_schedule_geometry'))
    padded_len = ((end + dp_size - 1) // dp_size) * dp_size
    per_dp = padded_len // dp_size
    num_slots = (per_dp + micro_batch_size - 1) // micro_batch_size

    kept_by_rank = [[] for _ in range(dp_size)]
    zero_rows = []
    for slot in range(num_slots):
        slot_rows_by_rank = []
        slot_all_zero = True
        for rank in range(dp_size):
            r_start = rank * per_dp + slot * micro_batch_size
            r_end = min(rank * per_dp + (slot + 1) * micro_batch_size, (rank + 1) * per_dp)
            rows = [r for r in range(r_start, r_end) if r < end]
            slot_rows_by_rank.append(rows)
            if any(not is_zero[r] for r in rows):
                slot_all_zero = False
        if slot_all_zero:
            for rows in slot_rows_by_rank:
                zero_rows.extend(rows)
        else:
            for rank, rows in enumerate(slot_rows_by_rank):
                kept_by_rank[rank].extend(rows)

    active_rows = [r for rank_rows in kept_by_rank for r in rank_rows]
    return active_rows, zero_rows


def _verify_witness_outputs_finite(witness_out, expected_rows):
    """Verify every witness forward logprob output is finite."""
    import torch

    outputs = getattr(witness_out, 'loss_fn_outputs', None)
    require(isinstance(outputs, list) and len(outputs) >= expected_rows,
            invalid('skyrl_nonfinite_witness_logprobs'))
    for item in outputs[:expected_rows]:
        require(isinstance(item, dict) and 'logprobs' in item,
                invalid('skyrl_nonfinite_witness_logprobs'))
        lps = item['logprobs']
        if isinstance(lps, (list, tuple)):
            require(all(isinstance(v, (int, float)) and math.isfinite(v) for v in lps),
                    invalid('skyrl_nonfinite_witness_logprobs'))
        else:
            require(_as_bool(torch.isfinite(lps).all()), invalid('skyrl_nonfinite_witness_logprobs'))


def _project_returns(data, end, counts):
    """Shallow-copy batch without 'returns', preserving data for trainer callbacks."""
    if 'returns' not in data or data['returns'] is None:
        return data
    returns = data['returns']
    cols = returns.shape[1] if len(getattr(returns, 'shape', ())) >= 2 else 1
    projected = data.select([key for key in data if key != 'returns'])
    counts['policy_batches_projected'] += 1
    counts['return_elements_omitted'] += end * cols
    return projected


# ---------------------------------------------------------------------------
# Main schedule context manager and completion validator
# ---------------------------------------------------------------------------

def _empty_counters():
    return {
        'policy_steps': 0,
        'policy_batches_projected': 0,
        'return_elements_omitted': 0,
        'rescore_forwards_elided': 0,
        'rescore_forwards_already_absent': 0,
        'empty_cache_rpcs_elided': 0,
        'gradient_rows': 0,
        'dp_padded_rows': 0,
        'witness_rows': 0,
        'witness_forwards': 0,
        'elided_witness_rows': 0,
        'witness_metrics_surrogate': False,
        'all_zero_windows': 0,
        'probe_windows': 0,
        'probe_rows': 0,
        'probe_failures': 0,
        'sync_calls': 0,
        'initial_syncs_elided': 0,
        'stationary_sync_skips': 0,
        'mutated_syncs': 0,
        'async_syncs_retained': 0,
    }


def _install_attr(stack, obj, name, replacement):
    """Patch ``obj.<name>`` and guarantee clean restoration on exit."""
    had_own = name in vars(obj)
    prev = vars(obj).get(name)
    setattr(obj, name, replacement)

    def restore():
        if vars(obj).get(name) is replacement:
            if had_own:
                setattr(obj, name, prev)
            else:
                delattr(obj, name)

    stack.callback(restore)


def _check_owner(trainer, dispatch, policy_group):
    require(trainer.dispatch is dispatch and trainer.policy_model is policy_group
            and dispatch._actor_groups.get('policy') is policy_group,
            invalid('skyrl_schedule_owner'))


@contextmanager
def configured_schedule(trainer, plan):
    """Install configured SkyRL 4-toggle schedule hooks with guaranteed teardown."""
    rf = bool(plan.get('rescore_fusion'))
    rp = bool(plan.get('zero_advantage_row_packing'))
    we = bool(plan.get('witness_elision'))
    fws = bool(plan.get('fast_weight_sync'))
    require(rf or rp or we or fws, invalid('skyrl_schedule_empty'))

    _admit_schedule(trainer, plan)

    dispatch = trainer.dispatch
    policy_group = trainer.policy_model
    actors = policy_group.actor_infos
    lora_cfg_root = getattr(getattr(trainer.cfg.trainer.policy, 'model', None), 'lora', None)
    lora_rank_root = int(getattr(lora_cfg_root, 'rank', 0) or 0) if lora_cfg_root is not None else 0
    init_client = (getattr(trainer, 'inference_engine_client', None)
                   or getattr(dispatch, '_inference_engine_client', None))
    is_lora_mode = lora_rank_root > 0 or bool(getattr(init_client, 'uses_lora_weight_sync', False))
    async_run = getattr(getattr(trainer.cfg.trainer, 'fully_async', None), 'enabled', False) is True
    counts = _empty_counters()
    state = {
        'in_fwd_logprobs': False,
        'fwd_ran_any': False,
        'in_train_critic_and_policy': False,
        'step_weights_mutated': True,
        'step_known_mutated': False,
        'windows_with_zero_rows': 0,
        'last_synced_digests': None,
    }

    orig_empty_cache = dispatch.empty_cache
    orig_stage_data = dispatch.stage_data
    orig_optim_step = dispatch.optim_step
    orig_save_weights = dispatch.save_weights_for_sampler
    orig_skip_policy_forward = trainer._skip_policy_forward
    orig_fwd_logprobs = trainer.fwd_logprobs_values_reward
    orig_execute_step = trainer._execute_training_step
    orig_train_cp = trainer.train_critic_and_policy

    with ExitStack() as stack:
        # --- Worker hook for rescore_fusion ---
        if rf:
            _ray_call_all(actors, _worker_install_rescore_fusion)

            def _restore_workers():
                _ray_call_all(actors, _worker_restore_rescore_fusion)

            stack.callback(_restore_workers)

            def wrapped_skip_policy_forward(training_input):
                _check_owner(trainer, dispatch, policy_group)
                if state['in_fwd_logprobs']:
                    # Async rollout-anchored objectives may already omit this
                    # forward upstream. Do not count that as an Akavion saving.
                    if orig_skip_policy_forward(training_input):
                        counts['rescore_forwards_already_absent'] += 1
                    else:
                        counts['rescore_forwards_elided'] += 1
                    return True
                return orig_skip_policy_forward(training_input)

            def wrapped_fwd_logprobs(training_input):
                _check_owner(trainer, dispatch, policy_group)
                state['in_fwd_logprobs'] = True
                state['fwd_ran_any'] = bool(getattr(trainer, 'has_critic', False)
                                            or getattr(trainer, 'ref_model', None) is not None)
                try:
                    return orig_fwd_logprobs(training_input)
                finally:
                    state['in_fwd_logprobs'] = False
                    state['fwd_ran_any'] = False

            _install_attr(stack, trainer, '_skip_policy_forward', wrapped_skip_policy_forward)
            _install_attr(stack, trainer, 'fwd_logprobs_values_reward', wrapped_fwd_logprobs)

        # --- Shared empty_cache coalescing for rescore_fusion and fast_weight_sync ---
        if rf or fws:
            def wrapped_empty_cache(model=None):
                _check_owner(trainer, dispatch, policy_group)
                if rf and model is None and state['in_fwd_logprobs'] and not state['fwd_ran_any']:
                    counts['empty_cache_rpcs_elided'] += 1
                    return
                if fws and model is None and state['in_train_critic_and_policy']:
                    counts['empty_cache_rpcs_elided'] += 1
                    return
                return orig_empty_cache(model)

            _install_attr(stack, dispatch, 'empty_cache', wrapped_empty_cache)

        # --- Coordinator hook for zero_advantage_row_packing & witness_elision ---
        if rp or we:
            import torch
            from skyrl.backends.skyrl_train.training_batch import pad_training_input_batch
            from skyrl.backends.skyrl_train.utils.loss_normalization import MinibatchLossNormalization
            from skyrl.backends.skyrl_train.workers.worker_utils import reduce_metrics
            from skyrl.train.utils.trainer_utils import finalize_minibatch_rollout_logprob_diff_std

            def wrapped_execute_step(model, data):
                _check_owner(trainer, dispatch, policy_group)
                if model != 'policy':
                    return orig_execute_step(model, data)

                boundaries = data.metadata.get('policy_mini_batch_boundaries')
                require(isinstance(boundaries, list) and len(boundaries) == 1,
                        invalid('skyrl_schedule_boundaries'))
                start, end = boundaries[0]
                require(type(start) is int and type(end) is int and start == 0 and 0 < end <= len(data),
                        invalid('skyrl_schedule_boundaries'))

                normalizations = [MinibatchLossNormalization.from_batch(data[start:end])]
                normalization = normalizations[0]
                prompt_boundaries = data.metadata.get('policy_prompt_boundaries')
                data = trainer._normalize_advantages(data, boundaries, normalizations, prompt_boundaries)

                adv = data['advantages']
                loss_mask = data['loss_mask']
                require(_as_bool(torch.isfinite(adv[:end]).all()), invalid('skyrl_nonfinite_advantages'))
                require(_as_bool(torch.isfinite(loss_mask[:end]).all()), invalid('skyrl_nonfinite_loss_mask'))
                if data.get('action_log_probs') is not None:
                    _check_finite_on_active(data['action_log_probs'], loss_mask, end,
                                            'skyrl_nonfinite_action_log_probs')
                if data.get('rollout_logprobs') is not None:
                    _check_finite_on_active(data['rollout_logprobs'], loss_mask, end,
                                            'skyrl_nonfinite_rollout_logprobs')

                is_zero = _row_is_zero(adv, loss_mask, end)
                projected = _project_returns(data, end, counts)

                dp_size = dispatch.dp_size('policy')
                mbs = trainer.cfg.trainer.micro_train_batch_size_per_gpu
                require(type(dp_size) is int and dp_size >= 1 and type(mbs) is int and mbs >= 1,
                        invalid('skyrl_schedule_geometry'))

                if rp:
                    active_rows = [r for r in range(end) if not is_zero[r]]
                    zero_rows = [r for r in range(end) if is_zero[r]]
                else:
                    active_rows, zero_rows = _plan_unpacked_elision(is_zero, dp_size, mbs)

                counts['policy_steps'] += 1

                # Periodic sampled backward probe (first=8, every=32 windows with zero_rows).
                if zero_rows:
                    state['windows_with_zero_rows'] += 1
                    win = state['windows_with_zero_rows']
                    if win <= _PROBE_FIRST or win % _PROBE_EVERY == 0:
                        probe_sample = zero_rows[:mbs * dp_size]
                        probe_batch = _pad_batch_for_dp(_select_rows(projected, probe_sample),
                                                        dp_size, pad_training_input_batch)
                        probe_refs = orig_stage_data('policy', probe_batch, [(0, len(probe_batch))])
                        try:
                            probe_status = dispatch.forward_backward_from_staged(
                                'policy', probe_refs[0], loss_normalization=normalization)
                            probe_loss = probe_status.metrics.get('policy_loss')
                            grad_checks = _ray_call_all(actors, _worker_check_zero_grads)
                            if (probe_loss is None or not math.isfinite(probe_loss)
                                    or abs(probe_loss) != 0.0
                                    or not all(bool(ok) for ok in grad_checks)):
                                counts['probe_failures'] += 1
                                raise invalid('skyrl_probe_failed')
                        finally:
                            _ray_call_all(actors, _worker_clear_grads)
                        counts['probe_windows'] += 1
                        counts['probe_rows'] += len(probe_sample)

                    # Witness handling for zero_rows.
                    counts['witness_rows'] += len(zero_rows)
                    if not we:
                        witness_batch = _pad_batch_for_dp(_select_rows(projected, zero_rows),
                                                          dp_size, pad_training_input_batch)
                        witness_out = dispatch.forward('policy', witness_batch)
                        _verify_witness_outputs_finite(witness_out, len(zero_rows))
                        counts['witness_forwards'] += 1
                    else:
                        if active_rows:
                            # Preload policy and optimizer onto GPU before finiteness check so
                            # non-probe windows when both forwards are elided never scan offloaded
                            # CPU bfloat16 buffers; forward_backward_from_staged requires this state next.
                            dispatch._ensure_on_gpu('policy', need_optimizer=True, need_model=True)
                            finite_replies = _ray_call_all(actors, _worker_check_params_finite)
                            require(all(bool(ok) for ok in finite_replies),
                                    invalid('skyrl_nonfinite_parameters'))
                        counts['elided_witness_rows'] += len(zero_rows)
                        counts['witness_metrics_surrogate'] = True

                # Gradient update handling for active_rows.
                counts['gradient_rows'] += len(active_rows)
                if active_rows:
                    counts['dp_padded_rows'] += (-len(active_rows)) % dp_size
                    active_batch = _pad_batch_for_dp(_select_rows(projected, active_rows),
                                                     dp_size, pad_training_input_batch)
                    chunk_refs = orig_stage_data('policy', active_batch, [(0, len(active_batch))])
                    status = dispatch.forward_backward_from_staged(
                        'policy', chunk_refs[0], loss_normalization=normalization)
                    grad_norm = orig_optim_step('policy')
                    known_nonzero = (
                        grad_norm is not None
                        and math.isfinite(grad_norm)
                        and float(grad_norm) > 0.0
                    )
                    state['step_weights_mutated'] = not (
                        grad_norm is not None and not math.isfinite(grad_norm)
                    )
                    state['step_known_mutated'] = known_nonzero
                    if known_nonzero:
                        state['last_synced_digests'] = None

                    all_metrics = defaultdict(list)
                    for k, v in status.metrics.items():
                        all_metrics[k].append(v)
                    if grad_norm is not None:
                        all_metrics['grad_norm'].append(grad_norm)
                    reduced_metrics = reduce_metrics(all_metrics, sum_loss_metrics=False)
                    finalize_minibatch_rollout_logprob_diff_std(reduced_metrics)
                    return reduced_metrics

                # All-zero step: zero active rows.
                # Always execute optim_step with exact-zero gradients so AdamW initializes
                # optimizer state, increments step (preserving bias correction beta^t on
                # all subsequent updates), and steps the LR scheduler identically to Baseline.
                counts['all_zero_windows'] += 1
                counts['witness_metrics_surrogate'] = True
                state['step_known_mutated'] = False
                dispatch._ensure_on_gpu('policy', need_optimizer=True, need_model=True)
                worker_info = _ray_call_all(actors, _worker_zero_step_inspect)
                require(all(info['params_finite'] for info in worker_info),
                        invalid('skyrl_nonfinite_parameters'))
                if fws and is_lora_mode and state['last_synced_digests'] is None:
                    pre_replies = _ray_call_all(actors, _worker_digest_and_finite)
                    require(
                        isinstance(pre_replies, list)
                        and len(pre_replies) == len(actors)
                        and all(isinstance(it, tuple) and len(it) == 2 and bool(it[0]) for it in pre_replies),
                        invalid('skyrl_nonfinite_parameters'),
                    )
                    state['last_synced_digests'] = [it[1] for it in pre_replies]
                _ray_call_all(actors, _worker_zero_step_prepare_grads)
                grad_norm = orig_optim_step('policy')
                current_lr = float(worker_info[0]['lr'])
                return {
                    'policy_loss': 0.0,
                    'final_loss': 0.0,
                    'policy_entropy': 0.0,
                    'loss_metrics/clip_ratio': 0.0,
                    'policy_lr': current_lr,
                    'grad_norm': float(grad_norm) if grad_norm is not None else 0.0,
                }

            _install_attr(stack, trainer, '_execute_training_step', wrapped_execute_step)

        # --- Coordinator hooks for fast_weight_sync ---
        if fws:
            def _offload_policy_for_sampling():
                if hasattr(dispatch, 'offload_for_sampling'):
                    dispatch.offload_for_sampling()
                else:
                    gpu_state = getattr(dispatch, '_gpu_state', {}).get('policy')
                    if gpu_state is not None and (gpu_state.model_on_gpu or gpu_state.optimizer_on_gpu):
                        dispatch._offload('policy', offload_optimizer=True, offload_model=True)

            def _verify_params_finite():
                finite_replies = _ray_call_all(actors, _worker_check_params_finite)
                require(
                    isinstance(finite_replies, list)
                    and len(finite_replies) == len(actors)
                    and all(bool(ok) for ok in finite_replies),
                    invalid('skyrl_nonfinite_parameters'),
                )

            def _read_verified_digests():
                replies = _ray_call_all(actors, _worker_digest_and_finite)
                require(
                    isinstance(replies, list)
                    and len(replies) == len(actors)
                    and all(isinstance(item, tuple) and len(item) == 2 and bool(item[0]) for item in replies),
                    invalid('skyrl_nonfinite_parameters'),
                )
                return [item[1] for item in replies]

            def wrapped_train_cp(data):
                _check_owner(trainer, dispatch, policy_group)
                state['in_train_critic_and_policy'] = True
                try:
                    return orig_train_cp(data)
                finally:
                    state['in_train_critic_and_policy'] = False

            _install_attr(stack, trainer, 'train_critic_and_policy', wrapped_train_cp)

            client = (getattr(trainer, 'inference_engine_client', None)
                      or getattr(dispatch, '_inference_engine_client', None))
            # Retain upstream level-2 sleep for full-FT runs that conservatively broadcast;
            # reserve level-1 CPU weight backup/restore for LoRA runs that can skip syncs.
            if (is_lora_mode and client is not None
                    and not async_run and getattr(trainer, 'colocate_all', False) and hasattr(client, 'sleep')):
                orig_sleep = client.sleep

                async def sleep_level_1(*args, **kwargs):
                    if args:
                        return await orig_sleep(1, *args[1:], **kwargs)
                    kwargs['level'] = 1
                    return await orig_sleep(**kwargs)

                _install_attr(stack, client, 'sleep', sleep_level_1)

            async def wrapped_save_weights(model_id=None):
                _check_owner(trainer, dispatch, policy_group)
                counts['sync_calls'] += 1
                if async_run:
                    # The original bracket owns frozen-request resumption, KV
                    # restoration and policy-version publication. Retain it
                    # until transfer-only elision has separate evidence.
                    counts['async_syncs_retained'] += 1
                    counts['mutated_syncs'] += 1
                    return await orig_save_weights(model_id=model_id)
                active_client = (getattr(dispatch, '_inference_engine_client', None)
                                 or getattr(trainer, 'inference_engine_client', None))
                uses_lora_sync = bool(getattr(active_client, 'uses_lora_weight_sync', False))
                effective_lora = is_lora_mode or uses_lora_sync

                # Win 1: elide redundant step-0 sync before training starts, after
                # confirming vLLM is awake and verifying initial parameter finiteness.
                resume_none = trainer.cfg.trainer.resume_mode in (None, 'none')
                lora_cfg = getattr(getattr(trainer.cfg.trainer.policy, 'model', None), 'lora', None)
                init_adapter = getattr(lora_cfg, 'init_adapter_path', None)
                client_sleeping = (
                    bool(await active_client.is_sleeping())
                    if model_id is None and active_client is not None and hasattr(active_client, 'is_sleeping')
                    else False
                )
                if (trainer.global_step == 0 and resume_none and not init_adapter
                        and not uses_lora_sync and model_id is None):
                    if not client_sleeping:
                        if effective_lora:
                            state['last_synced_digests'] = _read_verified_digests()
                        else:
                            _verify_params_finite()
                            state['last_synced_digests'] = None
                        if getattr(dispatch, 'colocate_all', False):
                            _offload_policy_for_sampling()
                        counts['initial_syncs_elided'] += 1
                        dispatch.last_weight_sync_seconds = 0.0
                        return

                # Full-FT conservatively broadcasts without speculative full-parameter CPU SHA-256.
                if not effective_lora:
                    state['step_known_mutated'] = False
                    state['last_synced_digests'] = None
                    if model_id is None:
                        if (hasattr(dispatch, '_ensure_on_gpu')
                                and (not getattr(dispatch, 'colocate_all', False) or client_sleeping)):
                            dispatch._ensure_on_gpu('policy', need_optimizer=False, need_model=True)
                        _verify_params_finite()
                        counts['mutated_syncs'] += 1
                        return await orig_save_weights()
                    counts['mutated_syncs'] += 1
                    return await orig_save_weights(model_id=model_id)

                # Win 2 (LoRA): elide broadcast on provably bitwise-stationary steps (global_step >= 1).
                if model_id is None and (rp or we) and (
                    state['step_known_mutated'] or (trainer.global_step == 0)
                ):
                    state['step_known_mutated'] = False
                    _verify_params_finite()
                    counts['mutated_syncs'] += 1
                    result = await orig_save_weights()
                    state['last_synced_digests'] = None
                    return result

                state['step_known_mutated'] = False
                digests = _read_verified_digests() if model_id is None else None
                if (trainer.global_step >= 1 and model_id is None
                        and state['last_synced_digests'] is not None
                        and digests == state['last_synced_digests']):
                    if getattr(dispatch, 'colocate_all', False):
                        _offload_policy_for_sampling()
                        if active_client is not None:
                            is_sleeping = (await active_client.is_sleeping()
                                           if hasattr(active_client, 'is_sleeping') else True)
                            if is_sleeping:
                                await active_client.wake_up(tags=['weights'])
                                await active_client.wake_up(tags=['kv_cache'])
                    counts['stationary_sync_skips'] += 1
                    dispatch.last_weight_sync_seconds = 0.0
                    return

                counts['mutated_syncs'] += 1
                if model_id is None:
                    result = await orig_save_weights()
                    state['last_synced_digests'] = digests
                    return result
                return await orig_save_weights(model_id=model_id)

            _install_attr(stack, dispatch, 'save_weights_for_sampler', wrapped_save_weights)

        yield counts


def validate_schedule_completion(counts, completed_steps, plan):
    """Verify configured schedule hooks ran as expected across completed steps."""
    require(type(completed_steps) is int and completed_steps > 0 and isinstance(counts, dict),
            invalid('skyrl_schedule_unused'))
    rf = bool(plan.get('rescore_fusion'))
    rp = bool(plan.get('zero_advantage_row_packing'))
    we = bool(plan.get('witness_elision'))
    fws = bool(plan.get('fast_weight_sync'))

    if rf:
        require(counts['rescore_forwards_elided'] + counts.get('rescore_forwards_already_absent', 0)
                == completed_steps, invalid('skyrl_schedule_unused'))
    if rp or we:
        require(counts['policy_steps'] == completed_steps, invalid('skyrl_schedule_unused'))
        require(counts['probe_failures'] == 0, invalid('skyrl_probe_failed'))
        if counts['witness_rows'] > 0:
            require(counts['probe_windows'] > 0, invalid('skyrl_schedule_unused'))
            if we:
                require(counts['elided_witness_rows'] == counts['witness_rows']
                        and counts['witness_forwards'] == 0, invalid('skyrl_schedule_unused'))
            else:
                require(counts['elided_witness_rows'] == 0
                        and counts['witness_forwards'] > 0, invalid('skyrl_schedule_unused'))
    if fws:
        require(counts['sync_calls'] >= completed_steps
                and counts['initial_syncs_elided'] + counts['stationary_sync_skips'] + counts['mutated_syncs']
                == counts['sync_calls'], invalid('skyrl_schedule_unused'))
