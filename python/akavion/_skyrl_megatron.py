"""SkyRL Megatron's projected policy input for the pinned synchronous GRPO trainer."""
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
import sys
import time
from types import CodeType

from akavion_runtime.status import Refusal, invalid, require, unsupported


# SkyRL 0c1a0f02cd5726ffe28f41cb8f1e75f14c573a95.
_BATCH_SHA = 'd388446d5d862c6187a3660a7eea604485532ed0a89693bc648297c7e0937edf'
_DISPATCH_SHA = '1767ecc4d5b446798e746ebed8c1f55f7ff58822f9ee196390fae3e448357557'
_MESH_SHA = 'cc1eb0e4045850c8a5cc02cbce49675a8bc0692b2513ada6771f416d3ef9f407'
_WORKER_SHA = '186cbffcaa4961eb649271ce7127fdce35747d2b166f71e447b2c2ebc8f36a91'
_ITERATOR_SHA = '72061628570924bbb0d495f4c0e950e7323255f7da00f29ebd72f99ea8fa07b8'
_EXPERIENCE_SHA = '94af266e217c1e0a3155ebe144d83b00a92ea8fd162dea61f8052bccc48fc0d7'
_WORKER_REFUSALS = frozenset({
    'skyrl_projection_worker', 'skyrl_projection_worker_stack', 'skyrl_projection_worker_method',
    'skyrl_source_mismatch', 'skyrl_loaded_method_mismatch', 'runtime_source_changed',
})
_WORKER_STACK = {
    'megatron-core': '0.21.0+73c11cf61',
    'megatron-bridge': '0.8.0+52eccef3',
    'torch': '2.14.0+cu130',
    'ray': '2.60.1',
}


def project_policy_batch(batch):
    """Return a shallow staging view. SkyRL keeps its original batch for callbacks."""
    import torch
    from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch

    require(type(batch) is TrainingInputBatch, unsupported('skyrl_projection_batch'))
    returns, advantages = batch.get('returns'), batch.get('advantages')
    require(type(returns) is torch.Tensor and type(advantages) is torch.Tensor
            and returns.device.type == 'cpu' and returns.ndim == 2
            and returns.shape == advantages.shape and returns.shape[0] == len(batch)
            and returns.numel() > 0, unsupported('skyrl_projection_returns'))
    return batch.select([key for key in batch if key != 'returns'])


def _ray_method(actor, name):
    """Unwrap Ray's one method tracing shim and reject other actor overrides."""
    from ray.util.tracing import tracing_helper

    method = getattr(actor, name)
    require(getattr(method, '__self__', None) is actor,
            unsupported('skyrl_projection_worker_method'))
    function = method.__func__
    if getattr(function, '__ray_tracing_wrapped__', False):
        span_factory = next(code for code in tracing_helper._inject_tracing_into_class.__code__.co_consts
                            if isinstance(code, CodeType) and code.co_name == 'span_wrapper')
        span_body = next(code for code in span_factory.co_consts if isinstance(code, CodeType))
        require(function.__code__ == span_body and function.__code__.co_freevars == ('method',)
                and function.__closure__[0].cell_contents is function.__wrapped__,
                unsupported('skyrl_projection_worker_method'))
        function = function.__wrapped__
    return function


def _admit_worker(actor):
    """Run once in each live policy actor, before the first rollout."""
    from skyrl.backends.skyrl_train import training_batch
    from skyrl.backends.skyrl_train.workers import worker_utils
    from skyrl.backends.skyrl_train.workers.megatron import megatron_worker
    from skyrl.train.dataset import replay_buffer
    from .skyrl import _verify_module

    try:
        matches = all(version(name) == expected for name, expected in _WORKER_STACK.items())
    except PackageNotFoundError:
        matches = False
    require(matches, unsupported('skyrl_projection_worker_stack'))
    require(getattr(type(actor), '__ray_actor_class__', None) is megatron_worker.MegatronPolicyWorkerBase
            and actor.cfg.strategy == 'megatron', unsupported('skyrl_projection_worker'))
    _verify_module(training_batch, _BATCH_SHA, ('TensorBatch.chunk',))
    _verify_module(replay_buffer, _EXPERIENCE_SHA)
    _verify_module(worker_utils, _ITERATOR_SHA,
                   ('BaseBatchIterator.batch_to_experience', 'get_microbatch_iterator'))
    host = _ray_method(actor, '_host_microbatch')
    counted = _ray_method(actor, 'forward_backward')
    # The sole SkyRL wrapper records elapsed time and delegates to the same
    # forward_backward function exposed through functools.wraps.
    body = getattr(counted, '__wrapped__', None)
    require(body is not None and counted.__code__ == megatron_worker._counts_train_compute(body).__code__
            and counted.__code__.co_freevars == ('method',)
            and counted.__closure__[0].cell_contents is body,
            unsupported('skyrl_projection_worker_method'))
    methods = {'MegatronWorker._host_microbatch': host,
               'MegatronPolicyWorkerBase.forward_backward': body}
    _verify_module(megatron_worker, _WORKER_SHA, (*methods, '_counts_train_compute'),
                   function_overrides=methods)
    return actor._rank, actor._world_size


def _worker_receipt(actor):
    """Return allowlisted startup facts. Remote exception text stays on the actor."""
    try:
        from akavion_runtime import native
        from ._profile import check_sources

        # The checked native artifact embeds the package's Python source
        # manifest. Validate the actual local files before reporting its hash.
        check_sources()
        identity = native.binding()['artifact_sha256']
        rank, world = _admit_worker(actor)
        return rank, world, identity
    except Refusal as error:
        if type(error.reason) is str and error.reason in _WORKER_REFUSALS:
            return error.reason
        return None
    except ImportError:
        return 'skyrl_projection_worker_stack'
    except Exception:
        return None


def _check_policy_workers(actors, identity, timeout):
    import ray

    end = time.monotonic() + timeout
    try:
        refs = [info.handle.__ray_call__.remote(_worker_receipt) for info in actors]
        replies = ray.get(refs, timeout=max(0.0, end - time.monotonic()))
    except ray.exceptions.GetTimeoutError:
        raise unsupported('skyrl_projection_worker_timeout') from None
    except Exception:
        # Includes an actor that cannot deserialize the callback or import the SDK.
        raise unsupported('skyrl_projection_worker_admission') from None
    size = len(actors)
    require(type(replies) is list and len(replies) == size, unsupported('skyrl_projection_worker_admission'))
    for reply in replies:
        if type(reply) is str and reply in _WORKER_REFUSALS:
            raise unsupported(reply)
        require(type(reply) is tuple and len(reply) == 3 and type(reply[2]) is str,
                unsupported('skyrl_projection_worker_admission'))
    require(all(reply[2] == identity for reply in replies), unsupported('skyrl_projection_worker_artifact'))
    # Pure TP maps each worker global rank to that handle's tensor rank.
    # Ray.get preserves the order of the submitted actor calls.
    require(all(type(rank) is int and type(world) is int and world == size and rank == actor.rank.tp
                for actor, (rank, world, _) in zip(actors, replies, strict=True))
            and {rank for rank, _, _ in replies} == set(range(size)),
            unsupported('skyrl_projection_worker_ranks'))


def _admit_dispatch(trainer):
    from akavion_runtime import native
    from skyrl.backends.skyrl_train import training_batch
    from skyrl.backends.skyrl_train.distributed import dispatch as mesh
    from skyrl.backends.skyrl_train.workers import worker_dispatch
    from skyrl.backends.skyrl_train.workers.megatron import megatron_worker
    from skyrl.env_vars import SKYRL_RAY_PG_TIMEOUT_IN_S
    from skyrl.train.trainer import RayPPOTrainer
    from skyrl.train.utils import deadline
    from .skyrl import _verify_module

    require(type(trainer) is RayPPOTrainer and trainer.cfg.trainer.strategy == 'megatron'
            and trainer.cfg.trainer.algorithm.advantage_estimator == 'grpo',
            unsupported('skyrl_projection_trainer'))
    dispatch = trainer.dispatch
    require(type(dispatch) is worker_dispatch.WorkerDispatch and dispatch.cfg is trainer.cfg
            and dispatch.stage_data.__func__ is worker_dispatch.WorkerDispatch.stage_data
            and 'stage_data' not in vars(dispatch)
            and trainer._execute_training_step.__func__ is RayPPOTrainer._execute_training_step,
            unsupported('skyrl_projection_dispatch'))
    group = trainer.policy_model
    require(dispatch._actor_groups['policy'] is group and group.ray_actor_type is megatron_worker.PolicyWorker,
            unsupported('skyrl_projection_policy_group'))
    _verify_module(training_batch, _BATCH_SHA,
                   ('TensorBatch.select', 'TensorBatch.chunk', 'TensorBatch.__getitem__'))
    _verify_module(worker_dispatch, _DISPATCH_SHA, ('WorkerDispatch.stage_data',))
    _verify_module(mesh, _MESH_SHA, ('MeshDispatch.stage_chunks', 'split_for_dp'),
                   function_overrides={'MeshDispatch.stage_chunks': mesh.MeshDispatch.stage_chunks.__func__})

    actors = group.actor_infos
    require(0 < len(actors) and len(actors) == actors[0].rank.world_size,
            unsupported('skyrl_projection_policy_group'))
    # Reuse SkyRL's configured Ray startup budget, respecting any shorter
    # enclosing operation deadline. No policy staging hook is installed yet.
    timeout = SKYRL_RAY_PG_TIMEOUT_IN_S
    remaining = deadline.remaining()
    if remaining is not None:
        timeout = min(timeout, remaining)
    require(timeout > 0, unsupported('skyrl_projection_worker_timeout'))
    _check_policy_workers(actors, native.binding()['artifact_sha256'], timeout)


@contextmanager
def policy_input_projection(trainer):
    """Project only the synchronous trainer's own policy update staging calls."""
    _admit_dispatch(trainer)
    dispatch = trainer.dispatch
    stage = dispatch.stage_data
    execute_code = trainer._execute_training_step.__func__.__code__
    policy_group = trainer.policy_model
    counts = {'policy_batches_projected': 0, 'return_elements_omitted': 0}

    def project_stage(is_update, model, data, mini_batch_boundaries):
        # The scoring forward can also use policy stage_data, as can critic
        # updates and callbacks. Only _execute_training_step owns this use.
        if not is_update or model != 'policy':
            return stage(model, data, mini_batch_boundaries)
        require(trainer.dispatch is dispatch and trainer.policy_model is policy_group
                and dispatch._actor_groups['policy'] is policy_group,
                invalid('skyrl_projection_owner'))
        projected = project_policy_batch(data)
        # Boundaries can exclude trailing rollout padding. Count logical
        # staged input elements, independent of Ray encoding or DP padding.
        rows = 0
        for start, end in mini_batch_boundaries:
            require(type(start) is int and type(end) is int and 0 <= start < end <= len(data),
                    invalid('skyrl_projection_boundaries'))
            rows += end - start
        require(rows > 0, invalid('skyrl_projection_boundaries'))
        staged = stage(model, projected, mini_batch_boundaries)
        counts['policy_batches_projected'] += 1
        counts['return_elements_omitted'] += rows * data['returns'].shape[1]
        return staged

    from akavion_runtime.native import with_caller_identity
    stage_data = with_caller_identity(project_stage, execute_code, trainer)
    dispatch.stage_data = stage_data
    try:
        yield counts
        require(vars(dispatch).get('stage_data') is stage_data, invalid('skyrl_projection_owner'))
    finally:
        if vars(dispatch).get('stage_data') is stage_data:
            del dispatch.stage_data
