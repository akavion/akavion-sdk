"""SDK hooks for the Slime (Megatron) GRPO Ray training coordinator.

The decorated entrypoint keeps Slime's own ``train.py`` loop. Akavion intercepts
``slime.ray.placement_group.create_training_models`` once, on the decorated
owner thread, to bind the policy workers, observe the rollout order and (for
optimized arms) install the worker schedule and weight-sync coordination.
"""
from argparse import Namespace
from contextlib import ExitStack, contextmanager
import inspect
import json
from pathlib import Path
import sys
import threading
from types import ModuleType

from akavion_runtime import rollout as rollout_cfg
from akavion_runtime.status import Refusal, invalid, require, unsupported

from ._local_telemetry import LocalMonitor
from ._miles_slime_common import (
    ALLOWED_GPU_COUNTS,
    SCHEDULE_TOGGLES,
    admit_dense_model_config,
    install_attr,
    load_model_config_bytes,
    merge_worker_counters,
    validate_schedule_completion,
    verify_module,
    worker_gpu_descriptor,
)

SOURCE_COMMIT = '8ec3d9edd9d19ac08e989770dad502f9e3d4db89'
PLACEMENT_GROUP_SHA = '514502378e1bcb29f214fa02b8351edd7e4c1d4ca26015e7098711918e6d014a'
ACTOR_GROUP_SHA = 'ded0c12645992c7ab5c7034a91b418f195a6109dda02c3af0d0548804f39340c'
_COORDINATOR_LOCK = threading.Lock()
_MISSING = object()


def _mismatch():
    return dict(mismatch_reason='slime_source_mismatch', method_reason='slime_loaded_method_mismatch')


def _coordinator_modules():
    """Verify pinned Slime coordinator modules and live methods once, before training."""
    try:
        import ray  # noqa: F401
        from slime.ray import actor_group, placement_group
    except ImportError:
        raise unsupported('slime_framework_unavailable') from None
    verify_module(placement_group, PLACEMENT_GROUP_SHA,
                  ('create_training_models', 'create_actor_model', 'allocate_train_group'), **_mismatch())
    verify_module(actor_group, ACTOR_GROUP_SHA,
                  ('RayTrainGroup.__init__', 'RayTrainGroup._allocate_gpus_for_actor', 'RayTrainGroup.async_train',
                   'RayTrainGroup.update_weights', 'RayTrainGroup.create'), **_mismatch())
    require(placement_group.RayTrainGroup is actor_group.RayTrainGroup, unsupported('slime_loaded_method_mismatch'))
    return placement_group, actor_group.RayTrainGroup


def _arg(args, name, default=_MISSING):
    value = getattr(args, name, default)
    require(value is not _MISSING, unsupported('slime_recipe_unsupported'))
    return value


def _plan_toggles(plan):
    return tuple(bool(plan.get(k)) for k in SCHEDULE_TOGGLES) if isinstance(plan, dict) else (False,) * 4


def _single_update(args):
    rbs, n, gbs = (_arg(args, k, None) for k in ('rollout_batch_size', 'n_samples_per_prompt', 'global_batch_size'))
    return (type(rbs) is int and type(n) is int and type(gbs) is int and rbs > 0 and n > 0
            and rbs * n == gbs and _arg(args, 'num_steps_per_rollout', None) in (None, 1))


def admit_recipe(args, plan=None, *, require_horizon=False):
    """Admit Slime's static recipe, model and topology once before training."""
    require(isinstance(args, Namespace), unsupported('slime_args_argument_required'))
    require(_arg(args, 'train_backend', 'megatron') == 'megatron'
            and _arg(args, 'advantage_estimator') == 'grpo'
            and _arg(args, 'loss_type') == 'policy_loss'
            and not _arg(args, 'use_critic', False)
            and not _arg(args, 'use_opd', False)
            and not _arg(args, 'debug_rollout_only', False)
            and not _arg(args, 'debug_train_only', False)
            and not _arg(args, 'release_train', False),
            unsupported('slime_recipe_unsupported'))
    start = _arg(args, 'start_rollout_id', None)
    horizon = _arg(args, 'num_rollout', None)
    require(start in (None, 0) and type(start) is not bool
            and (horizon is None and not require_horizon
                 or type(horizon) is int and 0 < horizon <= (1 << 63) - 1),
            unsupported('fresh_horizon_required'))
    gpus = _arg(args, 'actor_num_gpus_per_node', None)
    tp = _arg(args, 'tensor_model_parallel_size', 1)
    require(_arg(args, 'actor_num_nodes', None) == 1 and type(gpus) is int and gpus in ALLOWED_GPU_COUNTS
            and type(tp) is int and tp >= 1 and gpus % tp == 0
            and _arg(args, 'pipeline_model_parallel_size', 1) == 1
            and _arg(args, 'context_parallel_size', 1) == 1
            and _arg(args, 'expert_model_parallel_size', 1) == 1
            and _arg(args, 'virtual_pipeline_model_parallel_size', None) is None,
            unsupported('slime_actor_topology'))
    env = _arg(args, 'train_env_vars', None)
    require(env is None or type(env) is dict and all(not str(k).startswith('AKAVION_') for k in env),
            unsupported('slime_recipe_unsupported'))

    rf, rp, we, _fws = _plan_toggles(plan)
    if rf or rp or we:
        for name in ('hidden_dropout', 'attention_dropout'):
            value = _arg(args, name, 0.0)
            require(type(value) is not bool and value in (None, 0, 0.0),
                    unsupported('slime_recipe_unsupported'))
    if rf:
        require(_single_update(args)
                and _arg(args, 'kl_coef', 0) == 0
                and not _arg(args, 'use_rollout_logprobs', False)
                and not _arg(args, 'get_mismatch_metrics', False)
                and (not _arg(args, 'use_routing_replay', False) or _arg(args, 'use_rollout_routing_replay', False)),
                unsupported('slime_recipe_unsupported'))
    if rp or we:
        require(not _arg(args, 'use_kl_loss', False) and _arg(args, 'kl_coef', 0) == 0
                and _arg(args, 'entropy_coef', 0.0) == 0, unsupported('slime_kl_or_entropy_blocks_elision'))
        require(_single_update(args)
                and bool(getattr(args, 'compute_advantages_and_returns', True))
                and not _arg(args, 'use_tis', False)
                and not _arg(args, 'use_opsm', False)
                and not _arg(args, 'enable_mtp_training', False)
                and not getattr(args, 'use_score_centering', False)
                # A token-count normalizer would change with the packed subset.
                and not _arg(args, 'calculate_per_token_loss', False)
                and not _arg(args, 'get_mismatch_metrics', False)
                and not _arg(args, 'use_routing_replay', False)
                and not _arg(args, 'reset_optimizer_states', False)
                and not _arg(args, 'overlap_grad_reduce', False)
                and not _arg(args, 'overlap_param_gather', False)
                and _arg(args, 'rollout_data_postprocess_path', None) is None
                and _arg(args, 'custom_megatron_before_train_step_hook_path', None) is None
                and _arg(args, 'custom_megatron_before_log_prob_hook_path', None) is None
                and getattr(args, 'custom_pg_loss_reducer_function_path', None) is None
                and getattr(args, 'save_debug_train_data', None) is None,
                unsupported('slime_recipe_unsupported'))

    data = load_model_config_bytes(_arg(args, 'hf_checkpoint', None), unavailable_reason='slime_framework_unavailable',
                                   unsupported_reason='slime_model_config_unsupported')
    admit_dense_model_config(data, reason='slime_model_config_unsupported')
    model_config = json.loads(data.decode('utf-8'))
    if rollout_cfg._extract_ngram_config('slime', args)[1] is not None:
        regime_raw = getattr(args, 'workload_regime', None) or getattr(args, 'rm_type', None)
        raw_rbs = getattr(args, 'rollout_batch_size', 0)
        raw_n = getattr(args, 'n_samples_per_prompt', 1)
        rbs = rollout_cfg.parse_nonneg_int(0 if raw_rbs is None else raw_rbs, field_name='rollout_batch_size')
        n_samples = rollout_cfg.parse_nonneg_int(1 if raw_n is None else raw_n, field_name='n_samples_per_prompt')
        rollout_cfg.audit_adapter_ngram_if_configured(
            'slime',
            args,
            model_config=model_config,
            workload_regime=rollout_cfg.infer_workload_regime(regime_raw),
            temperature=getattr(args, 'rollout_temperature', None),
            logprobs_requested=bool(getattr(args, 'use_rollout_logprobs', False)),
            logprobs_mode='',
            batch_pool_size=rbs * n_samples,
            on_ngram_violation='refuse',
        )
    return model_config


def configure_rollout(
    args,
    *,
    model_config=None,
    workload_regime=None,
    enable_ngram=False,
    batch_pool_size=0,
    token_only_rewards=False,
    on_ngram_unavailable='baseline',
):
    """Apply hardened SGLang rollout flags and optional opt-in ngram (k = 4) to Slime Namespace."""
    regime = rollout_cfg.infer_workload_regime(
        workload_regime if workload_regime is not None else (getattr(args, 'workload_regime', None) or getattr(args, 'rm_type', None))
    )
    guards = rollout_cfg._extract_decoding_guards('slime', args)
    ngram_facts = None
    if enable_ngram:
        require(isinstance(model_config, dict), invalid('rollout_model_config_invalid'))
        raw_temp = getattr(args, 'rollout_temperature', None)
        require(raw_temp is not None, invalid('rollout_sampling_param_invalid', 'rollout_temperature'))
        temp = rollout_cfg.parse_finite_float(raw_temp, field_name='rollout_temperature')
        raw_rbs = getattr(args, 'rollout_batch_size', 0)
        raw_n = getattr(args, 'n_samples_per_prompt', 1)
        rbs = rollout_cfg.parse_nonneg_int(0 if raw_rbs is None else raw_rbs, field_name='rollout_batch_size')
        n_samples = rollout_cfg.parse_nonneg_int(1 if raw_n is None else raw_n, field_name='n_samples_per_prompt')
        bsz = rollout_cfg.parse_nonneg_int(batch_pool_size if batch_pool_size else (rbs * n_samples), field_name='batch_pool_size')
        ngram_facts = rollout_cfg.facts_from_model_config(
            model_config,
            engine='sglang',
            workload_regime=regime,
            batch_pool_size=bsz,
            temperature=temp,
            logprobs_requested=bool(getattr(args, 'use_rollout_logprobs', False)),
            logprobs_mode='',
            beam_search=guards['beam_search'],
            custom_logits_processor=guards['custom_logits_processor'],
            structured_outputs=guards['structured_outputs'],
        )
    built = rollout_cfg.build_rollout_config(
        'slime',
        'sglang',
        logprobs_requested=bool(getattr(args, 'use_rollout_logprobs', False)),
        multi_turn=True,
        token_only_rewards=token_only_rewards,
        ngram_facts=ngram_facts,
        on_ngram_unavailable=on_ngram_unavailable,
    )
    final_cfg, _applied = rollout_cfg.apply_and_finalize_rollout_config(
        args, built, on_unavailable=on_ngram_unavailable
    )
    return final_cfg


def _sync_elision_allowed(args, model_config):
    """Weight-sync elision needs engines that retain weights between updates and no recovery path."""
    return (not getattr(args, 'offload_rollout', True) and not getattr(args, 'offload_train', True)
            and not getattr(args, 'rollout_external', False) and not getattr(args, 'use_fault_tolerance', False)
            and getattr(args, 'update_weight_mode', 'full') == 'full'
            and getattr(args, 'update_weight_transport', None) not in ('disk', 'straw')
            and getattr(args, 'flush_cache_interval', 1) == 1
            and not getattr(args, 'buffer_sort_by_staleness', False)
            and not getattr(args, 'check_weight_update_equal', False)
            and not model_config.get('quantization_config')
            and getattr(args, 'sglang_quantization', None) is None)


def _initial_elision_allowed(args, model_config, group):
    """Trainer weights were read from the very bf16 HuggingFace files the fresh engines loaded."""
    try:
        same_files = Path(args.load).resolve() == Path(args.hf_checkpoint).resolve()
    except (TypeError, OSError):
        return False
    return (same_files and (Path(args.hf_checkpoint) / 'config.json').is_file()
            and not (Path(args.load) / 'latest_checkpointed_iteration.txt').exists()
            and bool(getattr(args, 'bf16', False)) and model_config.get('torch_dtype') == 'bfloat16'
            and getattr(args, 'sglang_dtype', None) in (None, 'auto', 'bfloat16')
            and getattr(group.args, 'update_weight_start_version', 0) in (0, None))


def _worker_gpu(_actor):
    return worker_gpu_descriptor()


def _discover_gpus(handles, world):
    from ._usage import deduplicate_gpu_descriptors, descriptors_from_nvidia_smi
    found = []
    try:
        if handles and all(hasattr(h, '__ray_call__') for h in handles):
            import ray
            raw = ray.get([h.__ray_call__.remote(_worker_gpu) for h in handles])
            found = deduplicate_gpu_descriptors([item for item in raw if item is not None], max_gpus=world)
    except Exception:
        found = []
    if len(found) < world:
        try:
            found = deduplicate_gpu_descriptors([*found, *descriptors_from_nvidia_smi(max_gpus=world)],
                                                max_gpus=world)
        except Exception:
            pass
    return found


def _accounting_world(args):
    world = args.actor_num_nodes * args.actor_num_gpus_per_node
    rollout = getattr(args, 'rollout_num_gpus', 0) or 0
    if not getattr(args, 'colocate', False) and not getattr(args, 'rollout_external', False):
        world += int(rollout)
    return max(1, min(4096, world))


def _bind_args(function, args, kwargs):
    binding = inspect.signature(function).bind(*args, **kwargs)
    found = [v for v in binding.arguments.values()
             if isinstance(v, Namespace) and hasattr(v, 'advantage_estimator')]
    require(len(found) == 1, unsupported('slime_args_argument_required'))
    return found[0]


@contextmanager
def _coordinator_lease():
    require(_COORDINATOR_LOCK.acquire(blocking=False), invalid('slime_coordinator_busy'))
    try:
        yield
    finally:
        _COORDINATOR_LOCK.release()


def run(function, args, kwargs, context):
    """Route one Slime train loop on the decorated coordinator's own thread."""
    from . import ACTIVE
    from ._profile import check_sources

    with _coordinator_lease():
        check_sources()
        placement_group, group_type = _coordinator_modules()
        entry_args = _bind_args(function, args, kwargs)
        admit_recipe(entry_args, context.plan)
        original = placement_group.create_training_models
        owner = _Owner(context, group_type)
        thread = threading.get_ident()

        def routed(run_args, pgs, rollout_manager, actor_cls=None):
            if ACTIVE.get() is not context or threading.get_ident() != thread:
                return original(run_args, pgs, rollout_manager, actor_cls=actor_cls)
            try:
                require(actor_cls is None, unsupported('slime_custom_actor_unsupported'))
                require(not context.constructed, invalid('akavion_multiple_trainers'))
                context.constructed = True
                return owner.create(original, run_args, pgs, rollout_manager)
            except BaseException as error:
                context.guard_failure = error
                raise

        with ExitStack() as stack:
            from ._owner_usage import prepare_context
            prepare_context(stack, context, 'slime_grpo',
                            single_node=getattr(entry_args, 'colocate', False) is True
                            and not getattr(entry_args, 'rollout_external', False))
            # Entrypoints usually bind the function by name (``from ... import create_training_models``).
            for module in list(sys.modules.values()):
                if isinstance(module, ModuleType) and vars(module).get('create_training_models') is original:
                    install_attr(stack, module, 'create_training_models', routed)
            stack.callback(owner.release)
            result = function(*args, **kwargs)
        if context.guard_failure is not None:
            raise context.guard_failure
        require(context.constructed, unsupported('slime_entrypoint_requires_create_training_models'))
        owner.finalize()
        return result


class _Owner:
    """Coordinator-side state for one Slime run (one RayTrainGroup)."""

    def __init__(self, context, group_type):
        self.context, self.group_type = context, group_type
        self.plan = context.plan
        self.toggles = _plan_toggles(self.plan)
        self.scheduled = any(self.toggles)
        self.group = self.args = self.model_config = None
        self.horizon = None
        self.completed = 0
        self.worker_counters = []
        self.sync = dict(sync_calls=0, initial_syncs_elided=0, stationary_sync_skips=0, mutated_syncs=0)
        self.last_synced_digests = None
        self.stack = ExitStack()

    def release(self):
        self.stack.close()

    def create(self, original, run_args, pgs, rollout_manager):
        context = self.context
        self.model_config = admit_recipe(run_args, self.plan, require_horizon=True)
        self.args, self.horizon = run_args, run_args.num_rollout
        actor_cls = None
        had_env = 'train_env_vars' in vars(run_args)
        previous_env = getattr(run_args, 'train_env_vars', None)
        if self.scheduled:
            from akavion_runtime import native
            from ._slime_schedule import build_slime_actor_class, worker_env
            actor_cls = build_slime_actor_class()
            # RayTrainGroup deep-copies args; never mutate the customer's dict in place.
            run_args.train_env_vars = {**(previous_env or {}),
                                       **worker_env(self.plan, native.binding()['artifact_sha256'])}
        try:
            actor_model, critic_model = original(run_args, pgs, rollout_manager, actor_cls=actor_cls)
        except Exception as error:
            cause = getattr(error, 'cause', None) or error.__cause__
            if isinstance(cause, Refusal):
                raise cause from error
            raise
        finally:
            if had_env:
                run_args.train_env_vars = previous_env
            elif 'train_env_vars' in vars(run_args):
                del run_args.train_env_vars
        require(critic_model is None, unsupported('slime_recipe_unsupported'))
        require(type(actor_model) is self.group_type and actor_model.role == 'actor'
                and actor_model.async_train.__func__ is self.group_type.async_train
                and actor_model.update_weights.__func__ is self.group_type.update_weights
                and not {'async_train', 'update_weights'} & set(vars(actor_model)),
                unsupported('slime_trainer_modified'))
        handles = list(actor_model._actor_handlers)
        world = run_args.actor_num_nodes * run_args.actor_num_gpus_per_node
        require(len(handles) == world, unsupported('slime_actor_topology'))
        require(run_args.start_rollout_id == 0, unsupported('fresh_horizon_required'))
        self.group = actor_model
        accounting = _accounting_world(run_args)
        monitor = context.monitor = LocalMonitor(
            context.directory, self.plan['composition'], context.report_interval,
            run_id=context.telemetry_id, persistent=context.telemetry_persistent,
            state_fallback=context.telemetry_state_fallback, client=context.verified_client)
        monitor.start('slime_grpo', self.horizon, world_size=accounting, gpus=_discover_gpus(handles, accounting))
        from ._owner_usage import bind_router, router_receipt
        try:
            import ray
            routers = ray.get(rollout_manager.__ray_call__.remote(router_receipt), timeout=5)
            bind_router(context, run_args, routers=routers)
        except Exception:
            monitor.errors += 1
            monitor.setup_error = 'engine_router_unavailable'
        context.slime_report = dict(source_commit=SOURCE_COMMIT, backend='megatron', world_size=world,
                                    completed_steps=0, counters={})
        install_attr(self.stack, actor_model, 'async_train', self._async_train(actor_model.async_train))
        install_attr(self.stack, actor_model, 'update_weights', self._update_weights(actor_model.update_weights))
        return actor_model, critic_model

    def _check_owner(self):
        from . import ACTIVE
        require(ACTIVE.get() is self.context and self.context.guard_failure is None, invalid('slime_update_order'))

    def _guard(self, body):
        try:
            return body()
        except BaseException as error:
            self.context.guard_failure = error
            raise

    def _async_train(self, original):
        def async_train(rollout_id, rollout_data_ref, external_data=None):
            def body():
                import ray
                self._check_owner()
                require(type(rollout_id) is int and rollout_id == self.completed < self.horizon
                        and external_data is None, invalid('slime_update_order'))
                refs = original(rollout_id, rollout_data_ref, external_data=external_data)
                ray.get(refs)
                self.completed = self.context.completed = rollout_id + 1
                self.context.final_validated = False
                if self.scheduled:
                    self._collect(check_finite=False)
                self.context.slime_report['completed_steps'] = self.completed
                self.context.monitor.step(self.completed)
                from ._owner_usage import drain_context
                drain_context(self.context)
                return refs
            return self._guard(body)
        return async_train

    def _statuses(self, *, check_finite):
        import ray
        replies = ray.get([h.akavion_schedule_status.remote(check_finite=check_finite)
                           for h in self.group._actor_handlers])
        require(isinstance(replies, list) and len(replies) == len(self.group._actor_handlers)
                and all(isinstance(r, tuple) and len(r) == 5 and isinstance(r[1], dict) for r in replies)
                and sorted(r[0] for r in replies) == list(range(len(replies))),
                invalid('slime_schedule_worker'))
        return replies

    def _collect(self, *, check_finite):
        replies = self._statuses(check_finite=check_finite)
        if check_finite:
            require(all(r[2] is True for r in replies), invalid('slime_nonfinite_parameters'))
        self.worker_counters = [r[1] for r in replies]
        self.context.slime_report['counters'] = self._counters()

    def _counters(self):
        return merge_worker_counters(self.worker_counters, sync_counters=self.sync)

    def _no_new_engines(self):
        import ray
        manager = getattr(self.group, '_rollout_manager', None)
        if manager is None:
            return False
        engines, _lock, new, *_ = ray.get(manager.get_updatable_engines_and_lock.remote())
        return bool(engines) and new == 0

    def _update_weights(self, original):
        fws = self.toggles[3]

        def update_weights():
            def body():
                import ray
                self._check_owner()
                if not fws:
                    return original()
                self.sync['sync_calls'] += 1
                try:
                    allowed = _sync_elision_allowed(self.args, self.model_config)
                    if self.completed == 0:
                        if allowed and _initial_elision_allowed(self.args, self.model_config, self.group):
                            self._collect(check_finite=True)
                            self.sync['initial_syncs_elided'] += 1
                            return None
                    elif allowed and self._no_new_engines():
                        replies = ray.get([h.akavion_sync_status.remote() for h in self.group._actor_handlers])
                        if all(r[1] == self.completed - 1 and r[2] is True for r in replies):
                            self._collect(check_finite=True)
                            self.sync['stationary_sync_skips'] += 1
                            return None
                    self.sync['mutated_syncs'] += 1
                    self.last_synced_digests = None
                    return original()
                finally:
                    self.context.slime_report['counters'] = self._counters()
            return self._guard(body)
        return update_weights

    def finalize(self):
        context = self.context
        require(self.group is not None and self.completed == self.horizon, invalid('slime_incomplete_training'))
        counts = self._counters()
        context.slime_report.update(completed_steps=self.completed, counters=counts)
        if self.scheduled:
            validate_schedule_completion(counts, self.completed, self.plan,
                                         unused_reason='slime_schedule_unused', probe_reason='slime_probe_failed')
        context.final_validated = context.guard_failure is None
