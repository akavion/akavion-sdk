"""SDK hooks for the synchronous Miles Ray orchestration script (``train.py``).

The decorated entrypoint receives Miles' ``ArgvOrchestratorStartupInfo`` and runs
Miles' own ``train(startup_info, disposer=...)`` coroutine on the calling thread.
Static source/recipe/model/topology compatibility is admitted once before any
Miles component starts; afterwards only cheap execution checks run (step order,
worker counters, finiteness guards). Configured schedules route the actor
``TrainerSpec`` to ``akavion._miles_schedule`` worker subclasses.
"""
import asyncio
from contextlib import ExitStack, contextmanager
import inspect
import json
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
    encode_worker_env,
    install_attr,
    load_model_config_bytes,
    merge_worker_counters,
    validate_schedule_completion,
    worker_gpu_descriptor,
)
from ._miles_schedule import (
    ENV_PREFIX,
    SOURCE_COMMIT,
    UPSTREAM_ACTOR_PATHS,
    WORKER_CLASS_PATHS,
    verify_miles_module,
)

FRAMEWORK = 'miles_grpo'
_COORDINATOR_LOCK = threading.Lock()
_WORKER_TIMEOUT_S = 600.0

# Miles eeff042b41e91243a815320e44dc720f1c844587.
COORDINATOR_DIGESTS = {
    'miles.ray.placement_group': '59b4a0458fa5dac6043b3f079269daffcacfd98fadfb778416c6a3fe8d4ad6c7',
    'miles.ray.specs.train': '592581691ca77792082711439189b019d70f03a6e7e9eb3a0fab02234dd495e2',
    'miles.ray.train.group': '95d1514659076e725ce1319d09ce75b5b3329e961f834979b294fa6bbd476b79',
    'miles.ray.train.cell': 'b3136dff64e225bb662dae432fc934e4da470c0f46a2c2f6e416a3c3627d6ffd',
    'miles.ray.train_actor': 'd114540d8bbeb630d8654ce8c1a5f3ced196d1cb66073b4d4e908e27126bf809',
    'miles.utils.orchestration_utils': '4dc8de25e149aedfff16a759ae5b7b37c6292a08b95b927bee0446a97c655189',
}
COORDINATOR_METHODS = {
    'miles.ray.placement_group': ('create_components', 'update_weights', 'attach_trainers_to_rollout',
                                  'create_training_model'),
    'miles.ray.specs.train': ('TrainerSpec.create', 'compute_trainer_env_vars', 'compute_trainer_configs',
                              'compute_trainer_pool_id'),
    'miles.ray.train.group': ('TrainerController.train', 'TrainerController.update_weights',
                              'TrainerController._update_weights_on_first_alive_cell'),
    'miles.ray.train.cell': ('TrainerCell.execute', 'TrainerCell._execute_raw'),
    'miles.ray.train_actor': (),
    'miles.utils.orchestration_utils': ('init_orchestration_script',),
}


class _Modules:
    """Verified Miles coordinator modules."""

    def __init__(self, modules):
        self.modules = modules
        self.placement_group = modules['miles.ray.placement_group']
        self.specs_train = modules['miles.ray.specs.train']
        self.orchestration_utils = modules['miles.utils.orchestration_utils']
        self.TrainStepOutcome = modules['miles.backends.training_utils.types'].TrainStepOutcome


def _coordinator_modules():
    """Import the pinned Miles coordinator modules and verify bytes/live bodies once."""
    import importlib

    try:
        import ray  # noqa: F401  (Miles' coordinator requires a Ray driver)
        modules = {name: importlib.import_module(name) for name in COORDINATOR_DIGESTS}
        modules['miles.backends.training_utils.types'] = importlib.import_module(
            'miles.backends.training_utils.types')
    except ImportError:
        raise unsupported('miles_framework_unavailable') from None
    for name, expected in COORDINATOR_DIGESTS.items():
        verify_miles_module(modules[name], expected, COORDINATOR_METHODS[name])
    specs_train = modules['miles.ray.specs.train']
    require(dict(specs_train._TRAINER_ACTOR_CLASSES).get('megatron') == UPSTREAM_ACTOR_PATHS['megatron']
            and dict(specs_train._TRAINER_ACTOR_CLASSES).get('fsdp') == UPSTREAM_ACTOR_PATHS['fsdp'],
            unsupported('miles_loaded_method_mismatch'))
    return _Modules(modules)


def _toggles(plan):
    return {key: bool(plan.get(key)) for key in SCHEDULE_TOGGLES} if isinstance(plan, dict) else {
        key: False for key in SCHEDULE_TOGGLES}


def _admit_recipe(cfg, scaling, plan, trainer_configs):
    """Admit the Miles recipe, topology and toggles once before any component starts."""
    toggles = _toggles(plan)
    rf, rp, we, fws = (toggles[k] for k in SCHEDULE_TOGGLES)
    try:
        backend = cfg.train_backend
        require(backend in ('megatron', 'fsdp')
                and cfg.advantage_estimator == 'grpo' and cfg.loss_type == 'policy_loss'
                and cfg.compute_advantages_and_returns
                and not cfg.use_critic and not cfg.fully_async and not cfg.use_opd
                and not cfg.debug_rollout_only and not cfg.debug_train_only
                and cfg.debug_exit_after_rollout is None
                and not (cfg.lora_rank or 0) and not cfg.multi_lora
                and len(trainer_configs) == 1 and trainer_configs[0].role == 'actor',
                unsupported('miles_recipe_unsupported'))
        require(cfg.start_rollout_id in (None, 0)
                and type(cfg.num_rollout) is int and 0 < cfg.num_rollout <= (1 << 31),
                unsupported('fresh_horizon_required'))
        require(cfg.cluster_backend == 'ray' and cfg.worker_comm_backend in (None, 'ray')
                and cfg.deploy_component == 'all' and cfg.trainer_controller_addrs is None
                and not cfg.rollout_external and cfg.colocate is True and not cfg.indep_dp
                and not cfg.use_fault_tolerance,
                unsupported('miles_placement_unsupported'))
        require(scaling.actor_num_nodes == 1 and scaling.actor_num_gpus_per_node in ALLOWED_GPU_COUNTS,
                unsupported('miles_actor_topology'))
        if rf or rp or we:
            require(cfg.rollout_batch_size * cfg.n_samples_per_prompt == cfg.global_batch_size
                    and cfg.num_steps_per_rollout in (None, 1)
                    and not cfg.use_dynamic_global_batch_size
                    and cfg.rollout_data_postprocess_path is None
                    and cfg.custom_model_provider_path is None
                    and cfg.custom_megatron_before_train_step_hook_path is None,
                    unsupported('miles_recipe_unsupported'))
            if backend == 'megatron':
                raw_megatron = getattr(scaling, 'raw_megatron', None)
                base_args = getattr(raw_megatron, 'base_args', None) if raw_megatron is not None else None
                require(isinstance(base_args, dict), unsupported('miles_recipe_unsupported'))
                effective = dict(base_args)
                raw_trainers = getattr(raw_megatron, 'trainers', ())
                for trainer in raw_trainers:
                    overrides = getattr(trainer, 'overrides', None)
                    if isinstance(overrides, dict):
                        effective.update(overrides)
                missing = object()
                for name in ('hidden_dropout', 'attention_dropout'):
                    eff = effective.get(name, missing)
                    require(eff is not missing and type(eff) is not bool and eff in (None, 0, 0.0),
                            unsupported('miles_recipe_unsupported'))
                    for value in (getattr(scaling, name, 0), getattr(cfg, name, 0)):
                        require(type(value) is not bool and value in (None, 0, 0.0),
                                unsupported('miles_recipe_unsupported'))
        if rf:
            require(cfg.kl_coef == 0 and not cfg.use_rollout_logprobs and not cfg.get_mismatch_metrics
                    and not cfg.keep_old_actor and not cfg.use_tis
                    and not (cfg.use_routing_replay and not cfg.use_rollout_routing_replay)
                    and not cfg.use_rollout_entropy and not cfg.true_on_policy_mode
                    and not cfg.log_correct_samples
                    and cfg.custom_megatron_before_log_prob_hook_path is None
                    and cfg.dumper_source_patcher_config_train is None,
                    unsupported('miles_recipe_unsupported'))
        if rp or we:
            require(not cfg.use_kl_loss and cfg.kl_coef == 0 and cfg.entropy_coef == 0,
                    unsupported('miles_kl_or_entropy_blocks_elision'))
            require(not cfg.use_tis and not cfg.use_opsm and not cfg.enable_mtp_training
                    and getattr(cfg, 'custom_tis_function_path', None) is None
                    and cfg.custom_pg_loss_reducer_function_path is None
                    and not cfg.use_sampling_support_replay,
                    unsupported('miles_recipe_unsupported'))
        if fws:
            require(not cfg.check_weight_update_equal and not cfg.ci_test
                    and not getattr(cfg, 'keep_old_actor', False),
                    unsupported('miles_recipe_unsupported'))
        model = cfg.hf_checkpoint
        # Weights stay resident on both SGLang engines and actor workers only
        # when both rollout offload and train offload are disabled. With
        # offload_train=True, Megatron sleep() pauses GPU allocations under
        # torch_memory_saver, so workers cannot safely read device parameters.
        resident = cfg.offload_rollout is False and cfg.offload_train is False
    except AttributeError:
        raise unsupported('miles_recipe_unsupported') from None
    data = load_model_config_bytes(model, unavailable_reason='miles_framework_unavailable',
                                   unsupported_reason='miles_model_config_unsupported')
    admit_dense_model_config(data, reason='miles_model_config_unsupported')
    try:
        model_cfg = json.loads(data.decode('utf-8'))
    except (UnicodeDecodeError, ValueError):
        model_cfg = None
    if rollout_cfg._extract_ngram_config('miles', cfg)[1] is not None:
        regime_raw = getattr(cfg, 'workload_regime', None) or getattr(cfg, 'rm_type', None)
        raw_rbs = getattr(cfg, 'rollout_batch_size', 0)
        raw_n = getattr(cfg, 'n_samples_per_prompt', 1)
        rbs = rollout_cfg.parse_nonneg_int(0 if raw_rbs is None else raw_rbs, field_name='rollout_batch_size')
        n_samples = rollout_cfg.parse_nonneg_int(1 if raw_n is None else raw_n, field_name='n_samples_per_prompt')
        rollout_cfg.audit_adapter_ngram_if_configured(
            'miles',
            cfg,
            model_config=model_cfg,
            workload_regime=rollout_cfg.infer_workload_regime(regime_raw),
            temperature=getattr(cfg, 'rollout_temperature', None),
            logprobs_requested=bool(getattr(cfg, 'use_rollout_logprobs', False)),
            logprobs_mode='',
            batch_pool_size=rbs * n_samples,
            on_ngram_violation='refuse',
        )
    return dict(backend=backend, world=scaling.actor_num_nodes * scaling.actor_num_gpus_per_node,
                horizon=cfg.num_rollout, resident=resident)


def configure_rollout(
    cfg,
    *,
    model_config=None,
    workload_regime=None,
    enable_ngram=False,
    batch_pool_size=0,
    token_only_rewards=False,
    on_ngram_unavailable='baseline',
):
    """Apply hardened SGLang rollout flags and optional opt-in ngram (k = 4) to Miles args."""
    regime = rollout_cfg.infer_workload_regime(
        workload_regime if workload_regime is not None else (getattr(cfg, 'workload_regime', None) or getattr(cfg, 'rm_type', None))
    )
    guards = rollout_cfg._extract_decoding_guards('miles', cfg)
    ngram_facts = None
    if enable_ngram:
        require(isinstance(model_config, dict), invalid('rollout_model_config_invalid'))
        raw_temp = getattr(cfg, 'rollout_temperature', None)
        require(raw_temp is not None, invalid('rollout_sampling_param_invalid', 'rollout_temperature'))
        temp = rollout_cfg.parse_finite_float(raw_temp, field_name='rollout_temperature')
        raw_rbs = getattr(cfg, 'rollout_batch_size', 0)
        raw_n = getattr(cfg, 'n_samples_per_prompt', 1)
        rbs = rollout_cfg.parse_nonneg_int(0 if raw_rbs is None else raw_rbs, field_name='rollout_batch_size')
        n_samples = rollout_cfg.parse_nonneg_int(1 if raw_n is None else raw_n, field_name='n_samples_per_prompt')
        bsz = rollout_cfg.parse_nonneg_int(batch_pool_size if batch_pool_size else (rbs * n_samples), field_name='batch_pool_size')
        ngram_facts = rollout_cfg.facts_from_model_config(
            model_config,
            engine='sglang',
            workload_regime=regime,
            batch_pool_size=bsz,
            temperature=temp,
            logprobs_requested=bool(getattr(cfg, 'use_rollout_logprobs', False)),
            logprobs_mode='',
            beam_search=guards['beam_search'],
            custom_logits_processor=guards['custom_logits_processor'],
            structured_outputs=guards['structured_outputs'],
        )
    built = rollout_cfg.build_rollout_config(
        'miles',
        'sglang',
        logprobs_requested=bool(getattr(cfg, 'use_rollout_logprobs', False)),
        multi_turn=True,
        token_only_rewards=token_only_rewards,
        ngram_facts=ngram_facts,
        on_ngram_unavailable=on_ngram_unavailable,
    )
    final_cfg, _applied = rollout_cfg.apply_and_finalize_rollout_config(
        cfg, built, on_unavailable=on_ngram_unavailable
    )
    return final_cfg


def _startup_info(function, args, kwargs, mods):
    binding = inspect.signature(function).bind(*args, **kwargs)
    orchestration = mods.orchestration_utils
    values = list(binding.arguments.values())
    require(not any(type(v) is orchestration.PayloadOrchestratorStartupInfo for v in values),
            unsupported('miles_placement_unsupported'))
    infos = [v for v in values if type(v) is orchestration.ArgvOrchestratorStartupInfo]
    require(len(infos) == 1, unsupported('miles_startup_info_required'))
    return infos[0]


@contextmanager
def _coordinator_lease():
    require(_COORDINATOR_LOCK.acquire(blocking=False), invalid('miles_coordinator_busy'))
    try:
        yield
    finally:
        _COORDINATOR_LOCK.release()


def _rebind(stack, name, original, replacement, function_globals):
    """Replace every module-level binding of ``original`` (e.g. ``from ... import``) for the call."""
    seen = set()
    for module in list(sys.modules.values()):
        if not isinstance(module, ModuleType) or id(module) in seen:
            continue
        namespace = getattr(module, '__dict__', None)
        if isinstance(namespace, dict) and namespace.get(name) is original:
            seen.add(id(module))
            install_attr(stack, module, name, replacement)
    if isinstance(function_globals, dict) and function_globals.get(name) is original:
        function_globals[name] = replacement

        def restore():
            if function_globals.get(name) is replacement:
                function_globals[name] = original

        stack.callback(restore)


async def _gather_workers(handles, method, **kwargs):
    calls = [getattr(handle, method)(**kwargs) for handle in handles]
    return await asyncio.wait_for(asyncio.gather(*calls), timeout=_WORKER_TIMEOUT_S)


async def _trainer_workers(mods, capability, trainer_id, world):
    """Resolve the single alive actor cell's worker handles through Miles' own provider."""
    pool_id = mods.specs_train.compute_trainer_pool_id(trainer_id)
    infos = await capability.cell_operations().cell_infos(pool_ids=[pool_id], category=None)
    alive = sorted((info for info in infos.values() if info.alive), key=lambda info: info.cell_id)
    require(len(alive) == 1, unsupported('miles_actor_topology'))
    provider = capability.dynamic_worker_provider(pool_ids=[pool_id])
    (worker_infos,) = provider.get_worker_infos(cell_ids=[alive[0].cell_id])
    handles = provider.get_handles_of_worker_infos(worker_infos)
    require(len(worker_infos) == world and len(handles) == world, unsupported('miles_actor_topology'))
    return [handles[info.name] for info in worker_infos]


def _gpu_descriptor(_actor):
    return worker_gpu_descriptor()


async def _discover_gpus(handles, world, statuses):
    from ._usage import deduplicate_gpu_descriptors, descriptors_from_nvidia_smi

    raw = [status[4] for status in statuses or () if isinstance(status, tuple) and len(status) == 5]
    if not raw:
        try:
            refs = [handle._actor_handle.__ray_call__.remote(_gpu_descriptor)
                    for handle in handles]
            raw = await asyncio.wait_for(asyncio.gather(*refs), timeout=60.0)
        except Exception:
            raw = []
    found = deduplicate_gpu_descriptors([item for item in raw if item is not None], max_gpus=world)
    return found or descriptors_from_nvidia_smi(max_gpus=world)


class _Session:
    """Per-run coordinator state for one decorated Miles orchestration call."""

    def __init__(self, context, mods, cfg, facts, plan, artifact):
        self.context, self.mods, self.cfg = context, mods, cfg
        self.backend, self.world = facts['backend'], facts['world']
        self.horizon, self.resident = facts['horizon'], facts['resident']
        self.plan = plan
        toggles = _toggles(plan)
        self.fws = toggles['fast_weight_sync']
        self.schedule_active = any(toggles.values())
        self.artifact = artifact
        self.constructed = self.started = False
        self.completed = 0
        self.actor = self.rollout_executor = None
        self.handles = []
        self.worker_counters = []
        self.routed_specs = 0
        self.initial_seen = False
        self.sync_counts = dict(sync_calls=0, initial_syncs_elided=0, stationary_sync_skips=0, mutated_syncs=0)

    def report(self):
        counters = merge_worker_counters(
            self.worker_counters, sync_counters=self.sync_counts if self.fws else None,
        ) if self.schedule_active else {}
        return dict(source_commit=SOURCE_COMMIT, backend=self.backend, world_size=self.world,
                    completed_steps=self.completed, counters=counters,
                    weights_resident=self.resident)

    async def admit_workers(self):
        try:
            facts = await _gather_workers(self.handles, 'akavion_worker_facts')
        except Refusal:
            raise
        except Exception:
            raise unsupported('miles_schedule_worker_admission') from None
        require(isinstance(facts, list) and len(facts) == self.world, unsupported('miles_schedule_worker_admission'))
        for item in facts:
            require(isinstance(item, dict), unsupported('miles_schedule_worker_admission'))
            if item.get('refusal') is not None:
                reason = item['refusal']
                raise unsupported(reason if isinstance(reason, str) and reason.startswith(('miles_', 'runtime_'))
                                  else 'miles_schedule_worker_admission')
            require(item.get('artifact_sha256') == self.artifact, unsupported('miles_schedule_worker_artifact'))
            require(item.get('backend') == self.backend and item.get('world') == self.world
                    and item.get('steps') == 0 and item.get('poisoned') is False,
                    unsupported('miles_schedule_worker_admission'))
        require(sorted(item.get('rank') for item in facts) == list(range(self.world)),
                unsupported('miles_schedule_worker_ranks'))

    async def read_status(self, **kwargs):
        try:
            replies = await _gather_workers(self.handles, 'akavion_schedule_status', **kwargs)
        except Exception:
            raise invalid('miles_schedule_worker_status') from None
        require(isinstance(replies, list) and len(replies) == self.world
                and all(isinstance(r, tuple) and len(r) == 5 and isinstance(r[1], dict) for r in replies)
                and sorted(r[0] for r in replies) == list(range(self.world)),
                invalid('miles_schedule_worker_status'))
        return sorted(replies, key=lambda r: r[0])

    def check_step(self, replies, completed):
        rf = bool(self.plan.get('rescore_fusion'))
        packing = bool(self.plan.get('zero_advantage_row_packing') or self.plan.get('witness_elision'))
        for _rank, counters, _finite, _digest, _gpu in replies:
            if rf:
                require(counters.get('rescore_forwards_elided', 0)
                        + counters.get('rescore_forwards_already_absent', 0) == completed,
                        invalid('miles_schedule_unused'))
            if packing:
                require(counters.get('policy_steps', 0) == completed, invalid('miles_schedule_unused'))
                require(counters.get('probe_failures', 0) == 0, invalid('miles_probe_failed'))
        self.worker_counters = [dict(r[1]) for r in replies]


def run(function, args, kwargs, context):
    """Route one Miles orchestration call on the decorated coordinator's own thread."""
    from . import ACTIVE
    from ._profile import check_sources
    from akavion_runtime import native

    check_sources()
    with _coordinator_lease():
        mods = _coordinator_modules()
        info = _startup_info(function, args, kwargs, mods)
        cfg = info.args
        trainer_configs = list(mods.specs_train.compute_trainer_configs(cfg))
        facts = _admit_recipe(cfg, info.all_args, context.plan, trainer_configs)
        session = _Session(context, mods, cfg, facts, context.plan, native.binding()['artifact_sha256'])
        context.miles_report = session.report()
        thread = threading.get_ident()

        def owner():
            return ACTIVE.get() is context and threading.get_ident() == thread

        with ExitStack() as stack:
            from ._owner_usage import prepare_context
            prepare_context(stack, context, FRAMEWORK, single_node=True)
            _install_hooks(stack, function, mods, session, trainer_configs[0], owner)
            try:
                result = function(*args, **kwargs)
            finally:
                context.miles_report = session.report()
            if context.guard_failure is not None:
                raise context.guard_failure
            require(session.constructed, unsupported('miles_entrypoint_requires_create_components'))
            require(session.started and session.completed == session.horizon, invalid('miles_incomplete_training'))
            if session.schedule_active:
                validate_schedule_completion(
                    context.miles_report['counters'], session.completed, context.plan,
                    unused_reason='miles_schedule_unused', probe_reason='miles_probe_failed')
            context.final_validated = True
            return result


def _install_hooks(stack, function, mods, session, trainer_config, owner):
    context = session.context
    placement_group = mods.placement_group
    specs_train = mods.specs_train
    original_create_components = placement_group.create_components
    original_update_weights = placement_group.update_weights

    def guarded(error):
        context.guard_failure = error

    # --- worker routing (configured schedules only) ---------------------------
    if session.schedule_active:
        trainer_spec = specs_train.TrainerSpec
        raw_create = vars(trainer_spec)['create']
        require(isinstance(raw_create, classmethod), unsupported('miles_loaded_method_mismatch'))
        create = raw_create.__func__
        worker_env = encode_worker_env(session.plan, session.artifact, env_prefix=ENV_PREFIX)

        def routed_create(cls, config):
            spec = create(cls, config)
            if not owner():
                return spec
            try:
                require(cls is trainer_spec and config.trainer_role == specs_train.ACTOR_ROLE
                        and config.train_backend == session.backend
                        and spec.worker_class == specs_train._TRAINER_ACTOR_CLASSES[session.backend],
                        unsupported('miles_schedule_worker'))
                existing = dict(config.train_env_vars or {})
                require(not any(key.startswith(ENV_PREFIX) for key in existing), invalid('miles_schedule_env'))
                routed_args = spec.args.model_copy(update={'train_env_vars': {**existing, **worker_env}})
                session.routed_specs += 1
                return spec.model_copy(update={'args': routed_args,
                                               'worker_class': WORKER_CLASS_PATHS[session.backend]})
            except BaseException as error:
                guarded(error)
                raise

        install_attr(stack, trainer_spec, 'create', classmethod(routed_create))

    # --- component construction and step observation -------------------------
    async def routed_create_components(args, *, capability, trainer_handles, disposer):
        if not owner():
            return await original_create_components(
                args, capability=capability, trainer_handles=trainer_handles, disposer=disposer)
        try:
            require(not session.constructed, invalid('akavion_multiple_trainers'))
            require(args is session.cfg, invalid('miles_experiment_owner'))
            session.constructed = True
            require(not session.schedule_active or session.routed_specs > 0, unsupported('miles_schedule_worker'))
            components, actor_model, critic_model = await original_create_components(
                args, capability=capability, trainer_handles=trainer_handles, disposer=disposer)
            require(critic_model is None, unsupported('miles_recipe_unsupported'))
            require(args.start_rollout_id == 0 and args.num_rollout == session.horizon,
                    unsupported('fresh_horizon_required'))
            session.actor = actor_model
            session.rollout_executor = components.rollout_executor
            session.handles = await _trainer_workers(mods, capability, trainer_config.trainer_id, session.world)
            statuses = None
            if session.schedule_active:
                await session.admit_workers()
                statuses = await session.read_status()
                session.check_step(statuses, 0)
            gpus = await _discover_gpus(session.handles, session.world, statuses)
            context.monitor = LocalMonitor(
                context.directory, context.plan['composition'], context.report_interval,
                run_id=context.telemetry_id, persistent=context.telemetry_persistent,
                state_fallback=context.telemetry_state_fallback, client=context.verified_client,
            )
            session.gpus = gpus
            from ._owner_usage import bind_router
            bind_router(context, args)
            _observe_actor(stack, session, actor_model, owner)
            return components, actor_model, critic_model
        except BaseException as error:
            guarded(error)
            raise

    _rebind(stack, 'create_components', original_create_components, routed_create_components,
            function.__globals__)

    if session.fws:
        async def routed_update_weights(args, actor_model, rollout_executor, inference_controller, *,
                                        rollout_id=None, trainer_model_id=None):
            if not owner():
                return await original_update_weights(args, actor_model, rollout_executor, inference_controller,
                                                     rollout_id=rollout_id, trainer_model_id=trainer_model_id)
            try:
                require(actor_model is session.actor and rollout_executor is session.rollout_executor
                        and trainer_model_id is None, invalid('miles_sync_owner'))
                if rollout_id is None:
                    require(not session.initial_seen and session.completed == 0, invalid('miles_sync_order'))
                    session.initial_seen = True
                else:
                    require(session.initial_seen and type(rollout_id) is int
                            and rollout_id == session.completed - 1, invalid('miles_sync_order'))
                session.sync_counts['sync_calls'] += 1
                if await _elide_sync(session, rollout_executor, initial=rollout_id is None):
                    return None
                session.sync_counts['mutated_syncs'] += 1
                return await original_update_weights(args, actor_model, rollout_executor, inference_controller,
                                                     rollout_id=rollout_id, trainer_model_id=trainer_model_id)
            except BaseException as error:
                guarded(error)
                raise

        _rebind(stack, 'update_weights', original_update_weights, routed_update_weights, function.__globals__)


async def _elide_sync(session, rollout_executor, *, initial):
    """Elide a broadcast only when every worker's weights provably equal the engines' weights."""
    # Never elide the initial step-0 sync on Miles: SGLang starts at version
    # "default" and Miles' assert_samples_weight_version_sane rejects non-numeric
    # versions unconditionally.
    if initial or not session.resident:
        return False
    try:
        facts = await _gather_workers(session.handles, 'akavion_worker_facts')
    except Exception:
        raise invalid('miles_schedule_worker_status') from None
    require(isinstance(facts, list) and len(facts) == session.world
            and all(isinstance(item, dict) and item.get('poisoned') is False for item in facts),
            invalid('miles_schedule_worker_status'))
    if initial and not all(item.get('initial_matches') is True for item in facts):
        return False
    if any(item.get('dirty') is not False for item in facts):
        return False
    statuses = await session.read_status(finite=True)
    require(all(status[2] is True for status in statuses), invalid('miles_nonfinite_parameters'))
    facts = await _gather_workers(session.handles, 'akavion_worker_facts', version=True)
    versions = {item.get('weight_version') for item in facts}
    require(len(versions) == 1, invalid('miles_schedule_worker_status'))
    version = versions.pop()
    # Preserve the rollout side's version bookkeeping; the engines keep serving
    # their resident weights (and KV/CUDA-graph state), which are bitwise equal.
    if version is not None:
        await rollout_executor.set_weight_version(version, trainer_model_id=None)
    key = 'initial_syncs_elided' if initial else 'stationary_sync_skips'
    session.sync_counts[key] += 1
    return True


def _observe_actor(stack, session, actor_model, owner):
    """Observe ``actor_model.train`` step order and collect verified worker counters."""
    context = session.context
    original_train = actor_model.train
    normal = session.mods.TrainStepOutcome.NORMAL

    async def observed_train(rollout_id, rollout_data_pack, external_data=None):
        try:
            require(owner(), invalid('miles_train_owner'))
            require(type(rollout_id) is int and rollout_id == session.completed < session.horizon
                    and external_data is None, invalid('miles_update_order'))
            if not session.started:
                require(rollout_id == 0, invalid('miles_update_order'))
                session.started = True
                context.monitor.start(FRAMEWORK, session.horizon, world_size=session.world, gpus=session.gpus)
            results = await original_train(rollout_id, rollout_data_pack)
            require(isinstance(results, list) and len(results) == session.world
                    and all(getattr(r, 'outcome', None) == normal for r in results),
                    invalid('miles_train_step_outcome'))
            completed = rollout_id + 1
            if session.schedule_active:
                session.check_step(await session.read_status(), completed)
            session.completed = context.completed = completed
            context.monitor.step(completed)
            from ._owner_usage import drain_context
            drain_context(context)
            return results
        except BaseException as error:
            context.guard_failure = error
            raise

    install_attr(stack, actor_model, 'train', observed_train)
