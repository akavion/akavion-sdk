"""Decorator routing for the pinned veRL V1 sync entrypoint.

The customer calls run_ppo normally. Native code selects Baseline or the
composed trainer; config and algorithm parameters remain customer-owned.
"""
from contextlib import contextmanager
import builtins
import json
from pathlib import Path
from types import FunctionType

from akavion_runtime import rollout as rollout_cfg
from akavion_runtime.status import invalid, require, unsupported
from ._routing import _LOCK


def _verl_model_config(config):
    try:
        model_path = config.actor_rollout_ref.model.path
        if isinstance(model_path, str) and model_path:
            cfg_path = Path(model_path) / 'config.json'
            if cfg_path.is_file():
                return json.loads(cfg_path.read_bytes().decode('utf-8'))
    except Exception:
        return None
    return None


def _verl_get(obj, key, default=None):
    if obj is None:
        return default
    if hasattr(obj, 'get'):
        try:
            return obj.get(key, default)
        except Exception:
            return default
    return getattr(obj, key, default)


def _audit_verl_rollout(config):
    _engine, ngram_spec = rollout_cfg._extract_ngram_config('verl', config)
    if ngram_spec is None:
        return rollout_cfg.audit_rollout_config(
            'verl', config, ngram_facts=None, require_hardened=False, on_ngram_violation='refuse'
        )
    arr = _verl_get(config, 'actor_rollout_ref', None)
    r = _verl_get(arr, 'rollout', None)
    require(r is not None, unsupported('ngram_regime_refused', 'verl_rollout_config_missing'))
    raw_calc_lp = _verl_get(r, 'calculate_log_probs', None)
    # Fail closed: if calculate_log_probs is unreadable/absent, assume logprobs may be requested.
    calc_lp = True if raw_calc_lp is None else bool(raw_calc_lp)
    raw_temp = _verl_get(r, 'temperature', None)
    data_cfg = _verl_get(config, 'data', None)
    regime_raw = _verl_get(data_cfg, 'workload_regime', None)
    raw_bsz = _verl_get(data_cfg, 'train_batch_size', 0)
    raw_n = _verl_get(r, 'n', 1)
    train_bsz = rollout_cfg.parse_nonneg_int(0 if raw_bsz is None else raw_bsz, field_name='train_batch_size')
    rollout_n = rollout_cfg.parse_nonneg_int(1 if raw_n is None else raw_n, field_name='n')
    return rollout_cfg.audit_adapter_ngram_if_configured(
        'verl',
        config,
        model_config=_verl_model_config(config),
        workload_regime=rollout_cfg.infer_workload_regime(regime_raw),
        temperature=raw_temp,
        logprobs_requested=calc_lp,
        logprobs_mode=None,
        batch_pool_size=train_bsz * rollout_n,
        on_ngram_violation='refuse',
    )


def configure_rollout(
    config,
    *,
    engine=None,
    model_config=None,
    workload_regime=None,
    enable_ngram=False,
    batch_pool_size=0,
    token_only_rewards=False,
    on_ngram_unavailable='baseline',
):
    """Apply hardened async rollout flags and optional opt-in ngram (k = 4) to veRL config."""
    arr = _verl_get(config, 'actor_rollout_ref', config)
    r = _verl_get(arr, 'rollout', arr)
    resolved_engine = engine or str(_verl_get(r, 'name', 'vllm') or 'vllm').lower()
    raw_calc_lp = _verl_get(r, 'calculate_log_probs', None)
    calc_lp = True if raw_calc_lp is None else bool(raw_calc_lp)
    guards = rollout_cfg._extract_decoding_guards('verl', config)
    ngram_facts = None
    if enable_ngram:
        mcfg = model_config if isinstance(model_config, dict) else _verl_model_config(config)
        require(isinstance(mcfg, dict), invalid('rollout_model_config_invalid'))
        raw_temp = _verl_get(r, 'temperature', None)
        require(raw_temp is not None, invalid('rollout_sampling_param_invalid', 'temperature'))
        temp = rollout_cfg.parse_finite_float(raw_temp, field_name='temperature')
        bsz = rollout_cfg.parse_nonneg_int(batch_pool_size or 0, field_name='batch_pool_size')
        ngram_facts = rollout_cfg.facts_from_model_config(
            mcfg,
            engine=resolved_engine,
            workload_regime=rollout_cfg.infer_workload_regime(workload_regime),
            batch_pool_size=bsz,
            temperature=temp,
            logprobs_requested=calc_lp,
            logprobs_mode=guards['logprobs_mode'],
            beam_search=guards['beam_search'],
            custom_logits_processor=guards['custom_logits_processor'],
            structured_outputs=guards['structured_outputs'],
        )
    built = rollout_cfg.build_rollout_config(
        'verl',
        resolved_engine,
        logprobs_requested=calc_lp,
        multi_turn=True,
        token_only_rewards=token_only_rewards,
        ngram_facts=ngram_facts,
        on_ngram_unavailable=on_ngram_unavailable,
    )
    final_cfg, _applied = rollout_cfg.apply_and_finalize_rollout_config(
        config, built, on_unavailable=on_ngram_unavailable
    )
    return final_cfg


class _Module:
    def __init__(self, module, original, replacement):
        self._module, self._original, self._replacement = module, original, replacement

    def __getattr__(self, name):
        if name == 'main':
            raise invalid('verl_hydra_entrypoint_unsupported_use_run_ppo')
        value = getattr(self._module, name)
        return self._replacement if value is self._original else value


class _VerlTelemetryRunner:
    def __init__(self, state):
        self.state = state

    def run(self, supplied):
        (env, telemetry_env, directory, composition, report_interval, telemetry_id,
         telemetry_persistent, telemetry_state_fallback, discovered_gpus, any_opt, rf, rp, we, fws, path, usage_descriptor) = self.state
        import os
        from akavion_runtime import native
        native.source_files()
        import _akavion_verl_cpp as cpp
        import akavion_verl_bridge as bridge
        from akavion._files import write
        from akavion._local_telemetry import LocalMonitor, observe_verl_tracking
        # An actor options(runtime_env=...) call can replace Ray's env
        # settings. Carry the selected strategy in the shipped closure
        # as well and set it before native configuration admission.
        os.environ.update(env)
        os.environ.update(telemetry_env)
        monitor = LocalMonitor(Path(directory), composition, report_interval,
                               run_id=telemetry_id, persistent=telemetry_persistent,
                               state_fallback=telemetry_state_fallback)
        try:
            with observe_verl_tracking(monitor, supplied, gpus=discovered_gpus):
                from ._verl_usage import observe
                with observe(monitor, usage_descriptor):
                    status = cpp.run_task_runner(supplied, bridge.register())
            require(status['strategy'] == composition and status['status'] == 'released'
                    and status['released'] and not status['poisoned']
                    and not status['pending_generation'], invalid('verl_execution_incomplete'))
            if any_opt:
                require(status['optimized_updates'] > 0
                        and status['optimized_updates'] == status['horizon_steps']
                        and not status['reason'], invalid('verl_execution_incomplete'))
                if rf:
                    require(status['skipped_forwards'] == status['horizon_steps']
                            and status['baseline_forwards'] == 0,
                            invalid('verl_execution_incomplete'))
                else:
                    require(status['baseline_forwards'] == status['horizon_steps']
                            and status['skipped_forwards'] == 0,
                            invalid('verl_execution_incomplete'))
                if rp or we:
                    rows = status['rows_per_update'] * status['optimized_updates']
                    counts = [item['packing_counts'] for item in status['worker_metrics']
                              if item.get('dp_rank', 0) == 0]
                    require(len(counts) >= 1 and all(
                        c['packed_windows'] + c['unpacked_windows'] == status['optimized_updates']
                        and c['gradient_rows'] + c['witness_rows'] == rows
                        for c in counts),
                        invalid('verl_packing_incomplete'))
                if fws:
                    wsc = status.get('weight_sync_counts') or {}
                    require(
                        wsc.get('stationary_sync_skips', 0) + wsc.get('executed_syncs', 0)
                        >= status['horizon_steps']
                        and wsc.get('initial_syncs_elided', 0) + wsc.get('stationary_sync_skips', 0)
                        + wsc.get('executed_syncs', 0)
                        >= status['horizon_steps'] + 1,
                        invalid('verl_execution_incomplete'),
                    )
            write(path, status, 1 << 20)
        except BaseException as error:
            monitor.finish(error)
            raise
        monitor.finish()
        return status


# Ray replaces methods with tracing wrappers. Preserve the original compiled
# callables under stable importable identities for worker deserialization.
_VerlTelemetryRunner_init = _VerlTelemetryRunner.__init__
_VerlTelemetryRunner_init.__qualname__ = '_VerlTelemetryRunner_init'
_VerlTelemetryRunner_run = _VerlTelemetryRunner.run
_VerlTelemetryRunner_run.__qualname__ = '_VerlTelemetryRunner_run'

class _RunnerFactory:
    def __init__(self, actor, state):
        self.actor, self.state = actor, state

    def options(self, **kwargs):
        return _RunnerFactory(self.actor.options(**kwargs), self.state)

    def remote(self):
        return self.actor.remote(self.state)



@contextmanager
def entrypoint(function, composition, directory):
    from . import _context
    from ._files import read
    from verl.trainer import main_ppo
    import ray
    original = main_ppo.run_ppo
    context = _context()
    plan = context.plan
    rf = bool(plan['rescore_fusion'])
    rp = bool(plan['zero_advantage_row_packing'])
    we = bool(plan['witness_elision'])
    fws = bool(plan['fast_weight_sync'])
    any_opt = rf or rp or we or fws
    report_interval = context.report_interval
    telemetry_id, telemetry_persistent = context.telemetry_id, context.telemetry_persistent
    telemetry_state_fallback = context.telemetry_state_fallback
    import os
    from ._credentials import coordinator_environment
    telemetry_env = coordinator_environment()
    consumed = False
    path = Path(directory)/'verl-native-status.json'

    def routed_run(config, task_runner_class):
        nonlocal consumed
        require(not consumed, invalid('akavion_multiple_trainers'))
        require(task_runner_class is main_ppo.TaskRunnerV1, invalid('verl_task_runner_unsupported'))
        require(not ray.is_initialized(), invalid('verl_existing_cluster_unsupported'))
        _audit_verl_rollout(config)
        consumed = True
        try:
            nnodes = int(config.trainer.nnodes)
            n_gpus = int(config.trainer.n_gpus_per_node)
        except Exception:
            nnodes, n_gpus = 1, 1
        from ._usage import descriptors_from_nvidia_smi
        discovered_gpus = (
            descriptors_from_nvidia_smi(max_gpus=max(1, n_gpus))
            if nnodes == 1 else []
        )
        # These are launcher/custody settings, never Algorithm IR parameters.
        env = dict(
            AKAVION_MODE='optimize' if any_opt else 'baseline',
            AKAVION_STRATEGY=composition,
            AKAVION_ON_UNAVAILABLE='refuse',
            AKAVION_RESCORE_FUSION='1' if rf else '0',
            AKAVION_ROW_PACKING='1' if rp else '0',
            AKAVION_WITNESS_ELISION='1' if we else '0',
            AKAVION_FAST_WEIGHT_SYNC='1' if fws else '0',
        )

        from ._verl_usage import prepare
        with prepare(ray, context, config) as usage_descriptor:
            state = (env, telemetry_env, directory, composition, report_interval, telemetry_id,
                     telemetry_persistent, telemetry_state_fallback, discovered_gpus, any_opt, rf, rp, we, fws, path,
                     usage_descriptor)
            runtime = {'env_vars': {**telemetry_env, **env}}
            # Ray inherits the job's composed worker setup hook. Supplying only
            # env_vars here preserves that hook, including the caller's setup.
            Runner = _RunnerFactory(ray.remote(runtime_env=runtime)(_VerlTelemetryRunner), state)
            result = original(config, task_runner_class=Runner)
        context.verl_report = json.loads(read(path, 1 << 20))
        return result

    namespace = function.__globals__
    original_import = function.__builtins__['__import__']

    class Package:
        def __init__(self,module):self.module=module
        def __getattr__(self,key):
            value=getattr(self.module,key)
            if value is main_ppo:return _Module(value,original,routed_run)
            if getattr(value,'__name__',None)=='verl.trainer':return Package(value)
            return value

    def routed_import(name, globals=None, locals=None, fromlist=(), level=0):
        module = original_import(name, globals, locals, fromlist, level)
        if level == 0 and name == 'verl.trainer.main_ppo' and fromlist:
            return _Module(module, original, routed_run)
        if level == 0 and name == 'verl.trainer' and 'main_ppo' in fromlist:
            return Package(module)
        if level == 0 and name == 'verl.trainer.main_ppo' and not fromlist:
            return Package(module)
        return module

    with _LOCK:
        replaced = {key:value for key,value in namespace.items() if value is original or value is main_ppo}
        original_builtins = namespace.get('__builtins__', builtins)
        try:
            namespace.update({key:routed_run if value is original else _Module(value, original, routed_run)
                              for key,value in replaced.items()})
            namespace['__builtins__'] = dict(function.__builtins__, __import__=routed_import)
            routed = FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)
            routed.__kwdefaults__ = function.__kwdefaults__
            namespace['__builtins__'] = original_builtins
            yield routed
            require(consumed, invalid('akavion_trainer_missing'))
        finally:
            namespace['__builtins__'] = original_builtins
            namespace.update(replaced)
