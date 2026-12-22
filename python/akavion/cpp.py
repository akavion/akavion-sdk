"""Local public strategy selection using the C++ runtime, without a planner service.

The two fixed selectors carry no hosted authorization or benefit prediction.
Python executes framework tensor operations; C++ owns predicates and step state.
"""
from contextlib import contextmanager
from functools import wraps
import inspect
import json
import os
from pathlib import Path
import tempfile
import time
from uuid import uuid4

from akavion_runtime import native
from akavion_runtime.status import Refusal, invalid, require, unsupported


def _read_strategy_file(path):
    from ._files import read
    try:
        raw = read(Path(path), 4096, private=False)
        text = raw.decode('utf-8', errors='strict')
    except (OSError, UnicodeDecodeError, Refusal, TypeError, ValueError):
        raise invalid('invalid_local_strategy') from None
    require(text.lstrip(' \t\r\n').startswith('{'), invalid('invalid_local_strategy'))
    return text


def _normalize_selector(strategy):
    if type(strategy) is str:
        if strategy.startswith('local/') or strategy.lstrip().startswith('{'):
            return strategy
        if strategy.endswith('.json'):
            return _read_strategy_file(strategy)
        raise invalid('invalid_local_strategy')
    if isinstance(strategy, os.PathLike):
        return _read_strategy_file(strategy)
    if type(strategy) is dict:
        try:
            encoded = json.dumps(strategy, allow_nan=False, separators=(',', ':'))
            size = len(encoded.encode('utf-8'))
        except (TypeError, ValueError):
            raise invalid('invalid_local_strategy') from None
        require(size <= 4096, invalid('invalid_local_strategy'))
        return encoded
    raise invalid('invalid_local_strategy')


def local_optimize(selector, *, adapter, on_unavailable, run_dir, weight_sync, report_interval=60):
    require(adapter in ('auto', 'trl', 'verl', 'skyrl', 'miles', 'slime'), invalid('akavion_options_invalid'))
    require(on_unavailable == 'refuse', invalid('local_strategy_requires_refusal'))
    require(weight_sync == 'upstream_peft_merge_unmerge', unsupported('local_weight_sync_unsupported'))
    require(type(report_interval) is int and 15 <= report_interval <= 600,
            invalid('akavion_report_interval_invalid'))
    module = native.module()
    require(module.implementation() == 'cpp23', invalid('cpp_native_required'))
    normalized = _normalize_selector(selector)
    try:
        plan = json.loads(module.local_strategy(normalized))
    except (ValueError, TypeError):
        raise invalid('invalid_local_strategy') from None
    if adapter == 'skyrl':
        supported = ('baseline', 'policy_input_projection', 'composed_exact', 'configured_schedule')
    else:
        supported = ('baseline', 'composed_exact', 'configured_schedule')
    require(plan['composition'] in supported, unsupported('local_strategy_adapter_unsupported'))

    def decorate(function):
        require(inspect.isfunction(function) and not any(test(function) for test in (
            inspect.iscoroutinefunction, inspect.isgeneratorfunction, inspect.isasyncgenfunction)),
            invalid('akavion_entrypoint_must_be_sync_function'))

        @wraps(function)
        def invoke(*args, **kwargs):
            from . import ACTIVE
            from ._files import new_dir
            from ._usage import gpu_usage_consent
            require(ACTIVE.get() is None, invalid('akavion_nested_entrypoint'))
            selected_dir = run_dir if run_dir is not None else os.environ.get('AKAVION_RUN_DIR')
            persistent = state_fallback = False
            telemetry_id = str(uuid4())
            if selected_dir:
                directory = new_dir(selected_dir)
            else:
                directory = None
                try:
                    from . import _spool
                    if gpu_usage_consent():
                        directory = _spool.persistent_directory(telemetry_id)
                        persistent = True
                except Exception:
                    state_fallback = True
                if directory is None:
                    directory = Path(tempfile.mkdtemp(prefix='akavion-cpp-'))
            context = _Local(normalized, plan, function, directory, report_interval,
                             telemetry_id=telemetry_id, persistent=persistent, state_fallback=state_fallback)
            token = ACTIVE.set(context)
            try:
                if adapter == 'skyrl':
                    from .skyrl import run
                    result = run(function, args, kwargs, context)
                elif adapter == 'miles':
                    from .miles import run
                    result = run(function, args, kwargs, context)
                elif adapter == 'slime':
                    from .slime import run
                    result = run(function, args, kwargs, context)
                elif adapter == 'verl':
                    from .verl import entrypoint
                    with entrypoint(function, plan['composition'], directory) as routed:
                        result = routed(*args, **kwargs)
                else:
                    from ._routing import entrypoint
                    with entrypoint(function, adapter, constructor=context.construct) as routed:
                        result = routed(*args, **kwargs)
                context.finish()
                return result
            except BaseException as error:
                try:
                    context.finish(error)
                except BaseException:
                    # Retain the customer's primary exception, including control
                    # exceptions. A failed record never becomes a completed run.
                    try:
                        error.add_note('Akavion could not publish the local terminal record.')
                    except BaseException:
                        pass
                raise
            finally:
                ACTIVE.reset(token)
        return invoke
    return decorate


class _Local:
    def __init__(self, selector, plan, function, directory, report_interval=60, *,
                 telemetry_id=None, persistent=False, state_fallback=False, verified_client=None):
        from ._files import entrypoint_hash
        self.selector, self.plan, self.directory = selector, plan, directory
        self.source = Path(function.__code__.co_filename).resolve()
        self.source_sha = entrypoint_hash(self.source)
        self.trainer = self.session = self.guard = None
        self.completed = 0
        self.constructed = self.final_validated = self.finished = False
        self.guard_failure = None
        self.verl_report = None
        self.skyrl_report = None
        self.miles_report = None
        self.slime_report = None
        self.started = time.monotonic_ns()
        self.monitor_overhead_ns = 0
        self.local_evals = []
        self.report_interval = report_interval
        self.telemetry_id, self.telemetry_persistent = telemetry_id, persistent
        self.telemetry_state_fallback = state_fallback
        self.verified_client = verified_client
        self.monitor = None
        self.metric_ids = self.eval_ids = ()

    def record_step(self, completed, tokens=None):
        self.completed = max(self.completed, completed)

    def record_eval(self, item):
        require(len(self.local_evals) < 32, invalid('local_eval_limit'))
        self.local_evals.append(item)

    def construct(self, *args, **kwargs):
        from . import _profile
        from .trl import _check_composed, _guarded_trainer, _hold, _has_loader_workers
        from akavion_runtime import composed, profile
        from akavion_runtime.checked_train import monitor_binding
        from transformers import TrainerCallback
        require(not self.constructed, invalid('akavion_multiple_trainers'))
        self.constructed = True
        root, snapshot = _profile.pinned_root()
        if args:
            bound = inspect.signature(root.__init__).bind(None, *args, **kwargs)
            kwargs = {k: v for k, v in bound.arguments.items() if k != 'self'}
        config = _profile.kwargs_and_config(root, kwargs)
        require(config.world_size == 1 and config.dataloader_num_workers == 0,
                unsupported('unsupported_stack'))
        from .trl import _audit_trl_rollout
        _audit_trl_rollout(config, kwargs.get('model'))
        composition = self.plan['composition']
        strict = composition in ('composed_exact', 'configured_schedule')
        construction = _profile.preconstruction(config, kwargs['model'], snapshot, self.source_sha, strict=strict)
        from ._token_usage import observed_trainer_class
        observed_root = observed_trainer_class(root, self)
        if composition == 'composed_exact':
            cls = composed.trainer_class(observed_root, source=root)
        elif composition == 'configured_schedule':
            from akavion_runtime import schedule
            cls = schedule.trainer_class(observed_root, self.plan, source=root)
        else:
            cls = observed_root
        trainer = _guarded_trainer(cls, composition)(**kwargs)
        self.trainer = trainer
        require(trainer.accelerator.num_processes == 1, unsupported('unsupported_world_size'))
        facts = _profile.realized(trainer, construction, strict=strict)
        construction['effective_config'] = _profile.config(trainer.args)
        guards = dict(realized_semantics=facts)
        if composition == 'composed_exact':
            _check_composed(trainer, root, guards)
        elif composition == 'configured_schedule':
            schedule.check_constructed(trainer, root, guards, self.plan)
        # Preserve epoch-based customer scripts. The framework supplies its
        # derived positive horizon at train_begin; never change their args.
        horizon = config.max_steps if type(config.max_steps) is int and config.max_steps > 0 else None
        from ._local_telemetry import LocalMonitor
        self.monitor = LocalMonitor(self.directory, self.plan['composition'], self.report_interval,
                                    run_id=self.telemetry_id, persistent=self.telemetry_persistent,
                                    state_fallback=self.telemetry_state_fallback,
                                    client=self.verified_client)
        owner = self

        class Guard(TrainerCallback):
            last_step = None
            binding = None

            @contextmanager
            def guarding(self, *, timed=True):
                if owner.guard_failure is not None:
                    raise owner.guard_failure
                started = time.monotonic_ns() if timed else None
                try:
                    yield
                except BaseException as error:
                    owner.guard_failure = error
                    raise
                finally:
                    if started is not None:
                        owner.monitor_overhead_ns += time.monotonic_ns()-started

            def check_startup(self):
                require(monitor_binding(trainer, strict=strict) == self.binding, invalid('runtime_guard_drift'))
                profile.check_snapshot(snapshot)
                from ._files import entrypoint_hash
                require(entrypoint_hash(owner.source) == owner.source_sha, invalid('entrypoint_source_changed'))
                require(_profile.check_sources() == construction['sdk_files_sha256']
                        and native.binding() == construction['native'], invalid('runtime_source_changed'))

            def on_train_begin(self, args, state, control, train_dataloader=None, **_):
                nonlocal horizon
                with self.guarding():
                    require(owner.session is None and self.last_step is None,
                            invalid('akavion_duplicate_train_begin'))
                    require(not _has_loader_workers(args, train_dataloader), unsupported('unsupported_stack'))
                    profile.check_model_attachments(trainer.model, trainer=trainer, strict=strict)
                    require(state.global_step == 0 and type(state.max_steps) is int and state.max_steps > 0
                            and (horizon is None or state.max_steps == horizon), invalid('fresh_horizon_required'))
                    horizon = state.max_steps
                    require(_profile.config(args) == construction['effective_config'], invalid('stale_config'))
                    require(_profile.realized(trainer, construction, strict=strict) == facts,
                            invalid('realized_binding_mismatch'))
                    require(_profile.callback_facts(trainer) == guards['callbacks'], invalid('callback_binding_mismatch'))
                    self.binding = monitor_binding(trainer, strict=strict)
                    self.check_startup()
                    owner.session = native.module().local_session(owner.selector, horizon,
                        native.binding()['artifact_sha256'])
                    native.transition(owner.session.begin(json.dumps(dict(global_step=0, horizon=horizon,
                        configured_horizon=horizon, startup_us=0, prefix=None))))
                    self.last_step = 0
                    owner.monitor.start('trl_grpo', horizon, devices=[trainer.accelerator.device])

            def on_step_begin(self, args, state, control, **_):
                with self.guarding():
                    native.transition(owner.session.step_begin(state.global_step))

            def on_pre_optimizer_step(self, args, state, control, **_):
                with self.guarding():
                    native.transition(owner.session.pre_optimizer(state.global_step))

            def on_step_end(self, args, state, control, **_):
                with self.guarding():
                    native.transition(owner.session.step_end(state.global_step))
                    self.last_step = owner.completed = state.global_step
                    owner.final_validated = False
                    owner.monitor.step(state.global_step)

            def on_log(self, args, state, control, logs=None, **_):
                owner.monitor.step(state.global_step, logs or {})

            def final(self, intact):
                with self.guarding():
                    require(intact() and self.last_step == horizon, invalid('incomplete_training'))
                    if composition == 'composed_exact':
                        counts = trainer.composed_exact.as_dict()
                        require(not counts['pinned_windows'] and not counts['disabled']
                                and not counts['probe_failures'] and counts['late_rescoring_passes'] == 0,
                                unsupported('composed_execution_incomplete'))
                    elif composition == 'configured_schedule':
                        from akavion_runtime import schedule
                        schedule.validate_final(trainer, owner.plan)
                    owner.final_validated = True

        guard = self.guard = Guard()
        trainer.add_callback(guard)
        guards['callbacks'] = _profile.callback_facts(trainer)
        trainer._akavion_guard = guard
        _hold(trainer, self, guard.guarding, guard.final, lambda: self.final_validated)
        return trainer

    def finish(self, error=None):
        if self.finished:
            return
        self.finished = True
        from ._files import write
        counters = getattr(self.trainer, 'composed_exact', None)
        counts = counters.as_dict() if counters is not None else None
        schedule_counters = getattr(self.trainer, 'akavion_schedule', None)
        if schedule_counters is not None:
            schedule_counts = schedule_counters.as_dict()
            counts = schedule_counts if counts is None else {**counts, **schedule_counts}
        pinned = counts.get('pinned_windows') if isinstance(counts, dict) else None
        fallback_batches = sum(pinned.values()) if isinstance(pinned, dict) else 0
        success = error is None and self.guard_failure is None and self.final_validated
        if self.verl_report is not None:
            status = self.verl_report
            success = error is None and status['status'] == 'released' and not status['poisoned']
            self.completed = (status.get('optimized_updates')
                              if self.plan['composition'] in ('composed_exact', 'configured_schedule') else None)
        telemetry_record = None
        if self.monitor is not None:
            telemetry_record = self.monitor.metadata()
        elif self.verl_report is not None:
            from ._files import read
            try:
                telemetry_record = json.loads(read(self.directory/'telemetry-local.json', 4096))
                if self.plan['composition'] == 'baseline':
                    self.completed = telemetry_record['completed_steps']
            except (OSError, ValueError, KeyError, TypeError):
                pass
        try:
            record = None
            if self.session is not None:
                record = native.finalize(self.session, success, None if success else 'local_training_incomplete',
                    dict(source='runtime_observation', composed_counters_complete=success and counts is not None,
                         monitor_overhead_ns=self.monitor_overhead_ns, fallback_batches=fallback_batches, event_log_dropped_events=0,
                         event_log_dropped_bytes=0, all_in_host_wall_us=(time.monotonic_ns()-self.started)//1000),
                    self.directory/'training-local.json')
            ws_decl = getattr(self.trainer, '_fws_weight_sync_declaration', None)
            write(self.directory/'cpp-run.json', dict(schema='akavion.cpp-local-run.v1',
                plan=self.plan, native=native.binding(), completed_steps=self.completed,
                native_packaging=dict(implementation='cpp23',wheel_tag='cp312-cp312-linux_x86_64',
                    wire_abi_token_is_not_packaging_acceptance=True),
                status='complete' if success else 'failed', counters=counts, training=record,
                evals=self.local_evals, verl=self.verl_report, telemetry=telemetry_record,
                **(ws_decl if isinstance(ws_decl, dict) else {}),
                **({'skyrl': self.skyrl_report} if self.skyrl_report is not None else {}),
                **({'miles': self.miles_report} if self.miles_report is not None else {}),
                **({'slime': self.slime_report} if self.slime_report is not None else {}),
                authority='local_selection_not_hosted_authorization'), 1 << 20)
        except BaseException as finish_error:
            if self.monitor is not None:
                self.monitor.finish(finish_error)
            raise
        if self.monitor is not None:
            failure = error if error is not None else self.guard_failure
            if not success and failure is None:
                failure = invalid('local_training_incomplete')
            self.monitor.finish(failure)
        if error is None:
            require(success, invalid('local_training_incomplete'))
