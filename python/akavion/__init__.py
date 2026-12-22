"""Akavion's explicit, in-process TRL SDK."""
from contextvars import ContextVar
from functools import wraps
import inspect
import os
from pathlib import Path
import tempfile
import time
from uuid import uuid4

from akavion_runtime import native
from akavion_runtime.rollout import (
    NgramDecision,
    NgramRegimeFacts,
    HardenedRolloutConfig,
    apply_rollout_config,
    audit_rollout_config,
    build_rollout_config,
    evaluate_ngram_regime,
)
from akavion_runtime.status import Refusal, invalid
from ._files import digest, entrypoint_hash, new_dir, read, sync_dir, write
from ._telemetry import Telemetry, consent, metric_values, validate_ids
from ._transport import Client, TransportError
from . import _spool

__version__ = '0.8.0'
__all__ = ['Refusal', 'eval', 'optimize', 'profile', 'run', 'step']

ACTIVE = ContextVar('akavion_context', default=None)

_FUSION_COUNTS = ('fused_forwards', 'fused_batches', 'metric_batches', 'rollout_batches', 'fallback_batches')
_FUSION_REASONS = frozenset((
    'no_engine_mismatch_correction', 'evaluation', 'misaligned_generation', 'unsupported_loss_type',
    'unknown_ratio_mode', 'multi_process', 'unrecognized_trainer_source',
))


def _bounded_count(value):
    return type(value) is int and 0 <= value < 1 << 64


def _fusion_coverage(trainer, counters, completed, training_sha, native_complete):
    record = dict(schema='akavion.fusion-coverage-local.v1', status='incomplete',
                  reason='counters_unavailable', training_sha256=training_sha, completed_steps=completed,
                  gradient_accumulation_steps=None, steps_per_generation=None,
                  expected_forwards=None, expected_batches=None, counts=None, fallback_reasons=None)
    if counters is None:
        return record
    counts = {name: getattr(counters, name, None) for name in _FUSION_COUNTS}
    reasons = getattr(counters, 'fallback_reasons', None)
    if (not all(_bounded_count(value) for value in counts.values())
            or type(reasons) is not dict or not reasons.keys() <= _FUSION_REASONS
            or not all(_bounded_count(n) and n > 0 for n in reasons.values())
            or sum(reasons.values()) != counts['fallback_batches']):
        return dict(record, reason='invalid_counters')
    accum, generation = trainer.args.gradient_accumulation_steps, trainer.args.steps_per_generation
    record.update(counts=counts, fallback_reasons=dict(reasons))
    if not (_bounded_count(completed) and _bounded_count(accum) and accum > 0
            and _bounded_count(generation) and generation > 0 and _bounded_count(completed * accum)):
        return dict(record, reason='invalid_geometry')
    forwards = completed * accum
    batches, remainder = divmod(forwards, generation)
    record.update(gradient_accumulation_steps=accum, steps_per_generation=generation,
                  expected_forwards=forwards, expected_batches=batches)
    if not native_complete:
        return dict(record, reason='training_incomplete')
    if counts['fallback_batches']:
        return dict(record, reason='fallback_observed')
    if (not completed or remainder or counts['fused_forwards'] != forwards
            or any(counts[name] != batches for name in ('fused_batches', 'metric_batches', 'rollout_batches'))):
        return dict(record, reason='coverage_mismatch')
    return dict(record, status='complete', reason=None)


def _publish_fusion_coverage(directory, trainer, counters, completed, training_sha, native_complete):
    coverage = _fusion_coverage(trainer, counters, completed, training_sha, native_complete)
    with tempfile.TemporaryDirectory(prefix='.fusion-coverage-', dir=directory) as staging:
        staged = Path(staging) / 'record.json'
        write(staged, coverage, 4096)
        os.link(staged, directory / 'fusion-coverage-local.json', follow_symlinks=False)
        sync_dir(directory)


def _context():
    context = ACTIVE.get()
    if context is None:
        raise invalid('akavion_context_missing')
    return context


def _window(value):
    warmup, window = value
    if type(warmup) is not int or type(window) is not int or not 1 <= warmup <= 16 or not 1 <= window <= 64:
        raise invalid('profile_window_bounds')
    return warmup, window


def profile(*, adapter='auto', observe_steps=(1, 2), report_interval=60, metric_ids=(), eval_ids=(), run_dir=None,
            weight_sync='upstream_peft_merge_unmerge'):
    """Observe the first complete window of one productive invocation."""
    return _decorator('profile', adapter, None, 'refuse', observe_steps, report_interval, metric_ids, eval_ids, run_dir, weight_sync)


def optimize(function=None, *, strategy=None, adapter='auto', on_unavailable='refuse', observe_steps=(1, 2), report_interval=60,
             metric_ids=(), eval_ids=(), run_dir=None, weight_sync='upstream_peft_merge_unmerge'):
    """Select a guarded strategy; default to all four local exact optimizations.

    Local execution requires no account or platform connection. Explicit local
    and hosted strategy selectors remain available for targeted selection.
    """
    if strategy is None:
        strategy = {
            'schema': 'akavion.strategy-config.v4',
            'optimizations': {
                'rescore_fusion': True,
                'zero_advantage_row_packing': True,
                'witness_elision': True,
                'fast_weight_sync': True,
            },
        }
    is_local = (
        (type(strategy) is str and (strategy.startswith('local/')
                                    or strategy.lstrip().startswith('{')
                                    or strategy.endswith('.json')))
        or isinstance(strategy, os.PathLike)
        or type(strategy) is dict
    )
    if is_local:
        if metric_ids or eval_ids:
            raise invalid('local_telemetry_ids_unsupported')
        from .cpp import local_optimize
        decorator = local_optimize(strategy, adapter=adapter, on_unavailable=on_unavailable,
                                   run_dir=run_dir, weight_sync=weight_sync, report_interval=report_interval)
    else:
        decorator = _decorator('optimize', adapter, strategy, on_unavailable, observe_steps, report_interval, metric_ids, eval_ids, run_dir, weight_sync)
    return decorator if function is None else decorator(function)


def run(*, strategy, **kwargs):
    """Run one fresh checked strategy (the explicit optimize entry point)."""
    return optimize(strategy=strategy, **kwargs)


def _decorator(mode, adapter, strategy, on_unavailable, observe_steps, interval, metric_ids, eval_ids, run_dir,
               weight_sync='upstream_peft_merge_unmerge'):
    from akavion_runtime.weight_sync import validate_mode
    validate_mode(weight_sync)
    if strategy is not None:
        try:
            native.module().parse_selector(strategy)
        except (ValueError, TypeError):
            raise invalid('invalid_strategy_reference') from None
    if adapter not in ('auto', 'trl') or on_unavailable not in ('refuse', 'baseline'):
        raise invalid('akavion_options_invalid')
    if type(interval) is not int or not 15 <= interval <= 600:
        raise invalid('akavion_report_interval_invalid')
    window = _window(observe_steps)
    metric_ids, eval_ids = validate_ids(metric_ids), validate_ids(eval_ids)

    def decorate(function):
        if not inspect.isfunction(function) or inspect.iscoroutinefunction(function) or inspect.isgeneratorfunction(function) or inspect.isasyncgenfunction(function):
            raise invalid('akavion_entrypoint_must_be_sync_function')
        @wraps(function)
        def invoke(*args, **kwargs):
            if ACTIVE.get() is not None:
                raise invalid('akavion_nested_entrypoint')
            trial = os.environ.get('AKAVION_TRIAL_CONTRACT')
            if trial:
                from ._trial import invoke_trial
                return invoke_trial(function, args, kwargs, trial, metric_ids, eval_ids, weight_sync=weight_sync)
            from ._usage import verify_startup_access
            verified, _verified_client, _reason = verify_startup_access()
            if not verified:
                return function(*args, **kwargs)
            effective_mode = os.environ.get('AKAVION_MODE', mode)
            if effective_mode not in ('profile', 'optimize') or effective_mode == 'optimize' and strategy is None:
                raise invalid('akavion_invocation_mode_invalid')
            context = _Invocation(effective_mode, strategy, on_unavailable, function, window, interval,
                                  metric_ids, eval_ids, run_dir)
            context.weight_sync = weight_sync
            token = ACTIVE.set(context)
            try:
                try:
                    from ._routing import entrypoint
                    with entrypoint(function, adapter) as routed:
                        result = routed(*args, **kwargs)
                    if weight_sync == 'peft_out_of_place':
                        from akavion_runtime.weight_sync import finish
                        finish(context.trainer)
                except BaseException as err:
                    context.finish_safely(err)
                    raise
                context.finish_safely()
                return result
            finally:
                ACTIVE.reset(token)
        return invoke
    return decorate


def step(completed):
    """Record a generic entrypoint's completed iteration count locally."""
    context = _context()
    if isinstance(context, _Invocation) and not context._is_owner():
        return
    if type(completed) is not int or not 0 <= completed < 1 << 64:
        raise invalid('invalid_step')
    context.record_step(completed)


def eval(eval_id, values, *, step=None):
    """Report bounded numeric values for an eval ID declared on the decorator."""
    context = _context()
    if isinstance(context, _Invocation) and not context._is_owner():
        return
    if eval_id not in context.eval_ids:
        raise invalid('undeclared_eval')
    if step is not None and (type(step) is not int or not 0 <= step < 1 << 64):
        raise invalid('invalid_step')
    measurements = metric_values(values, context.metric_ids)
    if measurements:
        item = dict(step=context.completed if step is None else step, eval_id=eval_id, values=measurements)
        context.record_eval(item)


def _distributed_launch():
    for name in ('WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'PMI_SIZE', 'OMPI_COMM_WORLD_SIZE', 'MV2_COMM_WORLD_SIZE'):
        if value := os.environ.get(name):
            try:
                if int(value) != 1:
                    return True
            except ValueError:
                return True
    return False


class _Invocation:
    def __init__(self, mode, strategy, on_unavailable, function, window, interval, metric_ids, eval_ids, run_dir):
        self._pid = os.getpid()
        self.mode, self.selector, self.on_unavailable = mode, strategy, on_unavailable
        self.observe_steps, self.metric_ids, self.eval_ids = window, metric_ids, eval_ids
        self.source = Path(function.__code__.co_filename).absolute()
        self.directory = self.source_sha = None
        self.telemetry = self.client = self.strategy_ref = self.authorization_id = None
        self.fallback = self.session = self.trainer = self.observer = None
        self.constructed = self.checked_begin = False
        self.completed = 0
        self.monitor_overhead_ns = 0
        self.guard_failure = None
        self.final_validated = False
        self.local_evals = []
        self.pending_evals = []
        self.telemetry_framework = None
        self.unsupported_scope = None
        self.profile_status = 'not_observed:entrypoint_only'
        self.started = time.monotonic_ns()
        self.exec_strategy = None
        self.requested_composition = None
        self.nonfinite_state = False
        self.categories = frozenset()
        self.setup_error = None
        if _distributed_launch():
            self.suppress_observation('unsupported_world_size')
        parsed, consent_error = frozenset(), None
        try:
            from ._usage import gpu_usage_consent
            raw_parsed = consent()
            parsed = gpu_usage_consent() | ({'planning'} if 'planning' in raw_parsed else frozenset())
        except Exception as exc:
            consent_error = exc
        setup_reason = 'run_directory_unavailable'
        try:
            requested_dir = os.environ.get('AKAVION_RUN_DIR') or run_dir
            run_id = str(uuid4())
            persistent = state_fallback = False
            if requested_dir:
                self.directory = new_dir(requested_dir)
            elif parsed - {'planning'} and not self.unsupported_scope:
                try:
                    self.directory = _spool.persistent_directory(run_id)
                    persistent = True
                except (OSError, ValueError, RuntimeError, Refusal):
                    state_fallback = True
            if self.directory is None:
                self.directory = Path(tempfile.mkdtemp(prefix='akavion-run-')).absolute()
            setup_reason = 'entrypoint_source_unavailable'
            self.source_sha = entrypoint_hash(self.source)
            setup_reason = 'invalid_consent'
            if consent_error is not None:
                raise consent_error
            self.categories = parsed
            upload_error = None
            try:
                if self.categories:
                    self.client = Client.environment()
            except TransportError as exc:
                upload_error = exc.code
                self.client = None
            setup_reason = 'monitor_setup_failed'
            self.telemetry = Telemetry(self.directory, self.categories - {'planning'}, (), (), interval, self.client,
                                       run_id=run_id, persistent=persistent)
            if self.categories - {'planning'}:
                _spool.notice(self.directory, self.telemetry.binding, persistent=persistent, error=upload_error,
                              fallback=state_fallback, unsupported=self.unsupported_scope)
        except Exception:
            self.setup_error = setup_reason
            if self.mode == 'profile' and self.unsupported_scope is None:
                self.profile_status = 'not_observed:' + self.setup_error

    def _is_owner(self):
        return self._pid == os.getpid()

    def suppress_observation(self, reason):
        if not self._is_owner():
            return
        if self.unsupported_scope is None:
            self.unsupported_scope = reason
            self.profile_status = 'not_observed:' + reason
            if self.observer is not None:
                self.observer.failure = reason
                self.observer.clock.active = False

    def record_step(self, completed, tokens=None):
        if not self._is_owner():
            return
        self.completed = max(self.completed, completed)
        if self.telemetry is not None:
            self.telemetry.update(self.completed, tokens)

    def record_eval(self, item):
        if not self._is_owner():
            return
        if len(self.local_evals) < 32:
            self.local_evals.append(item)

    def allow_fallback(self, reason):
        if self.on_unavailable != 'baseline':
            raise invalid(reason)
        if self.session is not None and self.exec_strategy == 'composed_exact':
            # A statically refused admitted C is terminal before any update. Keep
            # that record, then run the whole upstream Baseline as an explicit
            # unavailable fallback; no subset or false checked-C completion.
            native.finalize(self.session, False, reason,
                dict(source='runtime_observation', composed_counters_complete=False,
                     monitor_overhead_ns=0, fallback_batches=0, event_log_dropped_events=0,
                     event_log_dropped_bytes=0, all_in_host_wall_us=(time.monotonic_ns() - self.started) // 1000),
                self.directory / 'training-local.json')
            self.session = None
        self.fallback = reason
        self.exec_strategy = 'baseline'

    def register_telemetry(self, framework, horizon=None):
        if not self._is_owner():
            return
        telemetry = self.telemetry
        if not self.categories or telemetry is None or self.unsupported_scope:
            return
        with telemetry._locked() as acquired:
            if not acquired:
                telemetry.errors += 1
                return
            if telemetry.finalized:
                return
            if telemetry.registration_bytes is None:
                mode = ('baseline_fallback' if self.fallback else 'generic' if framework == 'unknown'
                        else self.mode)
                # An unresolved selector cannot create a registration claiming a strategy ID.
                if mode == 'optimize' and self.strategy_ref is None:
                    mode = 'generic'
                telemetry.registration(mode=mode, framework=framework, strategy=self.strategy_ref,
                                       reason=self.fallback, horizon=horizon)
            if self.telemetry_framework is None:
                self.telemetry_framework = framework
                telemetry.visible_gpus()
            if telemetry.outbox is not None:
                for item in self.pending_evals:
                    telemetry.emit('eval', item)
                self.pending_evals.clear()
            # An unknown entrypoint may fork before, or without, creating a trainer.
            if self.telemetry_framework == 'trl_grpo':
                telemetry.start_reporter()

    def finish_safely(self, exc=None):
        if not self._is_owner():
            return
        # Customer return values and exceptions take precedence over observation failures.
        try:
            self.finish(exc)
        except Exception:
            if self.telemetry is not None:
                self.telemetry.ended.set()

    def finish(self, exc):
        if not self._is_owner() or self.directory is None:
            return
        if getattr(self, 'guard_failure', None) is not None:
            # The first guard failure decides the terminal record, even if customer
            # code swallowed it or a later, unrelated exception followed.
            exc = self.guard_failure
        elif exc is None and self.checked_begin and not getattr(self, 'final_validated', False):
            # A guarded run is published as complete only after its final validation.
            exc = invalid('runtime_guard_drift')
        terminal = 'completed' if exc is None else 'stopped' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed'
        record_sha = None
        if self.observer is not None and self.profile_status != 'complete':
            self.profile_status = 'not_observed:' + (self.observer.failure or 'partial_window')
        if self.session is not None:
            counters = getattr(self.trainer, 'rescore_fusion', None)
            record_path = self.directory / 'training-local.json'
            fallback_count = getattr(counters, 'fallback_batches', 0)
            metadata = dict(source='runtime_observation', monitor_overhead_ns=self.monitor_overhead_ns,
                            fallback_batches=fallback_count if _bounded_count(fallback_count) else 0,
                            event_log_dropped_events=0, event_log_dropped_bytes=0,
                            all_in_host_wall_us=(time.monotonic_ns() - self.started) // 1000)
            coverage_complete = False
            if self.exec_strategy == 'composed_exact':
                from . import _coverage
                completed, partial = self.session.snapshot()
                coverage = _coverage.snapshot(self.trainer, completed,
                    finished=exc is None and self.checked_begin and not partial
                             and completed == getattr(getattr(self.trainer, 'state', None), 'max_steps', None),
                    nonfinite=self.nonfinite_state)
                if coverage['counts'] is not None:
                    pinned = sum(coverage['counts']['pinned_batches'].values()) + sum(coverage['counts']['pinned_windows'].values())
                    metadata['fallback_batches'] = pinned if _bounded_count(pinned) else 0
                # The native terminal never claims coverage that was not durably written.
                try:
                    coverage_complete = _coverage.publish(self.directory, coverage)
                except (OSError, ValueError, TypeError):
                    # Retain a truthful terminal with coverage=false if local
                    # coverage publication fails; never infer it from admission.
                    if self.telemetry is not None:
                        self.telemetry.errors += 1
            if self.exec_strategy in ('baseline', 'composed_exact'):
                metadata['composed_counters_complete'] = coverage_complete
            reason = 'backend_exception' if exc is not None else None
            if isinstance(exc, Refusal) and exc.reason in {
                'runtime_guard_drift', 'runtime_step_drift', 'fresh_horizon_required',
                'callback_binding_mismatch', 'activation_cost_bound_exceeded',
                'rescore_fusion_guard_failed', 'entrypoint_source_changed', 'runtime_source_changed',
                'realized_binding_mismatch', 'native_build_mismatch', 'static_composed_refused', 'composed_exact_guard_failed',
            }:
                reason = exc.reason
            capture_coverage = counters is not None or self.exec_strategy == 'rescore_fusion'
            try:
                native_record = native.finalize(self.session, exc is None, reason, metadata, record_path)
                record_sha = digest(read(record_path, 65536))
            except Exception:
                if capture_coverage:
                    self.finish_fusion_coverage(counters, None, False)
                raise
            terminal = {'complete': terminal, 'failed_partial': 'failed_partial',
                        'static_fusion_refused': 'refused', 'static_composed_refused': 'refused', 'refused_before_update': 'refused'}[native_record['status']]
            self.completed = native_record['last_completed_optimizer_step']
            if (exc is None and self.completed > 0 and native_record['reason'] == 'partial_training'
                    and not native_record['partial_state']):
                terminal = 'stopped'
            if capture_coverage:
                self.finish_fusion_coverage(counters, record_sha, native_record['status'] == 'complete' and exc is None)
        elif isinstance(exc, Refusal) and not self.completed:
            terminal = 'refused'
        record = dict(schema='akavion.sdk-run-local.v1', launch='in_process', status=terminal, mode=self.mode,
                      coverage='entrypoint_only',
                      profile_status=self.profile_status, requested_composition=self.requested_composition, executed_strategy=self.exec_strategy if terminal != 'refused' else None,
                      fallback_reason=self.fallback, authorization_id=self.authorization_id,
                      completed_steps=self.completed, process_wall_ns=time.monotonic_ns() - self.started)
        if getattr(self, 'weight_sync', None) == 'peft_out_of_place':
            record['weight_sync'] = 'peft_out_of_place'
        try:
            if self.local_evals:
                write(self.directory / 'evals-local.json', self.local_evals, 128 << 10)
            if self.telemetry is None:
                return
            failure = None
            if exc is not None:
                failure = dict(
                    code='guard_refusal' if isinstance(exc, Refusal) else 'signal' if isinstance(exc, KeyboardInterrupt) else 'exception_python',
                    reason=None, last_completed_step=self.completed, update_may_be_partial=terminal == 'failed_partial')
            self.telemetry.finish(dict(status=terminal, completed_steps=self.completed,
                executed_strategy=record['executed_strategy'], fallback_reason=self.fallback if record['executed_strategy'] else None,
                record_sha256=record_sha), failure=failure, late_register=lambda: self.register_telemetry('unknown'))
        except Exception:
            if self.telemetry is not None:
                self.telemetry.errors += 1
            raise
        finally:
            if self.telemetry is not None:
                self.telemetry.ended.set()
            observed_framework = (self.telemetry_framework == 'trl_grpo'
                                  or (self.telemetry_framework is None
                                      and (self.telemetry is None or not self.categories)))
            if self.trainer is not None and not self.unsupported_scope and observed_framework:
                record['coverage'] = 'trainer_observed'
            record['telemetry_errors'] = self.telemetry.errors if self.telemetry is not None else 0
            record['telemetry_drops'] = self.telemetry.drops_snapshot if self.telemetry is not None else {}
            write(self.directory / 'run-local.json', record, 4096)

    def finish_fusion_coverage(self, counters, training_sha, native_complete):
        if not self._is_owner():
            return
        try:
            _publish_fusion_coverage(self.directory, self.trainer, counters, self.completed, training_sha, native_complete)
        except Exception:
            # Never change customer outcomes or the historical SDK receipt.
            # A missing coverage file or this fixed error marker bars acceptance.
            try:
                write(self.directory / 'fusion-coverage-error.json',
                      dict(schema='akavion.fusion-coverage-error.v1', reason='coverage_artifact_unavailable'), 4096)
            except Exception:
                pass
