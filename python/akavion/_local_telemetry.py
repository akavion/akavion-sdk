"""Consented GPU-usage observation of local C++ strategies, independent of admission.

Exports only minimum authenticated run identity, start/close attribution, and
deduplicated GPU accounting (`accounting`, `lifecycle`). Evaluation, training
scalar (`metrics`), and `progress`/`heartbeat` exports remain disabled.
"""
from contextlib import contextmanager
import os
import sys
import threading
import time

from akavion_runtime.status import Refusal

from ._files import write
from ._telemetry import Telemetry
from ._transport import Client, TransportError
from ._token_usage import ACTIVE_MONITOR, observed_log_counters
from ._usage import discover_gpus, gpu_usage_consent, is_non_coordinator_rank

_TRACKING_LOCK = threading.Lock()


class LocalMonitor:
    def __init__(self, directory, composition, interval, *, run_id=None, persistent=False,
                 state_fallback=False, client=None):
        self.directory, self.composition, self.interval = directory, composition, interval
        self.run_id, self.persistent = run_id, persistent
        self.state_fallback = state_fallback
        self._verified_client = client
        self.pid, self.thread = os.getpid(), threading.get_ident()
        self.analytics = None
        self.analytics_start = None
        self.telemetry = None
        self.usage = None
        self.completed = 0
        self.bound_gpus = 0
        self.framework = self.horizon = None
        self.errors = 0
        self.setup_error = None
        self.finished = False

    def start(self, framework, horizon, *, world_size=1, devices=None, gpus=None):
        self.framework, self.horizon = framework, horizon
        if is_non_coordinator_rank():
            return
        max_world_size = (
            4096 if framework in ('skyrl_grpo', 'verl_ppo', 'miles_grpo', 'slime_grpo') else 1
        )
        if type(world_size) is not int or not 1 <= world_size <= max_world_size:
            self.setup_error = 'unsupported_world_size'
            return
        try:
            from ._telemetry_config import category_enabled, dashboard_configured
            if not dashboard_configured():
                if not category_enabled('basic') and not category_enabled('hardware'):
                    return
                from .telemetry import Run
                self.analytics = Run(framework, world_size=world_size)
                self.analytics_start = time.monotonic_ns()
                if category_enabled('hardware'):
                    discovered = discover_gpus(world_size=world_size, devices=devices, descriptors=gpus)
                    self.bound_gpus = len(discovered)
                    self.analytics.event('gpu_binding', {'gpus': [
                        {'model': model, 'memory_gib': max(1, round(memory / (1 << 30)))}
                        for _, model, memory in discovered]})
                self.analytics.event('run_started', {})
                return
            categories = gpu_usage_consent()
            if not categories:
                return
            client, upload_error = self._verified_client, None
            if client is None:
                try:
                    client = Client.environment()
                except TransportError as error:
                    upload_error = error.code
            telemetry = self.telemetry = Telemetry(
                self.directory, categories, (), (), self.interval, client,
                run_id=self.run_id, persistent=self.persistent,
            )
            telemetry.registration(
                mode='profile', framework=framework, horizon=horizon,
                trainer_observed=True, world_size=world_size,
            )
            self.usage = telemetry.usage
            discovered = discover_gpus(world_size=world_size, devices=devices, descriptors=gpus)
            if discovered:
                self.bound_gpus = telemetry.bind_gpus(discovered)
            from . import _spool
            _spool.notice(
                self.directory, telemetry.binding, persistent=self.persistent, error=upload_error,
                fallback=self.state_fallback, unsupported=None,
            )
            telemetry.start_reporter()
            try:
                print(f'akavion: telemetry run {telemetry.run_id}; spool {str(self.directory)!r}', file=sys.stderr)
            except OSError:
                pass
        except Exception:
            self.setup_error = 'monitor_setup_failed'
            self.errors += 1

    def start_verl(self, config, *, gpus=None):
        try:
            horizon = config.trainer.total_training_steps
            world = config.trainer.nnodes * config.trainer.n_gpus_per_node
        except Exception:
            self.setup_error = 'monitor_config_unavailable'
            self.errors += 1
            return
        self.start(
            'verl_ppo',
            horizon if type(horizon) is int and horizon > 0 else None,
            world_size=world,
            gpus=gpus,
        )

    def step(self, completed, values=None):
        if self.pid != os.getpid() or self.thread != threading.get_ident() or self.finished:
            return
        if (type(completed) is not int or completed < self.completed
                or self.horizon is not None and completed > self.horizon):
            self.errors += 1
            return
        self.completed = completed
        if self.analytics is not None:
            self.analytics.event('process_interval', {'start_mono_ns': self.analytics_start,
                                                      'end_mono_ns': time.monotonic_ns()})
        if values and self.usage is not None:
            try:
                counters = observed_log_counters(values)
                if counters:
                    self.record_usage(counters, observation_id=f'framework-log:{completed}')
            except Exception:
                self.errors += 1

    def record_usage(self, counters, *, observation_id, producer='explicit', observed_at_unix_ms=None):
        if self.usage is None or self.finished:
            return None
        try:
            if self.telemetry is not None:
                return self.telemetry.record_usage(counters, observation_id=observation_id, producer=producer,
                                                   observed_at_unix_ms=observed_at_unix_ms)
            return self.usage.record(counters, observation_id=observation_id, producer=producer,
                                      observed_at_unix_ms=observed_at_unix_ms)
        except Exception:
            self.errors += 1
            return None

    def metadata(self):
        telemetry = self.telemetry
        return dict(
            enabled=telemetry is not None or self.analytics is not None,
            run_id=telemetry.run_id if telemetry else None,
            framework=self.framework,
            usage_enabled=self.usage is not None,
            usage_records=self.usage.records if self.usage else 0,
            completed_steps=self.completed,
            bound_gpus=self.bound_gpus,
            mode='profile',
            selected_composition=self.composition,
            authority='observation_only_not_hosted_authorization',
            errors=self.errors + (telemetry.errors if telemetry else 0) + (self.usage.errors if self.usage and telemetry is None else 0)
                   + (telemetry.usage_reporter.errors if telemetry and telemetry.usage_reporter else 0),
            setup_error=self.setup_error,
        )

    def finish(self, error=None):
        if self.finished or self.pid != os.getpid() or self.thread != threading.get_ident():
            return
        self.finished = True
        telemetry = self.telemetry
        try:
            if self.analytics is not None:
                self.analytics.event('process_interval', {'start_mono_ns': self.analytics_start,
                                                          'end_mono_ns': time.monotonic_ns()})
                self.analytics.event('run_ended', {})
                self.analytics.close(time.monotonic() + 1.5)
            if telemetry is not None:
                status = ('completed' if error is None else 'stopped'
                          if isinstance(error, (KeyboardInterrupt, SystemExit)) else 'failed')
                failure = None if error is None else dict(
                    code='guard_refusal' if isinstance(error, Refusal) else
                         'signal' if isinstance(error, (KeyboardInterrupt, SystemExit)) else 'exception_python',
                    reason=None, last_completed_step=self.completed, update_may_be_partial=True)
                telemetry.finish(dict(status=status, completed_steps=self.completed,
                    executed_strategy='baseline' if error is None and self.composition == 'baseline' else None,
                    fallback_reason=None, record_sha256=None), failure=failure)
        except Exception:
            self.errors += 1
        # The unsigned path must not allocate a spool, but an existing execution
        # directory still needs its local completion summary (including veRL's
        # actor-to-driver completed-step handoff).
        if self.directory.is_symlink() or not self.directory.is_dir():
            return
        try:
            write(self.directory/'telemetry-local.json', self.metadata(), 4096)
        except Exception:
            self.errors += 1


@contextmanager
def observe_verl_tracking(monitor, config, *, gpus=None):
    """Observe only completed step count for terminal run attribution; export no scalars."""
    from verl.trainer.ppo.v1 import trainer_base
    from verl.utils import tracking
    original = trainer_base.Tracking
    if (not isinstance(original, type) or original is not tracking.Tracking
            or not _TRACKING_LOCK.acquire(blocking=False)):
        monitor.setup_error = 'trainer_observer_unavailable'
        monitor.errors += 1
        yield
        return
    try:
        project, experiment = config.trainer.project_name, config.trainer.experiment_name
        owner_thread = threading.get_ident()
        observed = None

        class ObservedTracking(original):
            def __init__(self, *args, **kwargs):
                nonlocal observed
                super().__init__(*args, **kwargs)
                supplied_project = kwargs.get('project_name', args[0] if args else None)
                supplied_experiment = kwargs.get('experiment_name', args[1] if len(args) > 1 else None)
                if (observed is None and threading.get_ident() == owner_thread
                        and supplied_project == project and supplied_experiment == experiment):
                    observed = self

            def log(self, data, step, backend=None):
                result = super().log(data, step, backend)
                if (self is observed and threading.get_ident() == owner_thread
                        and isinstance(data, dict) and 'timing_s/step' in data):
                    monitor.step(step, data)
                return result

        trainer_base.Tracking = ObservedTracking
        monitor.start_verl(config, gpus=gpus)
        token = ACTIVE_MONITOR.set(monitor)
        try:
            yield
        finally:
            ACTIVE_MONITOR.reset(token)
    finally:
        trainer_base.Tracking = original
        _TRACKING_LOCK.release()
