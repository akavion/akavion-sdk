"""Content-free observed consumption counters and durable, idempotent replay.

These counters describe inference work, not training token visits or billing prices.
Unknown quantities stay absent. Cache and reasoning counters may overlap the
input/output counts: consumers must not sum every field into a token total.
"""
from __future__ import annotations

from contextvars import ContextVar
import numbers
import os
import threading
import tempfile
import time
import weakref
from uuid import uuid4

from akavion_runtime.status import Refusal

from ._files import checked_dir, decoded, digest, encoded, read, sync_dir, upload_lock, write

COUNTERS = frozenset({'input_tokens', 'output_tokens', 'prefill_tokens', 'cache_read_tokens',
                      'cache_write_tokens', 'reasoning_tokens', 'requests', 'failed_requests'})
SOURCES = frozenset({'trl_grpo', 'verl_ppo', 'skyrl_grpo', 'miles_grpo', 'slime_grpo', 'inference'})
MAX_COUNTER = (1 << 53) - 1
MAX_RECORDS = 10_000
DEFAULT_USAGE_BATCH = 64
RECORD_CAP = 4096
ACTIVE_MONITOR = ContextVar('akavion_usage_monitor', default=None)
CONSENT_ASSERTION = {'schema': 'akavion.usage-consent.v1', 'enabled': True}


def usage_consent():
    from ._telemetry_config import usage_enabled
    return usage_enabled()


def validated_counters(counters):
    if (type(counters) is not dict or not counters or not counters.keys() <= COUNTERS
            or any(type(v) is not int or not 0 <= v <= MAX_COUNTER for v in counters.values())):
        raise ValueError('invalid_usage_counters')
    for total, parts in (
        ('input_tokens', ('cache_read_tokens', 'cache_write_tokens')),
        ('input_tokens', ('prefill_tokens', 'cache_read_tokens')),
        ('output_tokens', ('reasoning_tokens',)),
        ('requests', ('failed_requests',)),
    ):
        if total in counters and sum(counters.get(part, 0) for part in parts) > counters[total]:
            raise ValueError('inconsistent_usage_counters')
    return dict(counters)


def _validate_event(event, run_id):
    from ._transport import uuid4 as checked_uuid
    if (type(event) is not dict or set(event) != {'schema', 'event_id', 'run_id', 'source',
            'observed_at_unix_ms', 'counters', 'consent', 'emitter_id'} or event['schema'] != 'akavion.usage.v1'
            or event['run_id'] != run_id or event['source'] not in SOURCES
            or type(event['observed_at_unix_ms']) is not int
            or not 0 <= event['observed_at_unix_ms'] <= 4102444800000
            or event['consent'] != CONSENT_ASSERTION
            or event['consent'].get('enabled') is not True):
        raise ValueError('invalid_usage_event')
    checked_uuid(event['emitter_id'])
    checked_uuid(event['event_id'])
    checked_uuid(event['run_id'])
    validated_counters(event['counters'])
    return event


def accounting_consent():
    from ._telemetry_config import categories
    return {'lifecycle', 'accounting'} <= categories()


def export_consent():
    from ._telemetry_config import dashboard_configured
    return usage_consent() and accounting_consent() and dashboard_configured()


def _directory(path):
    if not path.exists():
        try:
            path.mkdir(mode=0o700)
            sync_dir(path.parent)
        except FileExistsError:
            pass
    return checked_dir(path)


def _layout(directory):
    folder = _directory(directory / 'usage')
    return folder, _directory(folder / 'pending'), _directory(folder / 'receipts'), _directory(folder / 'quarantine')


def _identity_path(folder, key):
    return _directory(folder / key[:2]) / (key + '.json')


def _atomic_publish(path, event):
    raw = encoded(event)
    if len(raw) > RECORD_CAP:
        raise ValueError('invalid_usage_event')
    fd, temporary = tempfile.mkstemp(prefix='.usage-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        # Linking publishes a complete fsynced record without replacing an
        # existing observation identity. Interrupted staging is never replayed.
        os.link(temporary, path, follow_symlinks=False)
        sync_dir(path.parent)
    finally:
        os.unlink(temporary)


class UsageSpool:
    """One coordinator writer, with O(1) sharded identity receipt lookups."""
    def __init__(self, directory, run_id, source, emitter_id, *, notify=None, observe=None):
        from ._transport import uuid4 as checked_uuid
        checked_uuid(run_id)
        checked_uuid(emitter_id)
        if source not in SOURCES:
            raise ValueError('invalid_usage_source')
        self.directory = checked_dir(directory)
        self.run_id, self.source, self.emitter_id = run_id, source, emitter_id
        self.pid, self.thread = os.getpid(), threading.get_ident()
        self.lock = threading.Lock()
        self.records = self.errors = 0
        self.notify, self.observe = notify, observe
        requested_mode = os.environ.get('AKAVION_USAGE_MODE', '')
        if requested_mode not in ('', 'explicit'):
            raise ValueError('invalid_usage_mode')
        self.explicit_only = requested_mode == 'explicit'
        self._pending_count = None
        self._producer = None

    def record(self, counters, *, observation_id, producer='explicit', observed_at_unix_ms=None):
        if not export_consent():
            return None
        if os.getpid() != self.pid:
            return None
        if threading.get_ident() != self.thread:
            with self.lock:
                self.errors += 1
            return None
        if type(observation_id) is not str or not 1 <= len(observation_id) <= 256:
            raise ValueError('invalid_usage_observation_id')
        if producer not in ('explicit', 'automatic'):
            raise ValueError('invalid_usage_producer')
        if producer == 'automatic' and self.explicit_only:
            return None
        counters = validated_counters(counters)
        if observed_at_unix_ms is None:
            observed_at_unix_ms = time.time_ns() // 1_000_000
        if type(observed_at_unix_ms) is not int or not 0 <= observed_at_unix_ms <= 4102444800000:
            raise ValueError('invalid_usage_timestamp')
        event = dict(schema='akavion.usage.v1', event_id=str(uuid4()), run_id=self.run_id,
                     source=self.source, emitter_id=self.emitter_id, observed_at_unix_ms=observed_at_unix_ms,
                     counters=counters, consent=dict(CONSENT_ASSERTION))
        _validate_event(event, self.run_id)
        try:
            with self.lock:
                folder, pending, receipts, quarantine = _layout(self.directory)
                mode_path = folder / 'producer.json'
                if self._producer is None:
                    if mode_path.exists():
                        mode = decoded(read(mode_path, 128))
                        if type(mode) is not dict or set(mode) != {'producer'} or mode['producer'] not in ('automatic', 'explicit'):
                            raise ValueError('invalid_usage_producer')
                        self._producer = mode['producer']
                    else:
                        _atomic_publish(mode_path, {'producer': producer})
                        self._producer = producer
                if self._producer != producer:
                    self.errors += 1
                    return None  # Never add manual engine deltas to automatic counts.
                key = digest(encoded([self.source, observation_id]))
                path = pending / (key + '.json')
                for existing in (path, _identity_path(receipts, key), _identity_path(quarantine, key)):
                    try:
                        old = _validate_event(decoded(read(existing, RECORD_CAP)), self.run_id)
                    except FileNotFoundError:
                        continue
                    except (OSError, ValueError, TypeError, KeyError, UnicodeError, Refusal):
                        self.errors += 1
                        return None  # Retain the damaged identity receipt for diagnosis.
                    if old['counters'] != counters or old['source'] != self.source:
                        raise ValueError('usage_observation_conflict')
                    if existing.parent.parent == quarantine:
                        self.errors += 1
                        return None
                    return old['event_id']
                if self._pending_count is None or self._pending_count >= MAX_RECORDS:
                    self._pending_count = sum(1 for _ in pending.glob('*.json'))
                if self._pending_count >= MAX_RECORDS:
                    raise OSError('usage_spool_full')
                _atomic_publish(path, event)
                self._pending_count += 1
                self._producer = producer
                self.records += 1
        except OSError:
            self.errors += 1
            return None
        if self.observe is not None:
            try:
                self.observe(counters)
            except Exception:
                self.errors += 1
        if self.notify is not None:
            self.notify()
        return event['event_id']


def _quarantine(path, folder, reason):
    destination = _identity_path(folder, path.stem)
    os.replace(path, destination)
    sync_dir(destination.parent)
    sync_dir(path.parent)
    # Closed diagnostics only; never backend exception text or event content.
    reason_path = destination.with_suffix('.reason')
    if not reason_path.exists():
        _atomic_publish(reason_path, {'reason': reason})


def flush_usage(directory, client, *, max_records=DEFAULT_USAGE_BATCH, deadline=None):
    """Replay a bounded pass; bad records are retained separately without blocking good ones."""
    if not export_consent():
        return 0
    if type(max_records) is not int or not 1 <= max_records <= MAX_RECORDS:
        raise ValueError('invalid_usage_budget')
    directory = checked_dir(directory)
    folder = directory / 'usage'
    if not folder.exists():
        return 0
    folder, pending_dir, receipts, quarantine = _layout(directory)
    from . import _spool
    from ._transport import TransportError
    run_id, pins = _spool.upload_metadata(directory)
    if (pins is None or pins.get('endpoint_origin') != client.origin
            or pins.get('org_id') != client.org):
        raise ValueError('usage_destination_mismatch')
    registration = read(directory / 'registration.json', 4096)
    metadata = decoded(registration)
    if (type(metadata) is not dict or type(metadata.get('consent_categories')) is not list
            or not {'lifecycle', 'accounting'} <= set(metadata['consent_categories'])):
        return 0
    sent = 0
    deadline = min(deadline, time.monotonic() + 5.0) if deadline is not None else time.monotonic() + 5.0
    with upload_lock(folder):
        pending = sorted(pending_dir.glob('*.json'))[:max_records]
        registered = False
        for path in pending:
            if not export_consent() or time.monotonic() >= deadline:
                break
            try:
                event = _validate_event(decoded(read(path, RECORD_CAP)), run_id)
                if event['emitter_id'] != metadata.get('emitter_id'):
                    raise ValueError('usage_emitter_mismatch')
            except (OSError, ValueError, TypeError, KeyError, UnicodeError, Refusal):
                _quarantine(path, quarantine, 'invalid_local_record')
                continue
            if not registered:
                if not export_consent():
                    break
                client.register(run_id, registration, from_drain=True,
                                timeout_s=max(0.001, deadline - time.monotonic()))
                registered = True
            if not export_consent() or time.monotonic() >= deadline:
                break
            try:
                acknowledgement = client.upload_usage(run_id, event, timeout_s=max(0.001, deadline - time.monotonic()))
            except TransportError as error:
                if error.status in (400, 409, 413, 422):
                    _quarantine(path, quarantine, 'server_rejected_record')
                    continue
                raise
            if (type(acknowledgement) is not dict or acknowledgement.get('event_id') != event['event_id']
                    or acknowledgement.get('result') not in ('accepted', 'duplicate')):
                raise ValueError('invalid_usage_ack')
            destination = _identity_path(receipts, path.stem)
            os.replace(path, destination)
            sync_dir(destination.parent)
            sync_dir(path.parent)
            sent += 1
    return sent


def pending_usage_records(directory):
    """Count pending artifacts, including worker buffers, not inference requests."""
    directory = checked_dir(directory)
    count = sum(1 for folder in (directory / 'usage' / 'pending', directory / 'owner-usage' / 'pending')
                if folder.exists() for _ in checked_dir(folder).glob('*.json'))
    owner = directory / 'owner-usage'
    if owner.exists():
        count += sum(1 for _ in checked_dir(owner).glob('worker-*.live'))
    return count


def quarantined_usage_records(directory):
    """Count held records and diagnostic markers; this is not a lost-token estimate."""
    directory = checked_dir(directory)
    folder = directory / 'usage' / 'quarantine'
    count = 0
    if folder.exists():
        count += sum(1 for shard in checked_dir(folder).iterdir() if shard.is_dir()
                     for _ in checked_dir(shard).glob('*.json'))
    owner = directory / 'owner-usage'
    if owner.exists():
        checked_dir(owner)
        count += sum(1 for pattern in ('error-*.json', 'loss-*.json') for _ in owner.glob(pattern))
        if (owner / 'quarantine').exists():
            count += sum(1 for _ in checked_dir(owner / 'quarantine').glob('*.json'))
    return count


class UsageReporter:
    """Independent event-driven sender; its failures never change GPU reporting."""
    def __init__(self, directory, client):
        self.directory, self.client = directory, client
        self.pid = os.getpid()
        self.wake = threading.Event()
        self.stop = threading.Event()
        self.thread = None
        self.lock = threading.Lock()
        self.errors = 0

    def notify(self):
        if self.pid != os.getpid() or self.stop.is_set():
            return
        with self.lock:
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name='akavion-usage-uploader', daemon=True)
                try:
                    self.thread.start()
                except RuntimeError:
                    self.thread = None
                    self.errors += 1
                    return  # The queued record remains durable for replay.
        self.wake.set()

    def _run(self):
        pause = 0.25
        while not self.stop.is_set():
            self.wake.wait(timeout=30)
            self.wake.clear()
            if self.stop.is_set():
                return
            try:
                if not self.client.ready_to_upload():
                    if self.stop.wait(1.0):
                        return
                    self.wake.set()
                    continue
                before = pending_usage_records(self.directory)
                sent = flush_usage(self.directory, self.client)
                pause = 0.25
                remaining = pending_usage_records(self.directory)
                if remaining and (sent or remaining < before):
                    self.wake.set()
            except Exception as error:
                from ._transport import TransportError
                self.errors += 1
                retry_after = (error.retry_after or 0) if isinstance(error, TransportError) else 0
                # New generations cannot bypass transport backoff. Stop remains
                # interruptible while the independent usage worker is delayed.
                if self.stop.wait(max(pause, retry_after)):
                    return
                pause = min(60.0, pause * 2)
                self.wake.set()

    def close(self, deadline):
        self.stop.set()
        self.wake.set()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=max(0.0, deadline - time.monotonic()))


def observed_log_counters(values):
    """Only explicitly labelled *delta* counters are accepted from framework logs.

    Means/lengths/cumulative trainer visits do not measure inference consumption.
    Engine integrations may populate usage/* with their own measured deltas.
    """
    if type(values) is not dict:
        return {}
    result = {name: (int(value) if isinstance(value, numbers.Integral) and not isinstance(value, bool) else value)
              for name in COUNTERS if 'usage/' + name in values
              for value in (values['usage/' + name],)}
    return validated_counters(result) if result else {}


def observed_trainer_class(base, owner):
    """Observe the pinned generation result below schedule wrappers, without mutation.

    The class is assembled before construction/startup bindings. Schedule checks
    still name the original pinned source class; no admitted method is replaced.
    """
    owner_ref = weakref.ref(owner)

    class UsageObservedTrainer(base):
        _akavion_usage_generation = 0
        _akavion_engine_usage = False

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Install while assembling the trainer, before static admission
            # captures its execution bindings. Only this owned engine changes.
            if (getattr(self, 'use_vllm', None) is True
                    and getattr(self, 'vllm_mode', None) == 'colocate'
                    and getattr(self, '_is_vlm', None) is False):
                try:
                    engine = self.vllm_generation.llm
                    original = engine.generate
                    trainer_ref = weakref.ref(self)

                    def generate(*generation_args, **generation_kwargs):
                        result = original(*generation_args, **generation_kwargs)
                        trainer, active_owner = trainer_ref(), owner_ref()
                        monitor = (getattr(active_owner, 'monitor', None)
                                   or getattr(active_owner, 'telemetry', None))
                        if (trainer is not None and active_owner is not None
                                and active_owner.trainer is trainer and monitor is not None
                                and monitor.usage is not None
                                and not getattr(monitor.usage, 'explicit_only', False)):
                            try:
                                from ._generation_usage import vllm_generation_counters
                                counters = vllm_generation_counters(result)
                                if counters:
                                    identity = f'vllm-generation:{trainer._akavion_usage_generation}'
                                    trainer._akavion_usage_generation += 1
                                    monitor.record_usage(counters, observation_id=identity,
                                                         producer='automatic')
                            except Exception:
                                monitor.errors += 1
                        return result

                    engine.generate = generate
                    self._akavion_engine_usage = True
                except Exception:
                    # The existing mask observer remains available; optional
                    # observation must not prevent trainer construction.
                    self._akavion_engine_usage = False

        def _generate_and_score_completions(self, *args, **kwargs):
            output = super()._generate_and_score_completions(*args, **kwargs)
            owner = owner_ref()
            if owner is None:
                return output
            monitor = getattr(owner, 'monitor', None) or getattr(owner, 'telemetry', None)
            if (monitor is not None and monitor.usage is not None and owner.trainer is self
                    and not self._akavion_engine_usage
                    and not getattr(monitor.usage, 'explicit_only', False)
                    and getattr(self.args, 'mask_truncated_completions', None) is False
                    and getattr(self, 'mask_truncated_completions', None) is False
                    and getattr(self, 'rollout_func', None) is None
                    and getattr(self, '_is_vlm', None) is False
                    and (getattr(self, 'use_vllm', False) is False
                         or getattr(self, 'vllm_mode', None) == 'colocate')):
                try:
                    from ._generation_usage import trl_generation_counters
                    counters = trl_generation_counters(output, unmodified_generation_masks=True)
                    if counters:
                        observation = f'trl-generation:{self._akavion_usage_generation}'
                        self._akavion_usage_generation += 1
                        monitor.record_usage(counters, observation_id=observation, producer='automatic')
                except Exception:
                    monitor.errors += 1
            return output

    return UsageObservedTrainer
