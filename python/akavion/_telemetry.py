"""Cadenced monitoring and replay of consented, native-sealed segments."""
from contextlib import contextmanager, suppress
import math
import os
from pathlib import Path
import random
import re
import select
import threading
import time
import sys
from typing import NamedTuple
from uuid import uuid4

from akavion_runtime import native
from akavion_runtime.status import Refusal, invalid
from ._files import checked_dir, decoded, digest, encoded, read, replace_write, sync_dir, upload_lock, write
from ._transport import EVENTS_SECONDS, HEALTH_SECONDS, REGISTER_SECONDS, TransportError, uuid4 as checked_uuid
from . import _spool

CONSENT = 'akavion.telemetry-consent.v1'
METRICS = {'loss', 'grad_norm', 'learning_rate', 'reward_mean', 'reward_std', 'kl', 'entropy',
           'clip_ratio', 'completion_length_mean', 'advantage_std'}
METRIC_ID = re.compile(r'[a-z][a-z0-9_.]{0,63}\Z')
SEGMENT = re.compile(r'seg-[0-9]{20}\.jsonl\Z')
QUARANTINED = re.compile(r'([0-9a-f-]{36})-(seg-[0-9]{20}\.jsonl)(?:\.[0-9a-f]{12})?\Z')
BATCH_PREFIX = b'{"schema":"akavion.run-event-batch.v1","records":['
BATCH_CAP = 256 << 10
DEFAULT_BATCHES = 16
MAX_BATCH_REQUESTS = 10_000
SEGMENT_CAP = 4097
MAX_REQUEUE = 10_000
FINALIZE_SECONDS = 5.0
CUSTOMER_LOCK_SECONDS = 2.0
POLL_SLICE = 0.25
MAX_DROP_COUNT = (1 << 64) - 1
HEALTH_NAME = 'outbox-health.json'
HEALTH_CAP = 2048
HEALTH_ACKED = '.health-acked'
HEALTH_REJECTED = '.health-rejected'
HEALTH_REJECTION = re.compile(rb'([0-9a-f]{64}) (?:400|413|422)\Z')
REJECTIONS = frozenset({
    'run_id_mismatch', 'coordinator_mismatch', 'registration_mismatch', 'consent_required',
    'undeclared_metric', 'undeclared_eval', 'rank_out_of_range', 'entrypoint_only',
    'strategy_mismatch', 'timestamp_range', 'monotonic_order', 'invalid_artifact',
})


def quarantine_reason(reason):
    return reason in ('invalid_local_record', 'server_rejected_record', 'record_too_large_for_route',
                      'conflict') or reason.startswith('rejected:') and reason[9:] in REJECTIONS


def consent(path=None):
    from ._telemetry_config import categories
    return categories(path)


def clock():
    return time.time_ns(), time.monotonic_ns()


def _poll_append(ticket, deadline, collect):
    # Keep the ticket alive through collection. The descriptor is borrowed.
    poller = select.poll()
    poller.register(ticket.fileno(), select.POLLIN | select.POLLHUP)
    ready = False
    while True:
        delay = POLL_SLICE if deadline is None else min(POLL_SLICE, max(0, deadline - time.monotonic()))
        if ready:
            # A readable socket with a pending result would wake every poll.
            time.sleep(delay)
        else:
            ready = bool(poller.poll(math.ceil(delay * 1000)))
        # A forked process can still hold the peer. Check even on poll timeout.
        result = collect()
        if result is not None or deadline is not None and time.monotonic() >= deadline:
            return result


def metric_values(mapping, declared=()):
    result = []
    for key, value in mapping.items():
        if key not in METRICS and key not in declared or type(value) not in (int, float):
            continue
        try:
            number = float(value)
        except OverflowError:
            continue
        if math.isfinite(number):
            encoded_value = number
        else:
            encoded_value = {'nonfinite': 'nan' if math.isnan(number) else 'inf' if number > 0 else '-inf'}
        result.append(dict(id=key, value=encoded_value))
        if len(result) == 32:
            break
    return result


def validate_ids(items):
    if (len(items) > 32 or len(set(items)) != len(items)
            or not all(isinstance(item, str) and METRIC_ID.fullmatch(item) for item in items)):
        raise ValueError('invalid_metric_id')
    return tuple(items)


def _meta(directory):
    run_id, pins = _spool.upload_metadata(directory)
    registration = read(directory / 'registration.json', 4096)
    # The registration was written by the native-validated producer. Recheck before export.
    native.module().check_registration(registration)
    return run_id, pins, registration


def _segments(directory):
    base = directory / 'outbox'
    try:
        checked_dir(base)
    except FileNotFoundError:
        return
    for emitter in sorted(base.iterdir()):
        checked_uuid(emitter.name)
        checked_dir(emitter)
        for path in sorted(emitter.iterdir()):
            if SEGMENT.fullmatch(path.name):
                yield path


def _reason_path(path):
    return path.with_name(path.name + '.reason')


def _read_reason(path):
    try:
        reason = read(_reason_path(path), 64).decode('ascii')
    except FileNotFoundError:
        return None  # A legacy quarantine entry may have no reason file.
    except (OSError, Refusal, UnicodeError):
        return ''
    return reason if quarantine_reason(reason) else ''


def _reject_segment(directory, path, data, reason):
    quarantine = directory / 'quarantine'
    try:
        quarantine.mkdir(mode=0o700)
    except FileExistsError:
        pass
    else:
        sync_dir(directory)
    checked_dir(quarantine)
    name = path.parent.name + '-' + path.name
    for candidate in (name, f'{name}.{digest(data)[:12]}'):
        target = quarantine / candidate
        previous_reason = _read_reason(target)
        if previous_reason == '':
            continue
        try:
            if read(target, SEGMENT_CAP) != data:
                continue
        except FileNotFoundError:
            if previous_reason not in (None, reason):
                continue
            try:
                os.link(path, target, follow_symlinks=False)
            except FileExistsError:
                continue
        except (OSError, Refusal):
            continue
        if previous_reason is None:
            write(_reason_path(target), reason.encode('ascii'), 64)
        sync_dir(quarantine)
        path.unlink()
        sync_dir(path.parent)
        return True
    return False


def _wire(data, registration, run_id, emitter, name):
    if not data.endswith(b'\n') or data.count(b'\n') != 1:
        return None
    try:
        wire = bytes(native.module().check_event(data[:-1], registration, run_id))
        event = decoded(wire)
    except (ValueError, TypeError):
        return None
    if event['emitter_id'] != emitter or f'seg-{event["seq"]:020d}.jsonl' != name:
        return None
    return wire, event['seq'], event['kind']


def _quarantine(directory, counts, path, data, reason):
    try:
        copied = _reject_segment(directory, path, data, reason)
    except (OSError, Refusal):
        copied = False  # Retain this record and continue processing other acknowledgements.
    counts['quarantined' if copied else 'held'] += 1


def _expired(deadline):
    return deadline is not None and time.monotonic() >= deadline


def _submit(client, run_id, batch, directory, counts, budget, deadline):
    from ._telemetry_config import disabled
    if disabled():
        return 0
    if not budget or _expired(deadline):
        return 0
    # With one POST left, attempt a singleton so a repeated short pass can
    # make progress even if every multirecord request is refused.
    if budget == 1:
        batch = batch[:1]
    raw = BATCH_PREFIX + b','.join(wire for _, _, wire, _ in batch) + b']}'
    try:
        reply = (client.events(run_id, raw) if deadline is None else
                 client.events(run_id, raw, timeout_s=max(0.001, min(EVENTS_SECONDS, deadline - time.monotonic()))))
        try:
            response = decoded(reply)
        except (ValueError, RecursionError):
            raise TransportError('invalid_batch_ack') from None
    except TransportError as err:
        if err.status not in (400, 413, 422) or err.code not in ('invalid_event_batch', 'body_too_large'):
            raise
        if len(batch) == 1:
            path, data, _, _ = batch[0]
            reason = 'record_too_large_for_route' if err.status == 413 else 'server_rejected_record'
            _quarantine(directory, counts, path, data, reason)
            return 1
        mid = len(batch) // 2
        left = _submit(client, run_id, batch[:mid], directory, counts, budget - 1, deadline)
        right = _submit(client, run_id, batch[mid:], directory, counts, budget - 1 - left, deadline)
        return 1 + left + right
    results = response.get('results') if isinstance(response, dict) else None
    if not isinstance(results, list) or len(results) != len(batch):
        raise TransportError('invalid_batch_ack')
    # Acknowledge only matching identities; any malformed acknowledgement leaves the
    # full batch available for an idempotent retry.
    checked = []
    for (path, data, _, seq), item in zip(batch, results, strict=True):
        if not isinstance(item, dict) or (item.get('emitter_id'), item.get('seq')) != (path.parent.name, str(seq)):
            raise TransportError('invalid_batch_ack')
        status = item.get('result')
        if status not in ('accepted', 'duplicate', 'conflict', 'rejected'):
            raise TransportError('invalid_batch_ack')
        code = item.get('code')
        reason = ('conflict' if status == 'conflict' else f'rejected:{code}'
                  if isinstance(code, str) and code in REJECTIONS else 'server_rejected_record')
        checked.append((path, data, status, reason))
    for path, data, status, reason in checked:
        if status in ('accepted', 'duplicate'):
            path.unlink(missing_ok=True)
            sync_dir(path.parent)
            counts[status] += 1
        else:
            _quarantine(directory, counts, path, data, reason)
    return 1


def _current_consent(mode):
    try:
        return consent()
    except (OSError, ValueError, TypeError, Refusal):
        if mode in ('live', 'auto'):
            return frozenset()
        raise TransportError('invalid_consent') from None


def _counts():
    return dict(accepted=0, duplicate=0, quarantined=0, held=0, retained=0)


class _HealthCandidate(NamedTuple):
    raw: bytes
    sha: bytes
    emitter_id: str


class _DrainReport(NamedTuple):
    counts: dict
    outcome: str | None
    health: str | None
    visited: bool
    health_transient: bool = False


def _sidecar(directory, name, cap):
    try:
        return read(directory / name, cap)
    except (OSError, Refusal):
        return None


def _health_candidate(directory, origin):
    try:
        raw = read(directory / HEALTH_NAME, HEALTH_CAP)
    except FileNotFoundError:
        return None, None
    except (OSError, Refusal):
        return None, 'invalid'
    try:
        raw = bytes(native.module().check_outbox_health(raw))
        emitter = decoded(raw)['emitter_id']
    except (ValueError, TypeError, KeyError, Refusal, RecursionError):
        return None, 'invalid'
    sha = digest(raw).encode('ascii')
    if _sidecar(directory, HEALTH_ACKED, 64) == sha:
        return None, 'unchanged'
    rejected = HEALTH_REJECTION.fullmatch(_sidecar(directory, HEALTH_REJECTED, 68) or b'')
    if rejected and rejected[1] == sha:
        return None, 'rejected'
    if origin in _spool.health_unsupported_origins:
        return None, 'unsupported'
    return _HealthCandidate(raw, sha, emitter), 'retry'


def _send_health(directory, client, run_id, candidate, deadline=None):
    from ._telemetry_config import disabled
    if disabled():
        return 'held', False
    try:
        raw = (client.health(run_id, candidate.raw) if deadline is None else
               client.health(run_id, candidate.raw, timeout_s=max(0.001, min(HEALTH_SECONDS, deadline - time.monotonic()))))
    except TransportError as err:
        if err.credential_blocked or err.status == 429 or err.retry_after is not None:
            raise
        if err.status in (400, 413, 422):
            with suppress(OSError, Refusal):
                replace_write(directory, HEALTH_REJECTED, candidate.sha + b' ' + str(err.status).encode('ascii'), 68)
            return 'rejected', False
        if err.status == 405 or (err.status == 404 and err.code not in ('emitter_not_seen', 'run_not_registered')):
            _spool.health_unsupported_origins.add(client.origin)
            return 'unsupported', False
        transient = (err.code in ('request_deadline', 'transport_busy', 'telemetry_transport_failure')
                     or err.status is not None and 500 <= err.status < 600)
        return 'retry', transient
    try:
        reply = decoded(raw)
    except (ValueError, TypeError, RecursionError):
        return 'retry', False
    if not isinstance(reply, dict) or reply.get('status') not in ('reported_partial', 'reported_through_close'):
        return 'retry', False
    # The producer can replace the snapshot while this request is in flight.
    with suppress(OSError, Refusal):
        replace_write(directory, HEALTH_ACKED, candidate.sha, 64)
    return 'sent', False


def _drain(directory, client, max_batches, mode, deadline=None, *, before_request=None, health_skip=False):
    if type(max_batches) is not int or not 1 <= max_batches <= MAX_BATCH_REQUESTS:
        raise ValueError('invalid_batch_budget')
    directory = checked_dir(directory)
    counts = _counts()
    with upload_lock(directory):
        current = _current_consent(mode)
        segments = list(_segments(directory))
        candidate, health_status = _health_candidate(directory, client.origin)
        if not segments and candidate is None:
            return _DrainReport(counts, None, health_status, False)
        run_id, pins, registration = _meta(directory)
        if mode in ('all', 'auto') and directory.name != run_id:
            raise ValueError('outbox_metadata_invalid')
        metadata = decoded(registration)
        if candidate is not None and candidate.emitter_id != metadata['emitter_id']:
            candidate, health_status = None, 'invalid'
        held, warning = _spool.destination_gate(pins, client, mode)
        if not held:
            effective, held = _spool.consent_gate(metadata, current)
        if held:
            counts['held'] = len(segments)
            return _DrainReport(counts, held, 'held' if candidate is not None else health_status, True)
        registered = False
        refused = False
        consent_held = False
        if candidate is not None and 'lifecycle' not in effective:
            candidate, health_status = None, 'held'
            consent_held = True

        def register():
            nonlocal registered, refused
            from ._telemetry_config import disabled
            if disabled():
                return False
            if _expired(deadline):
                return False
            if not registered:
                try:
                    if before_request is not None:
                        before_request()
                    options = {} if deadline is None else dict(timeout_s=max(0.001, min(REGISTER_SECONDS, deadline - time.monotonic())))
                    client.register(run_id, registration, from_drain=True, **options)
                except TransportError as err:
                    if (mode in ('all', 'auto') and (err.status, err.code) in (
                            (409, 'run_conflict'), (422, 'invalid_request'),
                            (413, 'body_too_large'))):
                        refused = True
                        return False
                    raise
                registered = True
            return True

        def send(batch):
            return _submit(client, run_id, batch, directory, counts, max_batches, deadline) if register() else 0

        batch, size = [], len(BATCH_PREFIX) + 2
        for path in segments:
            if _expired(deadline):
                break
            try:
                data = read(path, SEGMENT_CAP)
            except (OSError, Refusal):
                counts['held'] += 1
                continue
            validated = _wire(data, registration, run_id, path.parent.name, path.name)
            if validated is None:
                _quarantine(directory, counts, path, data, 'invalid_local_record')
                continue
            wire, seq, kind = validated
            if native.module().event_category(kind) not in effective:
                counts['held'] += 1
                consent_held = True
                continue
            if batch and (len(batch) == 500 or size + len(wire) + 1 > BATCH_CAP):
                max_batches -= send(batch)
                if refused or not max_batches:
                    break
                batch, size = [], len(BATCH_PREFIX) + 2
            batch.append((path, data, wire, seq))
            size += len(wire) + 1
        if batch and max_batches and not refused:
            send(batch)
        health_transient = False
        if candidate is not None and not health_skip and not refused and register() and not _expired(deadline):
            health_status, health_transient = _send_health(directory, client, run_id, candidate, deadline)
        counts['retained'] = len(segments) - sum(counts.values())
        if registered and warning:
            print(f'outbox_warning {warning}', file=sys.stderr)
        outcome = 'refused' if refused else 'sent' if registered else 'held_consent_withdrawn' if consent_held else None
        return _DrainReport(counts, outcome, health_status, True, health_transient)


def _replay_usage(directory, client, *, max_records, deadline=None):
    try:
        from ._owner_usage import recover_pending
        recover_pending(directory, client, limit=max_records)
        from ._token_usage import flush_usage
        return flush_usage(directory, client, max_records=max_records, deadline=deadline)
    except Exception:
        # Token export cannot alter native acknowledgements, GPU backoff, or
        # aggregation of a completed native drain. Retained files permit replay.
        return 0


def _flush_report(directory, client, *, max_batches=DEFAULT_BATCHES, mode='explicit', deadline=None):
    report = _drain(directory, client, max_batches, mode, deadline)
    if mode != 'live' and report.outcome in (None, 'sent'):
        _replay_usage(directory, client, max_records=max_batches, deadline=deadline)
    if mode == 'explicit' and report.outcome and report.outcome.startswith('held_'):
        print(f'outbox_held {report.outcome[5:]}', file=sys.stderr)
    return report


def flush(directory, client, *, max_batches=DEFAULT_BATCHES, mode='explicit'):
    return _flush_report(directory, client, max_batches=max_batches, mode=mode).counts


def flush_all(client, *, max_batches=DEFAULT_BATCHES):
    if type(max_batches) is not int or not 1 <= max_batches <= MAX_BATCH_REQUESTS:
        raise ValueError('invalid_batch_budget')
    _current_consent('all')
    deadline = time.monotonic() + _spool.ALL_SECONDS
    candidates, truncated = _spool.scan_runs()
    total = _counts()
    directories = dict.fromkeys(_spool.DIRECTORY_COUNTS, 0)
    health_totals = dict.fromkeys(_spool.HEALTH_COUNTS, 0)
    directories['scan_truncated'] = int(truncated)
    visited = 0
    health_skip = False
    usage_budget = min(max_batches, 64)
    for path in candidates:
        if visited >= _spool.DIR_LIMIT or _expired(deadline):
            directories['scan_truncated'] = 1
            break
        try:
            report = _drain(path, client, max_batches, 'all', deadline, health_skip=health_skip)
            if report.outcome in (None, 'sent') and usage_budget > 0 and not _expired(deadline):
                allocation = min(max_batches, usage_budget)
                usage_budget -= allocation
                _replay_usage(path, client, max_records=allocation, deadline=deadline)
            if report.outcome:
                directories[report.outcome] += 1
            if report.health:
                health_totals[report.health] += 1
            health_skip |= report.health_transient
            visited += int(report.visited)
            for key in total:
                total[key] += report.counts[key]
        except BlockingIOError:
            directories['busy'] += 1
            visited += 1
        except (OSError, ValueError, KeyError, TypeError, Refusal):
            directories['invalid'] += 1
            visited += 1
    return total, directories, health_totals


def requeue(directory, *, reason=None):
    if reason is not None and not quarantine_reason(reason):
        raise ValueError('invalid_quarantine_reason')
    directory = checked_dir(directory)
    with upload_lock(directory):
        try:
            folder = checked_dir(directory / 'quarantine')
        except FileNotFoundError:
            return 0
        run_id, _, registration = _meta(directory)
        base = checked_dir(directory / 'outbox')
        moved = 0
        with os.scandir(folder) as entries:
            candidates = (entry.name for entry in entries if QUARANTINED.fullmatch(entry.name))
            for name in candidates:
                if moved == MAX_REQUEUE:
                    break
                emitter, filename = QUARANTINED.fullmatch(name).groups()
                path = folder / name
                try:
                    checked_uuid(emitter)
                    dest = checked_dir(base / emitter) / filename
                    data = read(path, SEGMENT_CAP)
                except (OSError, ValueError, Refusal):
                    continue
                recorded = _read_reason(path)
                if (recorded == '' or reason is not None and recorded != reason
                        or _wire(data, registration, run_id, emitter, filename) is None):
                    continue
                try:
                    os.link(path, dest, follow_symlinks=False)
                except FileExistsError:
                    continue
                sync_dir(dest.parent)
                path.unlink()
                _reason_path(path).unlink(missing_ok=True)
                sync_dir(folder)
                moved += 1
        return moved


class Telemetry:
    def __init__(self, directory, categories, metric_ids, eval_ids, interval, client=None, *,
                 run_id=None, persistent=False):
        self._pid = os.getpid()
        self.directory, self.categories = directory, frozenset(categories)
        self.metric_ids, self.eval_ids = metric_ids, eval_ids
        self.run_id, self.emitter_id = run_id or str(uuid4()), str(uuid4())
        self.binding = _spool.binding()
        self.spool_sync_pending = persistent
        self.start = clock()
        self.binding_start = None
        self.native = native.module()
        self.outbox = None
        self.registration_bytes = None
        self.usage = None
        self.otel = None
        self.usage_reporter = None
        self.counters = self.native.Counters()
        self.phase = 'setup'
        self.counters.phase('setup', self.start[1])
        self.metrics = []
        self.reported = 0
        self.interval = interval
        self.client = client.background_upload() if client is not None else None
        self.gpu_secret = os.urandom(32)
        self.lock = threading.RLock()
        self.counter_lock = threading.Lock()
        self._control_lock = threading.Lock()
        self.degraded = False
        self._inline_deadline = None
        self._python_drops = {}
        self._python_drops_total = {}
        self._native_drops_snapshot = {}
        self._pending_drop_summary = None
        self.health_write_failures = 0
        self._health_published = None
        self._health_closed = False
        self.ended = threading.Event()
        self.errors = 0
        self.durability_uncertain = 0
        self.reporter = self.uploader = self.finalizer = None
        self.finalized = False

    def _is_writer(self):
        caller = threading.current_thread()
        return caller is self.reporter or caller is self.finalizer

    @contextmanager
    def _locked(self, *, deadline=None):
        if self._pid != os.getpid():
            yield False
            return
        if deadline is None and self._is_writer():
            acquired = self.lock.acquire()
        elif self.degraded:
            acquired = self.lock.acquire(blocking=False)
        else:
            timeout = CUSTOMER_LOCK_SECONDS
            if deadline is not None:
                timeout = min(timeout, max(0, deadline - time.monotonic()))
            acquired = self.lock.acquire(timeout=timeout)
            if not acquired:
                self.degraded = True
        try:
            yield acquired
        finally:
            if acquired:
                self.lock.release()

    def _drop(self, kind):
        if self._pid != os.getpid():
            return
        if kind == 'outbox_drops' or self.native.event_category(kind) not in self.categories:
            return
        with self._control_lock:
            self._python_drops[kind] = min(MAX_DROP_COUNT, self._python_drops.get(kind, 0) + 1)
            self._python_drops_total[kind] = min(MAX_DROP_COUNT, self._python_drops_total.get(kind, 0) + 1)

    def registration(self, *, mode, framework, strategy=None, reason=None, horizon=None,
                     trainer_observed=False, world_size=1):
        if self._pid != os.getpid():
            return None
        with self._locked() as acquired:
            if not acquired or self.finalized:
                raise invalid('monitor_setup_failed')
            if self.registration_bytes is not None:
                return self.registration_bytes
            body = dict(mode=mode, framework=framework,
                        coverage='trainer_observed' if framework == 'trl_grpo' or trainer_observed else 'entrypoint_only',
                        sdk_version='0.8.0', adapter_version='0.8.0' if framework == 'trl_grpo' or trainer_observed else None,
                        runtime_version='0.8.0', strategy=strategy, authorization_id=None, fallback_reason=reason,
                        horizon_steps=horizon, role='coordinator', world_size=world_size, heartbeat_interval_s=self.interval,
                        consent_version=CONSENT, consent_categories=sorted(self.categories),
                        declared_metric_ids=list(self.metric_ids) if {'metrics', 'evals'} & self.categories else [],
                        declared_eval_ids=list(self.eval_ids) if 'evals' in self.categories else [])
            raw = bytes(self.native.check_registration(encoded(dict(emitter_id=self.emitter_id, **body))))
            from .telemetry import Run
            # Unsigned local adapters own their in-memory analytics separately.
            # Empty-category hosted/generic registrations must not start a sender
            # that has no admitted event stream.
            self.otel = Run(framework, world_size=world_size) if self.categories - {'planning'} else None
            if self.categories - {'planning'}:
                write(self.directory / 'registration.json', raw, 4096)
                write(self.directory / 'upload-run.json', dict(run_id=self.run_id, binding=self.binding), 512)
                self.outbox = self.native.Outbox(str(self.directory), self.run_id, raw)
                self.emit('run_started', body)
                self.emit('emitter_started', dict(role='coordinator', rank=0,
                                                 worker_kind='trainer' if framework == 'trl_grpo' or trainer_observed else 'other'))
            self.registration_bytes = raw
            try:
                self._configure_usage(framework)
            except Exception:
                self.errors += 1
            return raw

    def _configure_usage(self, framework):
        from ._token_usage import SOURCES, UsageSpool, UsageReporter, export_consent
        from ._usage import is_non_coordinator_rank
        from ._telemetry_config import dashboard_configured
        if (dashboard_configured() and self.client is not None and self.outbox is not None and {'lifecycle', 'accounting'} <= self.categories
                and export_consent() and not is_non_coordinator_rank()):
            source = framework if framework in SOURCES else 'inference'
            if self.client is not None:
                self.usage_reporter = UsageReporter(self.directory, self.client.usage_upload())
            self.usage = UsageSpool(self.directory, self.run_id, source, self.emitter_id,
                                   notify=self.usage_reporter.notify if self.usage_reporter else None,
                                   observe=self.otel.usage if self.otel is not None else None)

    def record_usage(self, counters, *, observation_id, producer='explicit', observed_at_unix_ms=None):
        if self._pid != os.getpid() or self.finalized or self.usage is None:
            return None
        try:
            before = self.usage.errors
            result = self.usage.record(counters, observation_id=observation_id, producer=producer,
                                       observed_at_unix_ms=observed_at_unix_ms)
            self.errors += self.usage.errors - before
            return result
        except Exception:
            self.errors += 1
            return None

    def start_reporter(self):
        if self._pid != os.getpid():
            return
        with self._locked() as acquired:
            if not acquired or self.outbox is None or self.reporter is not None or self.ended.is_set():
                return
            self.reporter = threading.Thread(target=self._report, name='akavion-reporter', daemon=True)
            self.reporter.start()
            if self.client is not None:
                self.uploader = threading.Thread(target=self._upload, name='akavion-uploader', daemon=True)
                self.uploader.start()

    def _report(self):
        while not self.ended.wait(self.interval):
            try:
                self._sync_spool_parents()
                self.tick()
                with self.lock:
                    self._write_health('open')
            except Exception:
                with self.lock:
                    self.errors += 1

    def _upload(self):
        pause = float(self.interval)
        prior = _spool.PriorSpools() if os.environ.get('AKAVION_DRAIN_PRIOR') == '1' else None
        try:
            while True:
                retry_after = 0
                if self.client.ready_to_upload():
                    try:
                        counts = flush(self.directory, self.client, max_batches=4, mode='live')
                        pause = float(self.interval)
                        if (prior is not None and not self.ended.is_set()
                                and not any(counts[key] for key in ('quarantined', 'held', 'retained'))):
                            try:
                                self._drain_prior(prior)
                            except TransportError as err:
                                if err.credential_blocked:
                                    raise
                                retry_after = max(retry_after, err.retry_after or 0)
                                if err.code in ('invalid_batch_ack', 'telemetry_transport_failure'):
                                    self.errors += 1
                            except Exception:
                                self.errors += 1
                    except TransportError as err:
                        if err.code in ('invalid_batch_ack', 'telemetry_transport_failure'):
                            self.errors += 1
                        pause = float(self.interval) if err.credential_blocked else min(900.0, pause * 2)
                        retry_after = err.retry_after or 0
                    except Exception:
                        self.errors += 1
                        pause = min(900.0, pause * 2)
                if self.ended.wait(max(retry_after, pause * random.SystemRandom().uniform(0.8, 1))):
                    return
        finally:
            if prior is not None:
                prior.close()

    def _drain_prior(self, prior):
        for candidate in prior.candidates():
            if self.ended.is_set():
                return
            attempted = False

            def mark_requested():
                nonlocal attempted
                attempted = True

            try:
                if candidate == self.directory or candidate.samefile(self.directory):
                    continue
                outcome = _drain(candidate, self.client, 1, 'auto', before_request=mark_requested).outcome
            except (OSError, ValueError, KeyError, TypeError, Refusal):
                if attempted:
                    self.errors += 1
                    return
                continue
            if outcome in ('sent', 'refused'):
                return

    def _sync_spool_parents(self):
        with self._locked() as acquired:
            if not acquired or not self.spool_sync_pending:
                return
            self.spool_sync_pending = False
        try:
            sync_dir(self.directory.parent)
            sync_dir(self.directory.parent.parent)
        except OSError:
            self.errors += 1

    def _settle(self, deadline):
        ticket = self.outbox.pending_ticket()
        if ticket is not None:
            def collect():
                if self.outbox.pending_ticket() is None:
                    return True
                return None

            if _poll_append(ticket, deadline, collect) is None:
                return False
        self._confirm_drop_summary()
        return True

    def emit(self, kind, body):
        if self._pid != os.getpid() or self.native.event_category(kind) not in consent():
            return None
        with self._locked() as acquired:
            if not acquired:
                self._drop(kind)
                return None
            if self.finalized or self.outbox is None or not self.outbox.allows_kind(kind):
                return None
            writer = self._is_writer()
            deadline = None if writer else time.monotonic() + (0 if self.degraded else CUSTOMER_LOCK_SECONDS)
            inline = self._inline_deadline
            if inline is not None:
                deadline = inline if deadline is None else min(inline, deadline)
            try:
                settled = self._settle(deadline)
            except (OSError, ValueError, TypeError):
                self.errors += 1
                settled = False
            if not settled or (inline is not None and time.monotonic() >= inline):
                self._drop(kind)
                if not writer:
                    self.degraded = True
                return None
            included = None
            if kind == 'outbox_drops' and body is None:
                counts, included = self._drop_summary()
                if not counts:
                    return None
                body = dict(counts=counts)
            seq = self.outbox.next_seq()
            try:
                utc, mono = clock()
                item = dict(schema='akavion.run-event.v1', run_id=self.run_id, emitter_id=self.emitter_id,
                            seq=seq, kind=kind, utc_ns=utc, mono_ns=mono,
                            consent_version=CONSENT, body=body)
                ticket = self.outbox.begin_append(encoded(item))
                if included:
                    self._pending_drop_summary = seq, included
                result = _poll_append(ticket, deadline, lambda: self.outbox.finish_append(ticket))
            except (OSError, ValueError, TypeError):
                self.errors += 1
                # A known publication is applied even when cleanup or sync failed.
                if self.outbox.next_seq() != seq:
                    self._confirm_drop_summary()
                    self.durability_uncertain += 1
                    if self.otel is not None:
                        self.otel.event(kind, body, mono_ns=mono)
                    return utc, mono
            else:
                if result is None:
                    self.errors += 1
                    if not writer:
                        self.degraded = True
                else:
                    self._confirm_drop_summary()
                    if result:
                        if self.otel is not None:
                            self.otel.event(kind, body, mono_ns=mono)
                        return utc, mono
            return None

    def tick(self, *, final=False):
        if self._pid != os.getpid():
            return
        with self._locked() as acquired:
            if not acquired or self.finalized:
                return
            with self.counter_lock:
                completed, tokens, samples = self.counters.snapshot()
                phase = self.phase
                phases = self.counters.take_phase_ns(time.monotonic_ns())
            self.emit('heartbeat', dict(completed_steps=completed, phase=phase))
            self.emit('progress', dict(from_step=self.reported, to_step=completed, completed_steps=completed,
                                      samples=samples, tokens=tokens, phase_ns=phases, timing_basis='host_monotonic_async'))
            self.reported = completed
            if self.metrics:
                self.emit('metrics', dict(step=completed, values=self.metrics))
            if not final and self.binding_start is not None and 'accounting' in self.categories:
                self._snapshot_interval(self.binding_start)
            self._report_drops()

    def _snapshot_drops(self):
        native_drops = self.outbox.drops() if self.outbox is not None else {}
        with self._control_lock:
            self._native_drops_snapshot = native_drops

    @property
    def drops_snapshot(self):
        # The customer can read current Python drops without waiting for native
        # I/O or double-counting them in a previously composed snapshot.
        if self._pid != os.getpid():
            return {}
        with self._control_lock:
            pending = self._native_drops_snapshot.copy()
            for kind, count in self._python_drops.items():
                pending[kind] = min(MAX_DROP_COUNT, pending.get(kind, 0) + count)
            return pending

    def _report_drops(self):
        # Build the summary after settling the previous job and its counters.
        self.emit('outbox_drops', None)
        self._snapshot_drops()

    def _drop_summary(self):
        counts = self.outbox.drops()
        with self._control_lock:
            included = {kind: min(MAX_DROP_COUNT - counts.get(kind, 0), count)
                        for kind, count in self._python_drops.items()}
        for kind, count in included.items():
            counts[kind] = counts.get(kind, 0) + count
        return counts, included

    def _confirm_drop_summary(self):
        if self._pending_drop_summary is None:
            return
        seq, included = self._pending_drop_summary
        self._pending_drop_summary = None
        if self.outbox.next_seq() == seq:
            return
        # Later drops of the same kind still belong to the next summary.
        with self._control_lock:
            for kind, count in included.items():
                self._python_drops[kind] -= count
                if not self._python_drops[kind]:
                    del self._python_drops[kind]

    def _compose_health(self, writer):
        health = decoded(bytes(self.outbox.health()))
        with self._control_lock:
            totals = self._python_drops_total.copy()
        for kind, count in totals.items():
            health['dropped'][kind] = min(MAX_DROP_COUNT, health['dropped'].get(kind, 0) + count)
        health.update(writer=writer, health_write_failures=self.health_write_failures)
        return bytes(self.native.check_outbox_health(encoded(health)))

    def _write_health(self, writer):
        # Both callers hold the writer lock. An inline seal never owns the
        # finalizer identity. A failed directory sync can already expose closed.
        owner = self.reporter if writer == 'open' else self.finalizer
        if (threading.current_thread() is not owner or self.outbox is None or 'lifecycle' not in self.categories
                or self._health_closed or self.finalized != (writer == 'closed')):
            return
        try:
            raw = self._compose_health(writer)
            if raw == self._health_published:
                return
            replace_write(self.directory, HEALTH_NAME, raw, HEALTH_CAP)
        except Exception:
            self.health_write_failures = min(MAX_DROP_COUNT, self.health_write_failures + 1)
            self.errors += 1
        else:
            self._health_published = raw
            self._health_closed = writer == 'closed'

    def _snapshot_interval(self, start):
        self.emit('process_interval', dict(start_utc_ns=start[0], start_mono_ns=start[1],
                                          end_utc_ns=None, end_mono_ns=None))

    def set_phase(self, phase):
        if self._pid != os.getpid():
            return
        with self.counter_lock:
            if not self.finalized:
                self.counters.phase(phase, time.monotonic_ns())
                self.phase = phase

    def update(self, step, tokens=None, samples=None):
        if self._pid != os.getpid():
            return
        with self.counter_lock:
            if not self.finalized:
                self.counters.observe(step, tokens, samples)

    def bind_gpus(self, descriptors):
        if self._pid != os.getpid():
            return 0
        if 'accounting' not in self.categories:
            return 0
        gpus = []
        models = {}
        seen_keys = set()
        for item in descriptors or ():
            if not isinstance(item, (tuple, list)) or len(item) != 3:
                continue
            raw_uuid, raw_name, raw_mem = item
            uuid = str(raw_uuid or '').strip()
            if not uuid:
                continue
            try:
                mem_bytes = int(raw_mem)
            except (TypeError, ValueError):
                continue
            if mem_bytes <= 0:
                continue
            key = self.native.gpu_key(self.gpu_secret, uuid)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            model = gpu_model(str(raw_name or 'other'))
            memory_gib = min(1024, max(1, round(mem_bytes / (1 << 30))))
            gpus.append(dict(gpu_key=key, model=model, memory_gib=memory_gib))
            models[model] = models.get(model, 0) + 1
        if not gpus:
            return 0
        with self._locked() as acquired:
            if not acquired:
                self._drop('gpu_binding')
                return 0
            if self.finalized or self.outbox is None:
                return 0
            self.emit('gpu_visibility', dict(models=[dict(model=m, count=c) for m, c in sorted(models.items())]))
            stamp = self.emit('gpu_binding', dict(gpus=gpus))
            if stamp is not None:
                self.binding_start = stamp
                self._snapshot_interval(stamp)
                return len(gpus)
        return 0

    def bind_gpu(self, device):
        if self._pid != os.getpid():
            return
        if 'accounting' not in self.categories or device.type != 'cuda':
            return
        import torch
        properties = torch.cuda.get_device_properties(device)
        uuid = str(getattr(properties, 'uuid', '') or '')
        if not uuid:
            return
        key = self.native.gpu_key(self.gpu_secret, uuid)
        with self._locked() as acquired:
            if not acquired:
                self._drop('gpu_binding')
                return
            if self.finalized or self.outbox is None:
                return
            stamp = self.emit('gpu_binding', dict(gpus=[dict(gpu_key=key, model=gpu_model(properties.name),
                                                    memory_gib=max(1, round(properties.total_memory / (1 << 30))))]))
            if stamp is not None:
                self.binding_start = stamp
                self._snapshot_interval(stamp)

    def visible_gpus(self):
        if self._pid != os.getpid():
            return
        if 'accounting' not in self.categories:
            return
        import sys
        torch = sys.modules.get('torch')
        models = {}
        if torch is not None and torch.cuda.is_initialized():
            for index in range(min(4096, torch.cuda.device_count())):
                model = gpu_model(torch.cuda.get_device_name(index))
                models[model] = models.get(model, 0) + 1
        self.emit('gpu_visibility', dict(models=[dict(model=model, count=count) for model, count in sorted(models.items())]))

    def finish(self, terminal, failure=None, late_register=None):
        if self._pid != os.getpid():
            return
        deadline = time.monotonic() + FINALIZE_SECONDS
        self.ended.set()
        with self._control_lock:
            if self.finalizer is not None or self.finalized:
                return
            finalizer = threading.Thread(target=self._finalize, name='akavion-finalize', daemon=True,
                                         args=(terminal, failure, late_register, deadline))
            self.finalizer = finalizer
        try:
            finalizer.start()
        except RuntimeError:
            self.errors += 1
            with self._control_lock:
                if self.finalizer is finalizer:
                    self.finalizer = None
            # Thread exhaustion must not forfeit a seal when the lock is free.
            # Bound ticket waits even when finalizing on the caller's thread.
            with self._locked(deadline=deadline) as acquired:
                if acquired and time.monotonic() < deadline:
                    self._inline_deadline = deadline
                    try:
                        self._finalize(terminal, failure, late_register, deadline, upload=False)
                    finally:
                        self._inline_deadline = None
            if self.otel is not None:
                self.otel.close(deadline)
            return
        finalizer.join(timeout=max(0.0, deadline - time.monotonic()))
        if self.otel is not None:
            self.otel.wait(deadline)

    def _finalize(self, terminal, failure, late_register, deadline, *, upload=True):
        # The normal daemon waits for an in-flight tick. An inline fallback
        # arrives holding this same reentrant lock after a bounded acquisition.
        with self.lock:
            if self.finalized:
                return
            def seal(kind, body):
                try:
                    self.emit(kind, body)
                except Exception:
                    self.errors += 1

            if late_register is not None and self.registration_bytes is None:
                try:
                    late_register()
                except Exception:
                    self.errors += 1
            if failure is not None:
                seal('failure', dict(failure, phase=self.phase))
            try:
                self.set_phase('teardown')
                self.tick(final=True)
            except Exception:
                self.errors += 1
            try:
                if self.binding_start is not None:
                    start, end = self.binding_start, clock()
                    seal('process_interval', dict(start_utc_ns=start[0], start_mono_ns=start[1],
                                                  end_utc_ns=end[0], end_mono_ns=end[1]))
                    seal('gpu_binding', dict(gpus=[]))
                seal('run_ended', terminal)
                self._snapshot_drops()
            except Exception:
                self.errors += 1
            finally:
                self.finalized = True
            if upload:
                self._write_health('closed')
        if self.otel is not None:
            self.otel.close(deadline, wait=False)
        if upload:
            self._upload_final(deadline)
        elif self.usage_reporter is not None:
            self.usage_reporter.close(deadline)

    def _upload_final(self, deadline=None):
        if deadline is None:
            deadline = time.monotonic() + FINALIZE_SECONDS
        try:
            self._sync_spool_parents()
            if self.client is None or self.outbox is None:
                return
            # The ordinary sender may own the upload lock with an older snapshot.
            if self.uploader is not None and self.uploader is not threading.current_thread():
                self.uploader.join(timeout=max(0.0, deadline - time.monotonic()))
                if self.uploader.is_alive():
                    return
            if self.client.ready_to_upload():
                _flush_report(self.directory, self.client, max_batches=4, mode='live', deadline=deadline)
        except BlockingIOError:
            pass  # Another drainer owns the nonblocking spool lock.
        except TransportError as err:
            if err.code in ('invalid_batch_ack', 'telemetry_transport_failure'):
                self.errors += 1
        except Exception:
            self.errors += 1
        finally:
            if self.usage_reporter is not None:
                self.usage_reporter.close(deadline)
                if time.monotonic() < deadline and not (self.usage_reporter.thread and self.usage_reporter.thread.is_alive()):
                    _replay_usage(self.directory, self.usage_reporter.client, max_records=64, deadline=deadline)


def gpu_model(name):
    name = name.lower().replace('-', '_').replace(' ', '_')
    return {'nvidia_a100_sxm4_40gb': 'a100_sxm4_40gb', 'nvidia_a100_sxm4_80gb': 'a100_sxm4_80gb',
            'nvidia_h100_80gb_hbm3': 'h100_sxm5_80gb', 'nvidia_l4': 'l4'}.get(name, 'other')
