"""Scalar-only node-local inference-owner inbox and Ray startup composition.

No credentials or request/response content enter this inbox. Auto installation
requires an admitted single-node recipe and the same private local filesystem.
"""
from contextlib import contextmanager
import fcntl
from contextvars import ContextVar
from functools import partial
import hashlib
import importlib
import json
import os
from pathlib import Path
import socket
import sqlite3
import stat
import threading
import time
import weakref
from urllib.parse import urlsplit
from uuid import uuid4

from akavion_runtime.status import Refusal

from ._files import checked_dir, decoded, encoded, read, sync_dir, write

MAX_PENDING = 10_000
_LOCK = threading.RLock()
_SEEN = weakref.WeakKeyDictionary()
_INSTALLED = False
_ORIGINAL_JSON = None
_OBSERVED_JSON = None
_PATHS = set()
_DRIVER_PATH = ContextVar('akavion_owner_usage_path', default=None)
_WORKER_PATH = None


def _origin(url):
    parts = urlsplit(str(url))
    if (parts.scheme not in ('http', 'https') or not parts.hostname
            or parts.username is not None or parts.password is not None
            or parts.query or parts.fragment):
        raise ValueError('invalid_engine_origin')
    host = parts.hostname.lower()
    if ':' in host:
        host = '[' + host + ']'
    return f'{parts.scheme}://{host}:{parts.port or (443 if parts.scheme == "https" else 80)}'


def sglang_counters(value):
    """Known SGLang /generate metadata only; unknown counters stay absent."""
    items = value if type(value) is list else [value]
    if not items or any(type(item) is not dict or type(item.get('meta_info')) is not dict for item in items):
        return {}
    result = {'requests': len(items)}
    for target, key in (('input_tokens', 'prompt_tokens'), ('output_tokens', 'completion_tokens'),
                        ('cache_read_tokens', 'cached_tokens')):
        values = [item['meta_info'].get(key) for item in items]
        if all(type(number) is int and 0 <= number < (1 << 53) for number in values):
            result[target] = sum(values)
    if 'input_tokens' in result and 'cache_read_tokens' in result:
        result['prefill_tokens'] = result['input_tokens'] - result['cache_read_tokens']
    from ._token_usage import validated_counters
    return validated_counters(result)


def _publish(path, value, *, cap=4096):
    temporary = path.with_name('.' + str(uuid4()) + '.tmp')
    try:
        write(temporary, value, cap)
        os.link(temporary, path, follow_symlinks=False)
        sync_dir(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def registration_lock(root):
    path = Path(root)/'.registration.lock'
    fd = os.open(path, os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


class OwnerInbox:
    def __init__(self, directory, run_id, source, *, single_node):
        if single_node is not True:
            raise ValueError('owner_usage_requires_single_node')
        from ._token_usage import SOURCES, export_consent
        from ._transport import uuid4 as checked_uuid
        checked_uuid(run_id)
        if source not in SOURCES or not export_consent():
            raise ValueError('owner_usage_not_consented')
        self.directory = checked_dir(directory) / 'owner-usage'
        self.directory.mkdir(mode=0o700, exist_ok=True)
        checked_dir(self.directory)
        self.pending = self.directory / 'pending'
        self.receipts = self.directory / 'receipts'
        for path in (self.pending, self.receipts):
            path.mkdir(mode=0o700, exist_ok=True)
            checked_dir(path)
        self.descriptor = self.directory / 'config.json'
        self.base = dict(schema='akavion.owner-usage.v1', run_id=run_id, source=source,
                         hostname=socket.gethostname(), uid=os.geteuid(), origins=[], active=True,
                         owner_scope=str(uuid4()))
        _publish(self.descriptor, self.base)
        self.errors = 0
        self.closed = False

    def bind_origins(self, origins):
        if self.closed:
            return
        normalized = sorted({_origin(origin) for origin in origins})
        if not normalized or len(normalized) > 64:
            raise ValueError('invalid_engine_origins')
        value = dict(self.base, origins=normalized)
        temporary = self.directory / ('.config-' + str(uuid4()))
        try:
            write(temporary, value, 4096)
            os.replace(temporary, self.descriptor)
            sync_dir(self.directory)
        finally:
            temporary.unlink(missing_ok=True)

    def close(self):
        global _WORKER_PATH
        if self.closed:
            return
        from ._usage_aggregate import flush_local
        with registration_lock(self.directory):
            temporary = self.directory/('.closing-'+str(uuid4()))
            write(temporary, dict(self.base, active=True, closing=True), 4096)
            os.replace(temporary,self.descriptor)
            sync_dir(self.directory)
        if not flush_local(self.descriptor): self.errors += 1
        end = time.monotonic()+5
        while list(self.directory.glob('worker-*.live')):
            self._reap_dead_workers()
            if time.monotonic() >= end:
                self.errors += 1
                break
            time.sleep(.02)
        value = dict(self.base, active=False)
        temporary = self.directory / ('.closed-' + str(uuid4()))
        try:
            write(temporary, value, 4096)
            os.replace(temporary, self.descriptor)
            sync_dir(self.directory)
        finally:
            temporary.unlink(missing_ok=True)
        with _LOCK:
            _PATHS.discard(str(self.descriptor))
            if _WORKER_PATH == str(self.descriptor):
                _WORKER_PATH = None
            _restore_if_unused()
        self.closed = True

    def _reap_dead_workers(self):
        """Convert proven death or invalid local registration to diagnostics."""
        if self.base.get('hostname') != socket.gethostname() or self.base.get('uid') != os.geteuid():
            return
        for path in self.directory.glob('worker-*.live'):
            invalid = False
            try:
                value = decoded(read(path,4096))
                pid = value.get('pid')
                if type(pid) is not int or not 0 < pid <= (1<<31)-1:
                    invalid = True
                else:
                    try:
                        os.kill(pid,0)
                        continue
                    except PermissionError:
                        continue
                    except ProcessLookupError:
                        pass
            except FileNotFoundError:
                continue
            except (ValueError,Refusal,OSError,AttributeError):
                invalid = True
            try:
                marker = self.directory/('error-crashed-'+path.stem+'.json')
                try:
                    _publish(marker, {'error':'invalid_worker_registration' if invalid else 'worker_exited_with_unsealed_window'})
                except FileExistsError:
                    pass  # Another drainer published the same diagnostic.
                if invalid:
                    quarantine = self.directory/'quarantine'
                    quarantine.mkdir(mode=0o700,exist_ok=True)
                    checked_dir(quarantine)
                    try: os.replace(path,quarantine/(path.name+'.json'))
                    except FileNotFoundError: pass
                    sync_dir(quarantine)
                else:
                    path.unlink(missing_ok=True)
                sync_dir(self.directory)
            except OSError:
                # Preserve the live marker when diagnostics cannot be made
                # durable. close remains bounded and strict replay stays held.
                self.errors += 1

    def drain(self, accept, *, limit=MAX_PENDING):
        """Coalesce sealed files into immutable, crash-replayable counter groups.

        Only one file's items are materialized at a time. SQLite stores group
        membership and provider claims in the same preparation transaction.
        Competing drainers serialize; a five-second SQLite busy timeout leaves
        immutable files/groups intact for retry rather than bypassing custody.
        """
        from ._token_usage import validated_counters, MAX_COUNTER
        from ._usage_aggregate import flush_local
        flush_local(self.directory/'config.json')
        self._reap_dead_workers()
        quarantine = self.directory/'quarantine'
        quarantine.mkdir(mode=0o700, exist_ok=True)
        checked_dir(quarantine)
        observed = getattr(self,'_observed_markers',set())
        for pattern in ('error-*.json','loss-*.json'):
            for marker in self.directory.glob(pattern):
                if marker.name not in observed:
                    self.errors += 1
                    observed.add(marker.name)
        self._observed_markers = observed
        dbpath = self.directory/'identities.sqlite3'
        with registration_lock(self.directory):
            # SQLite's default creation permissions depend on the caller's
            # umask. Validate while holding the same setup lock as competing
            # drainers, then create the database privately before SQLite opens
            # it. No drainer can observe a transient create-then-chmod window.
            for suffix in ('', '-wal', '-shm'):
                candidate = Path(str(dbpath) + suffix)
                try:
                    info = candidate.lstat()
                except FileNotFoundError:
                    # A last SQLite connection may unlink WAL/SHM at close.
                    # Their absence is benign; actual links or unsafe files
                    # must still be refused, without following their targets.
                    continue
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                        or info.st_mode & 0o077):
                    raise ValueError('invalid_owner_ledger')
            try:
                descriptor = os.open(dbpath, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            except FileExistsError:
                pass
            else:
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
                sync_dir(self.directory)
            connection = sqlite3.connect(dbpath, timeout=5)
            try:
                connection.execute('PRAGMA journal_mode=WAL')
                connection.execute('PRAGMA synchronous=FULL')
                connection.execute('CREATE TABLE IF NOT EXISTS seen (identity TEXT PRIMARY KEY)')
                connection.execute('CREATE TABLE IF NOT EXISTS prepared (name TEXT PRIMARY KEY, payload TEXT NOT NULL)')
                connection.execute('CREATE TABLE IF NOT EXISTS aggregate_groups (id TEXT PRIMARY KEY,payload TEXT NOT NULL,state TEXT NOT NULL)')
                connection.execute('CREATE TABLE IF NOT EXISTS aggregate_members (name TEXT PRIMARY KEY,group_id TEXT NOT NULL)')
                connection.commit()
            except BaseException:
                connection.close()
                raise
        try:
            # One atomic preparation pass. Memory consists of coverage-group
            # totals and at most one bounded file, never all member records.
            connection.execute('BEGIN IMMEDIATE')
            groups = {}
            coverage_groups = {}
            for path in sorted(self.pending.glob('*.json'))[:limit]:
                if connection.execute('SELECT 1 FROM aggregate_members WHERE name=?',(path.name,)).fetchone(): continue
                connection.execute('SAVEPOINT owner_file')
                try:
                    old = connection.execute('SELECT payload FROM prepared WHERE name=?',(path.name,)).fetchone()
                    if old:
                        # Existing preparations may already have reached the
                        # usage spool. Preserve their exact observation ID.
                        payload = json.loads(old[0])
                        gid = 'legacy:'+path.name
                    else:
                        value = decoded(read(path,1<<20))
                        if value.get('run_id') != self.base['run_id'] or value.get('source') != self.base['source']:
                            raise ValueError('invalid_owner_observation')
                        batched = value.get('schema') == 'akavion.owner-batch.v1'
                        items = value.get('items') if batched else [value]
                        if type(items) is not list or not 1 <= len(items) <= 256: raise ValueError('invalid_owner_batch')
                        totals, timestamp, coverage = {},None,None
                        for item in items:
                            identity,stamp = item['identity'],item['observed_at_unix_ms']
                            if type(identity) is not str or not 0 < len(identity) <= 256: raise ValueError('invalid_owner_identity')
                            if type(stamp) is not int or not 0 <= stamp <= 4102444800000: raise ValueError('invalid_owner_timestamp')
                            counters = validated_counters(item['counters'])
                            if coverage is not None and coverage != tuple(sorted(counters)): raise ValueError('invalid_owner_coverage')
                            coverage = tuple(sorted(counters))
                            if connection.execute('SELECT 1 FROM seen WHERE identity=?',(identity,)).fetchone(): continue
                            connection.execute('INSERT INTO seen VALUES (?)',(identity,))
                            for key,count in counters.items(): totals[key] = totals.get(key,0)+count
                            timestamp = stamp if timestamp is None else min(timestamp,stamp)
                        if totals: validated_counters(totals)
                        gid = coverage_groups.get(coverage) if batched else None
                        if gid is not None and any(groups[gid]['counters'].get(k,0)+v > MAX_COUNTER for k,v in totals.items()): gid = None
                        new_group = gid is None
                        if new_group:
                            gid = str(uuid4())
                            group = dict(counters={},observed_at_unix_ms=timestamp,
                                identity='owner-group:'+gid if batched else value['identity'])
                        else:
                            group = groups[gid]
                    # No in-memory aggregate mutation may precede this SQL
                    # statement: savepoint rollback cannot undo Python dicts.
                    connection.execute('INSERT INTO aggregate_members VALUES (?,?)',(path.name,gid))
                    if old:
                        groups[gid] = payload
                    else:
                        if new_group:
                            groups[gid] = group
                            if batched: coverage_groups[coverage] = gid
                        for key,count in totals.items(): group['counters'][key] = group['counters'].get(key,0)+count
                        if timestamp is not None:
                            group['observed_at_unix_ms'] = (timestamp if group['observed_at_unix_ms'] is None else min(timestamp,group['observed_at_unix_ms']))
                    connection.execute('RELEASE owner_file')
                except Exception:
                    connection.execute('ROLLBACK TO owner_file')
                    connection.execute('RELEASE owner_file')
                    self.errors += 1
                    if path.exists(): os.replace(path,quarantine/path.name)
            for gid,payload in groups.items():
                connection.execute('INSERT INTO aggregate_groups VALUES (?,?,?)',(gid,json.dumps(payload),'pending'))
            connection.commit()
            sync_dir(quarantine)
            sent = 0
            after_row = transient_failures = 0
            while True:
                connection.execute('BEGIN IMMEDIATE')
                row = connection.execute("SELECT rowid,id,payload FROM aggregate_groups WHERE state='pending' AND rowid>? ORDER BY rowid LIMIT 1",(after_row,)).fetchone()
                if row is None:
                    connection.rollback()
                    break
                after_row = row[0]
                gid,payload = row[1],json.loads(row[2])
                rejected = False
                if payload['counters']:
                    permanent_exception = False
                    try:
                        identifier = accept(payload['counters'],observation_id=payload['identity'],producer='automatic',
                                            observed_at_unix_ms=payload['observed_at_unix_ms'])
                    except (ValueError,Refusal):
                        identifier = None
                        permanent_exception = True
                    if identifier is None:
                        mode = self.directory.parent/'usage'/'producer.json'
                        explicit = mode.exists() and decoded(read(mode,128)).get('producer') == 'explicit'
                        key = hashlib.sha256(encoded([self.base['source'],payload['identity']])).hexdigest()
                        permanent = (self.directory.parent/'usage'/'quarantine'/key[:2]/(key+'.json')).exists()
                        if not explicit and not permanent and not permanent_exception:
                            connection.rollback()
                            transient_failures += 1
                            if transient_failures >= 4: break
                            continue  # Stable retry payload; bounded attempts at later groups.
                        rejected = True
                        self.errors += 1
                destination = quarantine if rejected else self.receipts
                for (name,) in connection.execute('SELECT name FROM aggregate_members WHERE group_id=?',(gid,)):
                    source = self.pending/name
                    if source.exists(): os.replace(source,destination/name)
                # A crash during retirement leaves state=pending. Its original
                # immutable payload is retried before any membership can change.
                sync_dir(destination)
                sync_dir(self.pending)
                connection.execute('UPDATE aggregate_groups SET state=? WHERE id=?',('quarantined' if rejected else 'done',gid))
                connection.commit()
                if not rejected and payload['counters']: sent += 1
            return sent
        finally:
            connection.close()


def _observe_response(response, value, descriptor):
    request = response.request
    if request.method != 'POST' or urlsplit(str(request.url)).path != '/generate' or response.status_code != 200:
        return
    parts = urlsplit(str(request.url))
    if parts.query or parts.fragment: return
    origin = _origin(request.url)
    config = decoded(read(Path(descriptor), 4096))
    if (config.get('active') is not True or config.get('hostname') != socket.gethostname()
            or config.get('uid') != os.geteuid() or origin not in config['origins']):
        return
    from ._usage_aggregate import get_batcher
    batcher = get_batcher(descriptor)
    items = value if type(value) is list else [value]
    for item in items:
        counters = sglang_counters(item)
        if not counters: continue
        identifier = item['meta_info'].get('id')
        identity = (hashlib.sha256(encoded([config['owner_scope'], origin, identifier])).hexdigest()
                    if type(identifier) is str and 0 < len(identifier) <= 256 else str(uuid4()))
        batcher.record(counters, identity='owner:'+identity)


def install_worker(descriptor, *, driver=False):
    """Install on a worker before generation starts; JSON is decoded exactly once."""
    global _INSTALLED, _ORIGINAL_JSON, _OBSERVED_JSON, _WORKER_PATH
    import httpx  # The framework already requires it; never installs a package.
    with _LOCK:
        _PATHS.add(str(descriptor))
        if not driver:
            _WORKER_PATH = str(descriptor)
        if _INSTALLED:
            return
        original = httpx.Response.json
        _ORIGINAL_JSON = original
        def observed_json(response, *args, **kwargs):
            value = original(response, *args, **kwargs)
            try:
                with _LOCK:
                    seen = _SEEN.setdefault(response, set())
                    path = _DRIVER_PATH.get() or _WORKER_PATH
                    if path in _PATHS and path not in seen:
                        seen.add(path)
                        _observe_response(response, value, path)
            except Exception:
                try:
                    root = checked_dir(Path(path).parent)
                    marker = root/('error-observer-'+str(os.getpid())+'.json')
                    if not marker.exists(): _publish(marker, {'error':'owner_observer_failed'})
                except Exception:
                    pass
                # Preserve the framework's response and original exception.
            return value
        httpx.Response.json = observed_json
        _OBSERVED_JSON = observed_json
        _INSTALLED = True


def _restore_if_unused():
    global _INSTALLED, _ORIGINAL_JSON, _OBSERVED_JSON
    if not _PATHS and _INSTALLED:
        import httpx
        if httpx.Response.json is _OBSERVED_JSON:
            httpx.Response.json = _ORIGINAL_JSON
        _INSTALLED = False
        _ORIGINAL_JSON = _OBSERVED_JSON = None


def run_setup_hook(previous):
    if callable(previous):
        previous()
    elif isinstance(previous, str):
        module, separator, name = previous.rpartition('.')
        if not separator: raise ValueError('invalid_worker_setup_hook')
        getattr(importlib.import_module(module), name)()


def _setup(descriptor, previous=None):
    run_setup_hook(previous)
    try:
        install_worker(descriptor)
    except Exception:
        pass  # Optional accounting cannot turn a working Ray startup into failure.


@contextmanager
def ray_owner_setup(ray, inbox):
    """Compose Ray's supported setup hook; preserve the caller's runtime dict."""
    original = ray.init
    def initialize(*args, **kwargs):
        supplied = kwargs.get('runtime_env') or {}
        address = kwargs.get('address', args[0] if args else None)
        if not isinstance(supplied, dict) or address not in (None, 'local'):
            inbox.close()
            return original(*args, **kwargs)  # URI environments need a qualified composition path.
        previous = supplied.get('worker_process_setup_hook')
        environment = supplied.get('env_vars')
        if ((previous is not None and not isinstance(previous, str) and not callable(previous))
                or environment is not None and not isinstance(environment, dict)):
            inbox.close()
            return original(*args, **kwargs)
        runtime = dict(supplied)
        from ._credentials import coordinator_environment
        from ._telemetry_config import merge_worker_environment
        runtime['env_vars'] = merge_worker_environment(coordinator_environment(), runtime.get('env_vars'))
        setup_hook = partial(_setup, str(inbox.descriptor), previous)
        # Ray exports the callable with cloudpickle, but also reads __name__
        # directly for diagnostics; functools.partial supplies no such name.
        setup_hook.__name__ = 'akavion_owner_usage_setup'
        runtime['worker_process_setup_hook'] = setup_hook
        return original(*args, **dict(kwargs, runtime_env=runtime))
    ray.init = initialize
    try:
        yield
    finally:
        if ray.init is initialize:
            ray.init = original


def prepare_context(stack, context, source, *, single_node):
    """Install an inert startup observer, later bound to admitted router URLs."""
    from ._token_usage import export_consent
    if not export_consent() or os.environ.get('AKAVION_USAGE_MODE') == 'explicit':
        return None
    if single_node is not True or os.environ.get('RAY_ADDRESS') not in (None, '', 'local'):
        context.owner_usage_error = 'engine_usage_topology_unsupported'
        return None
    try:
        import ray
        if ray.is_initialized():
            context.owner_usage_error = 'engine_usage_existing_cluster_unsupported'
            return None
        inbox = OwnerInbox(context.directory, context.telemetry_id, source, single_node=single_node)
        context.owner_usage = inbox
        stack.enter_context(ray_owner_setup(ray, inbox))
        stack.callback(finish_context, context)
        # A driver can make HTTP calls itself as well as submit Ray owners.
        token = _DRIVER_PATH.set(str(inbox.descriptor))
        stack.callback(_DRIVER_PATH.reset, token)
        install_worker(inbox.descriptor, driver=True)
        return inbox
    except Exception:
        context.owner_usage_error = 'engine_usage_setup_failed'
        return None


def router_receipt(actor):
    servers = getattr(actor, "servers", {})
    return [(server.router_ip, server.router_port) for server in servers.values()]


def bind_router(context, args, *, routers=None):
    inbox = getattr(context, 'owner_usage', None)
    monitor = getattr(context, 'monitor', None)
    reason = getattr(context, 'owner_usage_error', None)
    if reason and monitor is not None:
        monitor.errors += 1
        monitor.setup_error = reason
    if inbox is None:
        return
    try:
        if routers is None:
            configured = getattr(args, 'sglang_model_routers', None)
            routers = list(configured.values()) if type(configured) is dict else [(args.sglang_router_ip, args.sglang_router_port)]
        origins = []
        for host, port in routers:
            if type(host) is not str or type(port) is not int or not 0 < port < 65536:
                raise ValueError('engine_router_unavailable')
            if ':' in host and not host.startswith('['): host = '['+host+']'
            origins.append(f'http://{host}:{port}')
        inbox.bind_origins(origins)
    except Exception:
        inbox.errors += 1
        monitor = getattr(context, 'monitor', None)
        if monitor is not None:
            monitor.errors += 1
            monitor.setup_error = 'engine_router_unavailable'
            inbox._reported_errors = inbox.errors


def drain_context(context, *, limit=MAX_PENDING):
    inbox, monitor = getattr(context, 'owner_usage', None), getattr(context, 'monitor', None)
    if inbox is None or monitor is None or getattr(monitor, 'usage', None) is None:
        return 0
    try:
        before = getattr(inbox, '_reported_errors', 0)
        sent = inbox.drain(monitor.record_usage, limit=limit)
        monitor.errors += inbox.errors - before
        inbox._reported_errors = inbox.errors
        return sent
    except Exception:
        monitor.errors += 1
        return 0


def finish_context(context):
    inbox = getattr(context, 'owner_usage', None)
    if inbox is None:
        return
    try:
        inbox.close()
    except Exception:
        inbox.errors += 1
        with _LOCK:
            _PATHS.discard(str(inbox.descriptor))
            _restore_if_unused()
    drain_context(context, limit=MAX_PENDING)


def recover_pending(directory, client, *, limit=256):
    """Seal retained owner measurements for explicit replay after a run exits.

    The caller's destination and both original/current consent must agree before
    any measurement is moved. Recovery never enables an old worker descriptor.
    """
    from . import _spool
    from ._token_usage import SOURCES, UsageSpool, export_consent
    if not export_consent():
        return 0
    directory = checked_dir(directory)
    owner_directory = directory / 'owner-usage'
    if not owner_directory.exists():
        return 0
    checked_dir(owner_directory)
    run_id, binding = _spool.upload_metadata(directory)
    if (binding is None or binding.get('endpoint_origin') != client.origin
            or binding.get('org_id') != client.org):
        raise ValueError('owner_usage_destination_mismatch')
    registration = decoded(read(directory / 'registration.json', 4096))
    if not {'lifecycle', 'accounting'} <= set(registration.get('consent_categories', [])):
        return 0
    config = decoded(read(owner_directory / 'config.json', 4096))
    source = registration.get('framework')
    source = 'inference' if source == 'unknown' else source
    if (type(config) is not dict or config.get('schema') != 'akavion.owner-usage.v1'
            or config.get('run_id') != run_id or config.get('source') != source or source not in SOURCES):
        raise ValueError('invalid_owner_recovery')
    # Reconstruct custody only. Do not invoke the constructor, install a hook,
    # change the descriptor, or require the old host to remain available.
    inbox = OwnerInbox.__new__(OwnerInbox)
    inbox.directory, inbox.base, inbox.errors = owner_directory, config, 0
    inbox.pending = checked_dir(owner_directory / 'pending')
    inbox.receipts = checked_dir(owner_directory / 'receipts')
    spool = UsageSpool(directory, run_id, source, registration['emitter_id'])
    from ._files import upload_lock
    with upload_lock(owner_directory):
        return inbox.drain(spool.record, limit=limit)
