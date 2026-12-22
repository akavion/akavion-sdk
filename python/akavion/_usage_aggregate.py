"""Bounded scalar batching. flush() seals the final in-memory window durably."""
from collections import deque
import atexit
import os
from pathlib import Path
import socket
import threading
import time
from uuid import uuid4
from ._files import checked_dir, decoded, read

_BATCHERS = {}
_REGISTRY_LOCK = threading.Lock()
MAX_MEMORY = 100_000
BATCH_SIZE = 256
SEAL_INTERVAL = 1.0


def get_batcher(descriptor):
    key = (os.getpid(), str(descriptor))
    with _REGISTRY_LOCK:
        if key not in _BATCHERS:
            _BATCHERS[key] = WorkerBatcher(descriptor)
        return _BATCHERS[key]


def flush_local(descriptor, timeout=5):
    with _REGISTRY_LOCK:
        batcher = _BATCHERS.get((os.getpid(), str(descriptor)))
    return True if batcher is None else batcher.flush(timeout)


class WorkerBatcher:
    def __init__(self, descriptor):
        self.pid = os.getpid()
        self.descriptor = Path(descriptor)
        self.queue = deque()
        self.condition = threading.Condition()
        self.writing = False
        self.force_flush = False
        self.next_seal = time.monotonic()+SEAL_INTERVAL
        self.closed = False
        self.errors = self.lost = 0
        self._diagnostic_values = {}
        self.pending_count = None
        self.identity = str(uuid4())
        from ._owner_usage import registration_lock, _publish
        self.live = self.descriptor.parent/('worker-'+self.identity+'.live')
        with registration_lock(self.descriptor.parent):
            config = decoded(read(self.descriptor,4096))
            if config.get('active') is not True or config.get('closing'):
                raise ValueError('owner_batch_closed')
            _publish(self.live, {'pid':os.getpid()})
        self.thread = threading.Thread(target=self._run, name='akavion-scalar-batches', daemon=True)
        self.thread.start()
        atexit.register(self.close)

    def record(self, counters, identity=None, observed_at_unix_ms=None):
        if os.getpid() != self.pid: return False
        from ._token_usage import export_consent, validated_counters
        if not export_consent(): return False
        counters = validated_counters(counters)
        item = dict(identity=identity or str(uuid4()), counters=counters,
                    observed_at_unix_ms=observed_at_unix_ms if observed_at_unix_ms is not None else time.time_ns()//1_000_000)
        with self.condition:
            if self.closed or len(self.queue) >= MAX_MEMORY:
                self.lost += 1
                self.errors += 1
                self.condition.notify_all()
                return False
            self.queue.append(item)
            if len(self.queue) >= BATCH_SIZE: self.condition.notify_all()
        return True

    def flush(self, timeout=5):
        if os.getpid() != self.pid: return False
        if self.closed: return not self.queue
        end = time.monotonic()+timeout
        with self.condition:
            self.force_flush = True
            self.condition.notify_all()
            while self.queue or self.writing:
                remaining = end-time.monotonic()
                if remaining <= 0:
                    self.errors += 1
                    return False
                self.condition.wait(remaining)
        return True

    def _diagnostic(self, kind, value):
        from ._owner_usage import _publish
        from ._files import sync_dir
        with self.condition:
            if kind == 'loss': value = dict(value,lost_at_least=max(value.get('lost_at_least',0),self.lost))
            path = self.descriptor.parent/(kind+'-'+self.identity+'.json')
            if self._diagnostic_values.get(kind) == value and path.exists(): return
            staging = path.with_name('.'+str(uuid4())+'.tmp')
            _publish(staging,value)
            os.replace(staging,path)
            sync_dir(path.parent)
            self._diagnostic_values[kind] = dict(value)

    def close(self, timeout=5):
        if os.getpid() != self.pid: return False
        end = time.monotonic()+timeout
        result = self.flush(timeout)
        with self.condition:
            self.closed = True
            if not result:
                self.lost += len(self.queue)
                self.queue.clear()
                try:
                    if self.lost:
                        self._diagnostic('loss',{'lost_at_least':self.lost,'reason':'close_flush_failed'})
                    elif self.writing:
                        self._diagnostic('error',{'error':'inflight_seal_outcome_unconfirmed'})
                except Exception: pass
            self.condition.notify_all()
        if threading.current_thread() is not self.thread: self.thread.join(max(0,end-time.monotonic()))
        return result

    def _run(self):
        from . import _owner_usage as owner
        from ._owner_usage import _publish
        from ._token_usage import export_consent
        while True:
            with self.condition:
                if not self.queue and not self.closed: self.condition.wait(.1)
                if self.closed:
                    self.live.unlink(missing_ok=True)
                    return
                if not self.queue:
                    self.force_flush = False
                    try:
                        if self.lost:
                            self._diagnostic('loss',{'lost_at_least':self.lost})
                        config = decoded(read(self.descriptor,4096))
                        if config.get('closing') or config.get('active') is not True:
                            self.live.unlink(missing_ok=True)
                            self.closed = True
                            return
                    except Exception:
                        pass
                    continue
                if len(self.queue) < BATCH_SIZE and not self.force_flush and time.monotonic() < self.next_seal:
                    self.condition.wait(min(.1,self.next_seal-time.monotonic()))
                    continue
                # Partition only one bounded window. Requeue other coverage
                # classes contiguously, never scan the entire memory queue.
                window = [self.queue.popleft() for _ in range(min(BATCH_SIZE,len(self.queue)))]
                keys = set(window[0]['counters'])
                items, remaining, totals = [], [], {}
                for next_item in window:
                    counters = next_item['counters']
                    if set(counters) != keys or any(totals.get(k,0)+v > (1<<53)-1 for k,v in counters.items()):
                        remaining.append(next_item)
                        continue
                    items.append(next_item)
                    for k,v in counters.items(): totals[k] = totals.get(k,0)+v
                self.queue.extendleft(reversed(remaining))
                self.writing = True
            try:
                config = decoded(read(self.descriptor, 4096))
                root = checked_dir(self.descriptor.parent)
                if (config.get('active') is not True or config.get('hostname') != socket.gethostname()
                        or config.get('uid') != os.geteuid() or not export_consent()):
                    raise OSError('owner_batch_not_admitted')
                pending = checked_dir(root/'pending')
                if self.pending_count is None or self.pending_count >= owner.MAX_PENDING:
                    self.pending_count = sum(1 for _ in pending.glob('*.json'))
                if self.pending_count >= owner.MAX_PENDING: raise OSError('owner_batch_capacity')
                _publish(pending/(str(uuid4())+'.json'), dict(schema='akavion.owner-batch.v1',
                    run_id=config['run_id'], source=config['source'], items=items), cap=1<<20)
                self.pending_count += 1
                self.next_seal = time.monotonic()+SEAL_INTERVAL
                retry = root/('retry-'+self.identity+'.json')
                if retry.exists():
                    retry.unlink()
                    self._diagnostic_values.pop('retry',None)
                    from ._files import sync_dir
                    sync_dir(root)
                if self.lost: self._diagnostic('loss',{'lost_at_least':self.lost})
            except Exception:
                self.errors += 1
                with self.condition:
                    if self.closed:
                        self.lost += len(items)
                    else:
                        self.queue.extendleft(reversed(items))
                try:
                    config = decoded(read(self.descriptor,4096))
                    if self.closed or config.get('closing') or config.get('active') is not True:
                        with self.condition:
                            self.lost += len(self.queue)
                            self.queue.clear()
                            self.closed = True
                        self._diagnostic('loss',{'lost_at_least':self.lost,'reason':'closing_flush_failed'})
                    else:
                        self._diagnostic('retry',{'status':'owner_batch_backpressure'})
                except Exception: pass
                time.sleep(.1)
            finally:
                with self.condition:
                    self.writing = False
                    self.condition.notify_all()
