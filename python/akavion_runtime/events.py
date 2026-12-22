"""Append-only `events.jsonl` in the run directory (schema `akavion.runtime.events.v0`).

Events hold configuration, counters and metrics only: no prompts, completions,
tokens, logits or weights.
"""
import json
import math
import time

SCHEMA = 'akavion.runtime.events.v0'


def sanitize(value):
    """Strict JSON: a non-finite metric (TRL logs nan for empty means) becomes the string 'nan'/'inf'/'-inf'."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(v) for v in value]
    return value


class EventLog:
    def __init__(self, path, max_bytes=None, *, overflow='stop'):
        if overflow not in ('stop', 'truncate'):
            raise ValueError('event_log_overflow_mode')
        self.path = path
        self.sequence = 0
        self.max_bytes = max_bytes
        self.bytes = 0
        self.overflow = overflow
        self.dropped_events = 0
        self.dropped_bytes = 0
        self.handle = open(path, 'a', encoding='utf-8')

    def emit(self, kind, **fields):
        record = sanitize({'schema': SCHEMA, 'seq': self.sequence, 'kind': kind, 'unix_ns': time.time_ns(), **fields})
        line = json.dumps(record, sort_keys=True, allow_nan=False, default=str) + '\n'
        size = len(line.encode('utf-8'))
        if self.max_bytes is not None and self.bytes + size > self.max_bytes:
            if self.overflow == 'truncate':
                self.dropped_events += 1
                self.dropped_bytes += size
                return
            from .status import Refusal
            raise Refusal('FAILED', 'log_budget_exceeded')
        self.handle.write(line)
        self.bytes += size
        self.handle.flush()
        self.sequence += 1

    def close(self):
        self.handle.close()


class NullLog:
    def emit(self, kind, **fields):
        pass

    def close(self):
        pass
