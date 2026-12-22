"""Single-node veRL engine-owner scalar IPC; no rollout content is retained."""
from contextlib import contextmanager
from functools import partial
import importlib
import os
from pathlib import Path
import socket
import time
from uuid import uuid4

from . import _owner_usage as owner
from ._files import checked_dir, decoded, read

_DESCRIPTOR = None
_ORIGINAL = None


def _prompt_count(prompt):
    if isinstance(prompt, dict):
        prompt = prompt.get('input_ids')
    elif hasattr(prompt, 'input_ids'):
        prompt = prompt.input_ids
    shape = getattr(prompt, 'shape', None)
    if shape is not None:
        if len(shape) == 1:
            return int(shape[0])
        if len(shape) == 2 and shape[0] == 1:
            return int(shape[1])
        return None
    if isinstance(prompt, (list, tuple)):
        if len(prompt) == 1 and isinstance(prompt[0], (list, tuple)):
            return len(prompt[0])
        return len(prompt)
    return None


def _owned_server(server):
    if getattr(server, '_disaggregation_role', 'null') != 'null':
        return False
    if getattr(getattr(server, 'model_config', None), 'processor', None) is not None:
        return False  # Multimodal normalization can change prompt length.
    try:
        import re
        import ray
        name = ray.get_runtime_context().get_actor_name()
        # Pinned vLLMReplica names policy servers this way. Teacher/reward
        # servers have distinct names and are deliberately excluded.
        return re.fullmatch(r'vllm_server_[0-9]+_[0-9]+', name) is not None
    except Exception:
        return False


def _publish_result(descriptor, prompt_count, result):
    tokens = result.token_ids
    if type(tokens) is not list or type(prompt_count) is not int:
        return
    if not tokens and getattr(result, 'stop_reason', None) == 'aborted':
        return  # Admission rejection and empty engine abort are indistinguishable.
    counters = dict(input_tokens=prompt_count, output_tokens=len(tokens), requests=1)
    details = getattr(result, 'extra_fields', None)
    cached = details.get('num_cached_tokens') if type(details) is dict else None
    if type(cached) is int and 0 <= cached <= prompt_count:
        counters.update(cache_read_tokens=cached, prefill_tokens=prompt_count-cached)
    from ._usage_aggregate import get_batcher
    get_batcher(descriptor).record(counters, observed_at_unix_ms=time.time_ns() // 1_000_000)


async def _generate(server, *args, **kwargs):
    prompt = kwargs.get('prompt_ids', args[0] if args else None)
    count = _prompt_count(prompt)
    result = await _ORIGINAL(server, *args, **kwargs)
    try:
        if count is not None and _DESCRIPTOR is not None and _owned_server(server):
            _publish_result(_DESCRIPTOR, count, result)
    except Exception:
        # Background batcher exposes durable diagnostic failures at drain.
        pass
    return result


def _install(module):
    global _ORIGINAL
    import inspect
    cls = module.vLLMHttpServer
    if cls.generate is _generate:
        return
    _ORIGINAL = cls.generate
    # Preserve Ray's call-site argument validation without changing the global
    # wrapper's importable module/name identity used by Cython/cloudpickle.
    _generate.__signature__ = inspect.signature(_ORIGINAL)
    cls.generate = _generate


class _EngineLoader:
    def __init__(self, original):
        self.original = original
    def __getattr__(self, name):
        return getattr(self.original, name)
    def create_module(self, spec):
        method = getattr(self.original, 'create_module', None)
        return method(spec) if method else None
    def exec_module(self, module):
        self.original.exec_module(module)
        try:
            _install(module)
        except Exception:
            pass  # Optional observation must not change module import behavior.


class _EngineFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != 'verl.workers.rollout.vllm_rollout.vllm_async_server':
            return None
        from importlib.machinery import PathFinder
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = _EngineLoader(spec.loader)
        return spec


def _worker_setup(descriptor, previous=None):
    global _DESCRIPTOR
    owner.run_setup_hook(previous)
    import sys
    _DESCRIPTOR = descriptor
    name = 'verl.workers.rollout.vllm_rollout.vllm_async_server'
    try:
        if name in sys.modules:
            _install(sys.modules[name])
        elif not any(isinstance(finder, _EngineFinder) for finder in sys.meta_path):
            sys.meta_path.insert(0, _EngineFinder())
    except Exception:
        pass


@contextmanager
def prepare(ray, context, config):
    """Compose setup before run_ppo starts its own local Ray cluster."""
    from ._token_usage import export_consent
    inbox = None
    try:
        if (getattr(getattr(config.actor_rollout_ref.rollout, 'disaggregation', None), 'enabled', False)
                and export_consent() and os.environ.get('AKAVION_USAGE_MODE') != 'explicit'):
            context.usage_setup_error = 'unsupported_usage_pd_disaggregation'
            import sys
            try:
                print('akavion: automatic token usage unavailable for PD disaggregation; use explicit measured deltas.', file=sys.stderr)
            except OSError:
                pass
        enabled = (not ray.is_initialized() and config.trainer.nnodes == 1 and config.actor_rollout_ref.rollout.name == 'vllm'
                   and not getattr(getattr(config.actor_rollout_ref.rollout, 'disaggregation', None), 'enabled', False)
                   and os.environ.get('AKAVION_USAGE_MODE') != 'explicit' and export_consent()
                   and os.environ.get('RAY_ADDRESS') in (None, '', 'local'))
        if enabled:
            inbox = owner.OwnerInbox(context.directory, context.telemetry_id, 'verl_ppo', single_node=True)
    except Exception:
        pass
    if inbox is None:
        yield None
        return
    original = ray.init
    def initialize(*args, **kwargs):
        supplied = kwargs.get('runtime_env') or {}
        address = kwargs.get('address', args[0] if args else None)
        if type(supplied) is not dict or address not in (None, 'local'):
            inbox.close()
            return original(*args, **kwargs)
        runtime = dict(supplied)
        previous = runtime.get('worker_process_setup_hook')
        if previous is not None and not callable(previous) and not isinstance(previous, str):
            inbox.close()
            return original(*args, **kwargs)
        from ._credentials import coordinator_environment
        environment = runtime.get('env_vars')
        if environment is not None and type(environment) is not dict:
            inbox.close()
            return original(*args, **kwargs)
        from ._telemetry_config import AKAVION_CONTROLS, OTEL_CONTROLS, merge_worker_environment
        consent_env = {key: value for key, value in coordinator_environment().items()
                       if key in ('AKAVION_CONSENT_FILE', 'AKAVION_USAGE_CONSENT_FILE', 'AKAVION_CONFIG_DIR',
                                  *AKAVION_CONTROLS, *OTEL_CONTROLS)}
        runtime['env_vars'] = merge_worker_environment(consent_env, environment)
        setup_hook = partial(_worker_setup, str(inbox.descriptor), previous)
        # Ray uses this metadata when exporting and diagnosing callable hooks.
        setup_hook.__name__ = 'akavion_verl_usage_setup'
        runtime['worker_process_setup_hook'] = setup_hook
        return original(*args, **dict(kwargs, runtime_env=runtime))
    ray.init = initialize
    try:
        yield str(inbox.descriptor)
    finally:
        if ray.init is initialize:
            ray.init = original
        try:
            inbox.close()
        except Exception:
            pass


class _StepDrain:
    def __init__(self, original, drain):
        self.original, self.drain = original, drain

    def __call__(self, *args, **kwargs):
        result = self.original(*args, **kwargs)
        self.drain()
        return result


@contextmanager
def observe(monitor, descriptor):
    if descriptor is None or getattr(monitor, 'usage', None) is None:
        yield
        return
    inbox = None
    try:
        inbox = owner.OwnerInbox.__new__(owner.OwnerInbox)
        inbox.descriptor = Path(descriptor)
        inbox.directory = checked_dir(inbox.descriptor.parent)
        inbox.pending = checked_dir(inbox.directory / 'pending')
        inbox.receipts = checked_dir(inbox.directory / 'receipts')
        inbox.base = decoded(read(inbox.descriptor, 4096))
        inbox.closed, inbox.errors = False, 0
    except Exception:
        monitor.errors += 1
        inbox = None
    if inbox is None:
        yield
        return
    original = monitor.step
    captured = [0]
    def drain():
        before = inbox.errors
        try:
            captured[0] += inbox.drain(monitor.record_usage, limit=owner.MAX_PENDING)
        except Exception:
            inbox.errors += 1
        monitor.errors += inbox.errors-before
    wrapped = _StepDrain(original, drain)
    monitor.step = wrapped
    try:
        yield
    finally:
        try:
            inbox.close()
            drain()
        except Exception:
            monitor.errors += 1
        if monitor.step is wrapped:
            monitor.step = original
