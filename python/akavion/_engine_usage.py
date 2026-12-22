"""Owned raw generation observers; only sequence lengths leave this boundary."""
from contextlib import contextmanager
import os
from pathlib import Path
from uuid import uuid4


class _RawGeneration:
    def __init__(self, original, monitor, batcher):
        self.original, self.monitor, self.batcher = original, monitor, batcher
        self.pid = os.getpid()
        self.active = True

    async def __call__(self, *args, **kwargs):
        # SkyRL's raw client accepts keyword-only prompt IDs and one completion.
        # Take the length before handing ownership to the framework.
        count = None
        if self.active and os.getpid() == self.pid:
            try:
                prompt = kwargs.get('prompt_token_ids')
                if type(prompt) is list:
                    count = len(prompt)
            except Exception:
                pass
        result = await self.original(*args, **kwargs)
        try:
            if self.active and os.getpid() == self.pid and count is not None:
                output = result.response_ids
                if type(output) is list:
                    self.batcher.record(dict(input_tokens=count, output_tokens=len(output), requests=1))
        except Exception:
            # Observer failures must never replace the original output/error.
            self.monitor.errors += 1
        return result


@contextmanager
def observe_skyrl(trainer, monitor):
    """Observe only this coordinator's existing raw client, before selection.

    Upstream resets this raw client on serialization. This observer is local;
    it deliberately installs no class-wide hook on unrelated inference clients.
    """
    if (monitor is None or getattr(monitor, 'usage', None) is None
            or getattr(monitor.usage, 'explicit_only', False)):
        yield
        return
    observer = client = inbox = batcher = None
    original_step = getattr(monitor, 'step', None)
    wrapped_step = None
    try:
        client = trainer.inference_engine_client._get_generate_client()
        if (type(client).__name__ == 'RemoteGenerateClient'
                and type(client).__module__ == 'skyrl.backends.skyrl_train.inference_servers.remote_inference_client'
                and 'generate' not in vars(client)):
            from ._owner_usage import OwnerInbox
            from ._usage_aggregate import get_batcher
            run_id = getattr(monitor.usage, 'run_id', None) or monitor.run_id
            inbox = OwnerInbox(monitor.directory, run_id, 'skyrl_grpo', single_node=True)
            batcher = get_batcher(str(inbox.descriptor))
            observer = _RawGeneration(client.generate, monitor, batcher)
            client.generate = observer
    except Exception:
        monitor.errors += 1
    if observer is None:
        if inbox is not None:
            inbox.close()
        monitor.setup_error = 'engine_usage_observer_unavailable'
        yield
        return
    def drain():
        try:
            if not batcher.flush(timeout=5):
                monitor.errors += 1
            before = inbox.errors
            inbox.drain(monitor.record_usage, limit=10000)
            monitor.errors += inbox.errors-before
        except Exception:
            monitor.errors += 1
    if original_step is not None:
        from ._verl_usage import _StepDrain
        wrapped_step = _StepDrain(original_step, drain)
        monitor.step = wrapped_step
    try:
        yield
    finally:
        observer.active = False
        drain()
        if wrapped_step is not None and monitor.step is wrapped_step:
            monitor.step = original_step
        if inbox is not None:
            inbox.close()
        if client.generate is observer:
            del client.generate
