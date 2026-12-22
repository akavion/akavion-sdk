"""Authoritative request-owner reduction without framework dependencies."""
import asyncio
from contextlib import ExitStack
from pathlib import Path
import sys
import threading
import tempfile
from uuid import uuid4
from unittest.mock import patch
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
from akavion._engine_usage import observe_skyrl
from akavion.verl import _RunnerFactory, _VerlTelemetryRunner


class Monitor:
    def __init__(self):
        self.usage, self.errors, self.calls = object(), 0, []
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.directory.chmod(0o700)
        self.run_id = str(uuid4())

    def __del__(self):
        self.temp.cleanup()

    def record_usage(self, counters, **kwargs):
        self.calls.append((counters, kwargs))


class EngineUsage(unittest.TestCase):
    def setUp(self):
        consent = patch('akavion._token_usage.export_consent', return_value=True)
        consent.start(); self.addCleanup(consent.stop)

    def client(self, implementation):
        return type('RemoteGenerateClient', (), {
            '__module__': 'skyrl.backends.skyrl_train.inference_servers.remote_inference_client',
            'generate': implementation})()

    def trainer(self, client):
        return SimpleNamespace(inference_engine_client=SimpleNamespace(_get_generate_client=lambda: client))

    def test_raw_success_partial_completion_and_empty_output_count_before_selection(self):
        result = SimpleNamespace(response_ids=['SECRET', 'SECRET'], raw_response={'SECRET': 'SECRET'})
        args_seen = []
        async def generate(owner, **kwargs):
            args_seen.append(kwargs)
            return result
        client, monitor = self.client(generate), Monitor()
        original = client.generate
        prompt = ['SECRET'] * 3
        async def exercise():
            with observe_skyrl(self.trainer(client), monitor):
                self.assertIs(await client.generate(prompt_token_ids=prompt, sampling_params={'n': 1}), result)
                result.response_ids = []
                self.assertIs(await client.generate(prompt_token_ids=[], sampling_params={}), result)
                self.assertFalse(monitor.calls)  # No durable spool calls on the generation loop.
        asyncio.run(exercise())
        self.assertEqual(client.generate, original)
        self.assertIs(args_seen[0]['prompt_token_ids'], prompt)
        self.assertEqual(sum(v['input_tokens'] for v,_ in monitor.calls),3)
        self.assertEqual(sum(v['output_tokens'] for v,_ in monitor.calls),2)
        self.assertEqual(sum(v['requests'] for v,_ in monitor.calls),2)
        self.assertNotIn('SECRET', repr(monitor.calls))

    def test_original_failure_and_cancellation_identity_and_cleanup(self):
        for failure in (ValueError('original'), asyncio.CancelledError('cancelled')):
            async def generate(owner, **kwargs):
                raise failure
            client, monitor = self.client(generate), Monitor()
            async def exercise():
                with observe_skyrl(self.trainer(client), monitor):
                    await client.generate(prompt_token_ids=[])
            with self.assertRaises(type(failure)) as caught:
                asyncio.run(exercise())
            self.assertIs(caught.exception, failure)
            self.assertNotIn('generate', vars(client))
            self.assertFalse(monitor.calls)

    def test_observer_failure_preserves_result_and_closed_callable_is_inert(self):
        result = SimpleNamespace(response_ids=[0])
        async def generate(owner, **kwargs): return result
        client, monitor = self.client(generate), Monitor()
        def failed(*args, **kwargs): raise OSError('disk')
        monitor.record_usage = failed
        async def exercise():
            with observe_skyrl(self.trainer(client), monitor):
                held = client.generate
                self.assertIs(await held(prompt_token_ids=[0]), result)
            self.assertIs(await held(prompt_token_ids=[0]), result)
        asyncio.run(exercise())
        self.assertEqual(monitor.errors, 1)

    def test_existing_instance_override_and_no_usage_are_preserved(self):
        async def generate(owner, **kwargs): return None
        client, monitor = self.client(generate), Monitor()
        client.generate = object()
        held = client.generate
        with observe_skyrl(self.trainer(client), monitor):
            self.assertIs(client.generate, held)
        del client.generate
        monitor.usage = None
        with observe_skyrl(self.trainer(client), monitor):
            self.assertNotIn('generate', vars(client))

    def test_explicit_mode_and_context_body_errors_leave_original_method(self):
        async def generate(owner, **kwargs): return SimpleNamespace(response_ids=[])
        client, monitor = self.client(generate), Monitor()
        monitor.usage = SimpleNamespace(explicit_only=True)
        failure = RuntimeError('startup failed')
        with self.assertRaises(RuntimeError) as caught:
            with observe_skyrl(self.trainer(client), monitor):
                self.assertNotIn('generate', vars(client))
                raise failure
        self.assertIs(caught.exception, failure)
        monitor.usage = SimpleNamespace(explicit_only=False)
        with self.assertRaises(RuntimeError):
            with ExitStack() as resources:
                resources.enter_context(observe_skyrl(self.trainer(client), monitor))
                raise failure
        self.assertNotIn('generate', vars(client))

    def test_owned_client_thread_queues_without_changing_original_result(self):
        result = SimpleNamespace(response_ids=[0])
        async def generate(owner, **kwargs): return result
        client, monitor = self.client(generate), Monitor()
        returned = []
        with observe_skyrl(self.trainer(client), monitor):
            thread = threading.Thread(target=lambda: returned.append(
                asyncio.run(client.generate(prompt_token_ids=[0]))))
            thread.start()
            thread.join()
        self.assertEqual(returned, [result])
        self.assertEqual([call[0] for call in monitor.calls],
                         [dict(input_tokens=1, output_tokens=1, requests=1)])
        self.assertEqual(monitor.errors, 0)

    def test_runner_factory_preserves_options_and_explicit_constructor_state(self):
        calls = []
        class Actor:
            def options(self, **kwargs): calls.append(kwargs); return self
            def remote(self, state): calls.append(state); return 'runner'
        state = ('synthetic',)
        factory = _RunnerFactory(Actor(), state)
        self.assertEqual(factory.options(runtime_env={'env_vars': {}}).remote(), 'runner')
        self.assertEqual(calls, [{'runtime_env': {'env_vars': {}}}, state])
        self.assertNotIn('<locals>', _VerlTelemetryRunner.__qualname__)


if __name__ == '__main__':
    unittest.main()
