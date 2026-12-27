"""Consented GPU-only SDK observation and startup access verification tests."""
from contextlib import contextmanager, redirect_stderr, ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import akavion
from akavion import _telemetry, _usage
from akavion._local_telemetry import LocalMonitor, observe_verl_tracking
from akavion._transport import TransportError
from akavion_runtime import native


class Observation(unittest.TestCase):
    @contextmanager
    def folder(self, categories=None, *, offline=True):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            directory = root / 'sdk'
            directory.mkdir(mode=0o700)
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith(('AKAVION_', 'OTEL_'))}
            env.update(AKAVION_CONFIG_DIR=str(root / 'profile'), OTEL_METRICS_EXPORTER='none',
                       AKAVION_USAGE_ENABLED='false')
            if categories is not None:
                consent = root / 'consent.json'
                consent.write_text(json.dumps(dict(schema='akavion.telemetry-consent.v1', categories=categories)))
                consent.chmod(0o600)
                env['AKAVION_CONSENT_FILE'] = str(consent)
                token = root / 'token'
                token.write_text('synthetic-test-token', encoding='ascii')
                token.chmod(0o600)
                env.update(AKAVION_ENDPOINT='https://example.invalid:443',
                           AKAVION_ORG_ID='00000000-0000-4000-8000-000000000001',
                           AKAVION_TOKEN_FILE=str(token))
            with patch.dict(os.environ, env, clear=True), ExitStack() as stack:
                if categories is not None and offline:
                    # Retain real credential/custody validation while making
                    # these durable-outbox fixtures explicitly offline.
                    stack.enter_context(patch('akavion._local_telemetry.Client.environment',
                        side_effect=TransportError('telemetry_transport_failure')))
                yield directory

    @staticmethod
    def records(directory):
        return [json.loads(path.read_bytes()) for path in sorted((directory / 'outbox').glob('*/seg-*.jsonl'))]

    def test_without_gpu_accounting_consent_no_registration_outbox_or_client(self):
        for categories in ([], ['lifecycle'], ['accounting'], ['metrics', 'progress', 'evals']):
            with self.subTest(categories=categories), self.folder(categories) as directory, patch(
                'akavion._local_telemetry.Client.environment'
            ) as client:
                monitor = LocalMonitor(directory, 'baseline', 15)
                monitor.start('trl_grpo', 2)
                monitor.step(2, {'loss': 0.5, 'reward': 1.0})
                monitor.finish()
                client.assert_not_called()
                self.assertFalse((directory / 'registration.json').exists())
                self.assertFalse((directory / 'outbox').exists())
                self.assertFalse(monitor.metadata()['enabled'])

    def test_unsigned_defaults_keep_local_completion_summary_without_accounting(self):
        with self.folder() as directory, patch('akavion._local_telemetry.discover_gpus', return_value=[]), patch(
                'akavion._local_telemetry.Client.environment') as client:
            monitor = LocalMonitor(directory, 'baseline', 15)
            monitor.start('verl_ppo', 2)
            monitor.step(2)
            monitor.finish()
            client.assert_not_called()
            self.assertIsNone(monitor.telemetry)
            self.assertIsNone(monitor.usage)
            self.assertTrue(monitor.metadata()['enabled'])
            diagnostic = json.loads((directory / 'telemetry-local.json').read_bytes())
            self.assertEqual(diagnostic['completed_steps'], 2)
            self.assertFalse(diagnostic['usage_enabled'])
            self.assertEqual({path.name for path in directory.iterdir()}, {'telemetry-local.json'})

    def test_global_disable_keeps_completion_summary_but_starts_no_reporting(self):
        with self.folder() as directory, patch.dict(os.environ, {'AKAVION_TELEMETRY_ENABLED': 'false'}), patch(
                'akavion._local_telemetry.Client.environment') as client:
            monitor = LocalMonitor(directory, 'baseline', 15)
            monitor.start('verl_ppo', 2)
            monitor.step(2)
            monitor.finish()
            client.assert_not_called()
            self.assertIsNone(monitor.analytics)
            self.assertIsNone(monitor.telemetry)
            diagnostic = json.loads((directory / 'telemetry-local.json').read_bytes())
            self.assertEqual(diagnostic['completed_steps'], 2)
            self.assertFalse(diagnostic['enabled'])
            self.assertEqual({path.name for path in directory.iterdir()}, {'telemetry-local.json'})

    def test_durable_fixture_provides_real_private_credential_configuration(self):
        from akavion._telemetry_config import dashboard_configured
        with self.folder(['accounting', 'lifecycle']):
            self.assertTrue(dashboard_configured())
            self.assertEqual(_usage.gpu_usage_consent(), {'accounting', 'lifecycle'})
            self.assertEqual(Path(os.environ['AKAVION_TOKEN_FILE']).stat().st_mode & 0o777, 0o600)
            self.assertEqual(os.environ['OTEL_METRICS_EXPORTER'], 'none')

    def test_foreign_thread_and_nonzero_worker_rank_cannot_duplicate_observation(self):
        with self.folder(['accounting', 'lifecycle']) as directory:
            with patch.dict(os.environ, {'RANK': '1'}):
                worker_monitor = LocalMonitor(directory, 'baseline', 15)
                worker_monitor.start('verl_ppo', 2, world_size=2)
                worker_monitor.finish()
                self.assertFalse(worker_monitor.metadata()['enabled'])
                self.assertFalse((directory / 'registration.json').exists())

            monitor = LocalMonitor(directory, 'baseline', 15)
            monitor.start('trl_grpo', 2)
            monitor.step(1)

            def foreign():
                monitor.step(2)
                monitor.finish()

            thread = threading.Thread(target=foreign)
            thread.start()
            thread.join()
            self.assertEqual(monitor.completed, 1)
            self.assertFalse(monitor.finished)
            monitor.finish()

    def test_temporary_fallback_explains_recovery_without_flush_all(self):
        with self.folder(['accounting', 'lifecycle']) as directory, redirect_stderr(io.StringIO()) as output:
            monitor = LocalMonitor(directory, 'baseline', 15, state_fallback=True)
            monitor.start('trl_grpo', 1)
            monitor.finish()
            self.assertIn('state_dir_unavailable', output.getvalue())
            self.assertIn('flush --dir', output.getvalue())

    def test_gpu_only_filtering_and_deduplicated_distributed_attribution(self):
        self.assertEqual(native.module().implementation(), 'cpp23')
        gpu0 = ('GPU-11111111-2222-3333-4444-555555555555', 'NVIDIA H100 80GB HBM3', 80 * (1 << 30))
        gpu1 = ('GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee', 'NVIDIA H100 80GB HBM3', 80 * (1 << 30))
        # Simulate colocated policy + ref + rollout workers reporting overlapping physical GPUs.
        colocated_workers = [gpu0, gpu1, gpu0, gpu1, gpu0, gpu1]

        for framework in ('trl_grpo', 'verl_ppo', 'skyrl_grpo', 'miles_grpo', 'slime_grpo'):
            world = 2 if framework in ('skyrl_grpo', 'verl_ppo', 'miles_grpo', 'slime_grpo') else 1
            supplied_gpus = colocated_workers if world == 2 else [gpu0, gpu0]
            optimized = 'policy_input_projection' if framework == 'skyrl_grpo' else 'composed_exact'
            for composition in ('baseline', optimized):
                with self.subTest(framework=framework, composition=composition), self.folder(
                    ['accounting', 'lifecycle', 'progress', 'metrics', 'evals']
                ) as directory:
                    monitor = LocalMonitor(directory, composition, 15)
                    monitor.start(framework, 2, world_size=world, gpus=supplied_gpus)
                    monitor.step(1, {'loss': 0.5, 'prompt': 'private', 'actor/pg_loss': 0.25, 'reward': 1.0})
                    monitor.telemetry.tick()
                    monitor.step(2, {'reward': 1.0, 'private/raw': [1, 2], 'grad_norm': 0.3})
                    monitor.finish()

                    registration = json.loads((directory / 'registration.json').read_bytes())
                    self.assertEqual(sorted(registration['consent_categories']), ['accounting', 'lifecycle'])
                    self.assertEqual(registration['declared_metric_ids'], [])
                    self.assertEqual(registration['declared_eval_ids'], [])
                    self.assertEqual(registration['mode'], 'profile')
                    self.assertEqual(registration['coverage'], 'trainer_observed')
                    self.assertEqual(registration['framework'], framework)
                    self.assertEqual(registration['world_size'], world)

                    rows = self.records(directory)
                    kinds = [row['kind'] for row in rows]
                    for forbidden in ('metrics', 'progress', 'heartbeat', 'eval'):
                        self.assertNotIn(forbidden, kinds)
                    for required in ('run_started', 'emitter_started', 'gpu_visibility', 'gpu_binding',
                                     'process_interval', 'run_ended'):
                        self.assertIn(required, kinds)

                    vis = next(x['body']['models'] for x in rows if x['kind'] == 'gpu_visibility')
                    self.assertEqual(vis, [{'model': 'h100_sxm5_80gb', 'count': world}])
                    bindings = [x['body']['gpus'] for x in rows if x['kind'] == 'gpu_binding']
                    self.assertEqual(len(bindings[0]), world)
                    self.assertEqual(len({g['gpu_key'] for g in bindings[0]}), world)
                    self.assertEqual(bindings[-1], [])

                    intervals = [x['body'] for x in rows if x['kind'] == 'process_interval']
                    self.assertGreaterEqual(len(intervals), 2)
                    self.assertIsNone(intervals[0]['end_utc_ns'])
                    self.assertIsNotNone(intervals[-1]['end_utc_ns'])
                    self.assertEqual(intervals[-1]['start_utc_ns'], intervals[0]['start_utc_ns'])
                    self.assertGreaterEqual(intervals[-1]['end_mono_ns'], intervals[-1]['start_mono_ns'])

                    self.assertEqual(rows[-1]['kind'], 'run_ended')
                    self.assertEqual(rows[-1]['body']['status'], 'completed')
                    self.assertEqual(rows[-1]['body']['completed_steps'], 2)
                    self.assertEqual(monitor.metadata()['bound_gpus'], world)
                    self.assertEqual(monitor.metadata()['errors'], 0)
                    self.assertNotIn('private', json.dumps(rows))
                    self.assertEqual(json.loads((directory / 'outbox-health.json').read_bytes())['writer'], 'closed')

    def test_failure_bounds_and_bad_consent_limit_reporting(self):
        for error, status, code in [
            (RuntimeError('customer secret'), 'failed', 'exception_python'),
            (KeyboardInterrupt(), 'stopped', 'signal'),
        ]:
            with self.subTest(status=status), self.folder(['accounting', 'lifecycle']) as directory:
                monitor = LocalMonitor(directory, 'composed_exact', 15)
                monitor.start('verl_ppo', 2)
                monitor.step(1)
                monitor.step(0)
                monitor.step(3)
                monitor.finish(error)
                rows = self.records(directory)
                terminal = rows[-1]['body']
                self.assertEqual((terminal['status'], terminal['completed_steps']), (status, 1))
                self.assertIsNone(terminal['executed_strategy'])
                self.assertEqual(next(x for x in rows if x['kind'] == 'failure')['body']['code'], code)
                self.assertNotIn('customer secret', json.dumps(rows))
        with self.folder(['not-a-category']) as directory:
            with patch('akavion._local_telemetry.Client.environment') as connection:
                monitor = LocalMonitor(directory, 'baseline', 15)
                monitor.start('trl_grpo', 1)
                monitor.finish()
                connection.assert_not_called()
            self.assertIsNone(monitor.telemetry)
            self.assertFalse(monitor.metadata()['enabled'])
            self.assertFalse(monitor.metadata()['usage_enabled'])
            self.assertIsNone(monitor.setup_error)
            self.assertEqual({path.name for path in directory.iterdir()}, {'telemetry-local.json'})
            diagnostic = json.loads((directory / 'telemetry-local.json').read_bytes())
            disabled = dict(enabled=False, usage_enabled=False, run_id=None,
                            usage_records=0, bound_gpus=0, errors=0)
            self.assertEqual({key: diagnostic[key] for key in disabled}, disabled)
        with self.folder(['accounting', 'lifecycle']) as directory:
            monitor = LocalMonitor(directory, 'baseline', 15)
            monitor.start('trl_grpo', 1, world_size=2)
            self.assertEqual(monitor.setup_error, 'unsupported_world_size')
            self.assertFalse((directory / 'registration.json').exists())

    def test_offline_reconnect_replay_and_duplicate_retry_preserve_original_intervals(self):
        org = '00000000-0000-4000-8000-000000000001'
        origin = 'https://example.invalid:443'
        gpu0 = ('GPU-99999999-2222-3333-4444-555555555555', 'NVIDIA H100 80GB HBM3', 80 * (1 << 30))
        with self.folder(['accounting', 'lifecycle']) as directory:
            os.environ.update(AKAVION_ENDPOINT=origin, AKAVION_ORG_ID=org)
            monitor = LocalMonitor(directory, 'policy_input_projection', 15)
            monitor.start('skyrl_grpo', 1, world_size=2, gpus=[gpu0])
            monitor.step(1)
            monitor.finish()
            original = self.records(directory)
            orig_intervals = [r['body'] for r in original if r['kind'] == 'process_interval']
            self.assertGreaterEqual(len(orig_intervals), 2)

            from unittest.mock import Mock
            receiver = Mock(origin=origin, org=org)
            receiver.register.side_effect = TransportError('telemetry_transport_failure')
            with self.assertRaises(TransportError):
                _telemetry.flush(directory, receiver, mode='live')
            # Strategy run_id and original interval timestamps remain untouched across outage.
            self.assertEqual(self.records(directory), original)

            time.sleep(0.05)
            receiver.register.side_effect = None
            replayed_batches = []

            def accept_with_duplicates(run_id, payload):
                self.assertEqual(run_id, monitor.metadata()['run_id'])
                rows = json.loads(payload)['records']
                replayed_batches.extend(rows)
                return json.dumps({
                    'results': [
                        dict(
                            emitter_id=row['emitter_id'],
                            seq=str(row['seq']),
                            result='duplicate' if idx == 0 else 'accepted',
                        )
                        for idx, row in enumerate(rows)
                    ]
                }).encode()

            receiver.events.side_effect = accept_with_duplicates
            receiver.health.return_value = b'{"status":"reported_through_close"}'
            counts = _telemetry.flush(directory, receiver, mode='live')
            self.assertEqual(counts['accepted'] + counts['duplicate'], len(original))
            self.assertEqual(counts['duplicate'], 1)
            self.assertEqual(self.records(directory), [])
            replayed_intervals = [r['body'] for r in replayed_batches if r['kind'] == 'process_interval']
            self.assertEqual(replayed_intervals, orig_intervals)

    def test_hosted_startup_access_verification_fallbacks(self):
        # Hosted selection still needs platform access. Local selection is independent.
        for adapter, selector in (('trl', 'team/s@1'),):
            with self.subTest(case='missing', adapter=adapter, selector=selector), self.folder() as directory:
                calls = []

                @akavion.optimize(strategy=selector, adapter=adapter, run_dir=directory / 'unused')
                def upstream_train(x, *, y=1):
                    self.assertIsNone(akavion.ACTIVE.get())
                    calls.append((x, y))
                    return ('upstream', x + y)

                buf = io.StringIO()
                with redirect_stderr(buf):
                    out = upstream_train(10, y=5)
                self.assertEqual(out, ('upstream', 15))
                self.assertEqual(calls, [(10, 5)])
                err_text = buf.getvalue()
                self.assertIn('\033[31m', err_text)
                self.assertIn('missing_credentials', err_text)
                self.assertIn('Akavion optimizations disabled', err_text)
                self.assertFalse((directory / 'unused').exists())

        # 2. Invalid token file, HTTP 401 rejected key, HTTP 403 forbidden, unreachable backend, and bounded timeout.
        status_code = [401]

        class AuthHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                code = status_code[0]
                raw = b'{"error":{"code":"invalid_api_key"}}' if code != 200 else b'{"items":[]}'
                self.send_response(code)
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = HTTPServer(('127.0.0.1', 0), AuthHandler)
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with self.folder() as directory:
                token = directory.parent / 'token'
                token.write_text('bad-token', encoding='ascii')
                token.chmod(0o600)
                os.environ.update(
                    AKAVION_ENDPOINT=f'http://127.0.0.1:{server.server_port}',
                    AKAVION_ORG_ID='00000000-0000-4000-8000-000000000001',
                    AKAVION_TOKEN_FILE=str(token),
                    AKAVION_DEV_LOOPBACK='1',
                )

                @akavion.optimize(strategy='team/s@1', adapter='trl')
                def fn_401():
                    return 'ran_upstream_401'

                buf401 = io.StringIO()
                with redirect_stderr(buf401):
                    self.assertEqual(fn_401(), 'ran_upstream_401')
                self.assertIn('api_key_rejected_http_401', buf401.getvalue())

                status_code[0] = 403
                buf403 = io.StringIO()
                with redirect_stderr(buf403):
                    self.assertEqual(fn_401(), 'ran_upstream_401')
                self.assertIn('organization_access_denied_http_403', buf403.getvalue())

                # Invalid token permissions (0644 instead of 0600) -> token_file_invalid
                token.chmod(0o644)
                buf_perm = io.StringIO()
                with redirect_stderr(buf_perm):
                    self.assertEqual(fn_401(), 'ran_upstream_401')
                self.assertIn('token_file_invalid', buf_perm.getvalue())
                token.chmod(0o600)

                # Hung TCP listener -> bounded verification_timeout
                hung_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                hung_sock.bind(('127.0.0.1', 0))
                hung_sock.listen(4)
                accepted_conns = []
                stop_hung = threading.Event()

                def accept_and_stall():
                    while not stop_hung.is_set():
                        try:
                            hung_sock.settimeout(0.2)
                            conn, _ = hung_sock.accept()
                            accepted_conns.append(conn)
                        except OSError:
                            pass

                stall_thread = threading.Thread(target=accept_and_stall, daemon=True)
                stall_thread.start()
                try:
                    os.environ['AKAVION_ENDPOINT'] = f'http://127.0.0.1:{hung_sock.getsockname()[1]}'
                    t0 = time.monotonic()
                    buf_to = io.StringIO()
                    with patch.object(_usage, 'STARTUP_VERIFY_SECONDS', 0.25), redirect_stderr(buf_to):
                        ok, client, reason = _usage.verify_startup_access(timeout_s=0.25)
                    elapsed = time.monotonic() - t0
                    self.assertFalse(ok)
                    self.assertIsNone(client)
                    self.assertEqual(reason, 'verification_timeout')
                    self.assertLess(elapsed, 2.0)
                    self.assertIn('verification_timeout', buf_to.getvalue())
                finally:
                    stop_hung.set()
                    for c in accepted_conns:
                        c.close()
                    hung_sock.close()
                    stall_thread.join(timeout=2)

                # Closed port -> backend_unreachable
                closed_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                closed_sock.bind(('127.0.0.1', 0))
                closed_port = closed_sock.getsockname()[1]
                closed_sock.close()
                os.environ['AKAVION_ENDPOINT'] = f'http://127.0.0.1:{closed_port}'
                buf_unreach = io.StringIO()
                with redirect_stderr(buf_unreach):
                    self.assertEqual(fn_401(), 'ran_upstream_401')
                self.assertIn('backend_unreachable', buf_unreach.getvalue())
        finally:
            server.shutdown()
            server.server_close()
            srv_thread.join(timeout=3)

    def test_configured_client_uploads_gpu_accounting_during_run_and_on_close(self):
        received, started = [], threading.Event()
        gpu0 = ('GPU-abcdef01-2345-6789-abcd-ef0123456789', 'NVIDIA H100 80GB HBM3', 80 * (1 << 30))

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                if self.headers.get('Authorization') != 'Bearer synthetic-test-token':
                    self.send_error(401)
                    return
                raw = b'{"items":[]}'
                self.send_response(200)
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def send(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if self.headers.get('Authorization') != 'Bearer synthetic-test-token':
                    self.send_error(401)
                    return
                if self.path.endswith('/events/batch'):
                    received.extend(body['records'])
                    started.set()
                    reply = dict(results=[dict(emitter_id=x['emitter_id'], seq=str(x['seq']), result='accepted')
                                          for x in body['records']])
                elif self.path.endswith('/health'):
                    reply = dict(status='reported_through_close' if body['writer'] == 'closed' else 'reported_partial')
                else:
                    reply = {}
                raw = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_PUT = do_POST = send

        server = HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with self.folder(['accounting', 'lifecycle'], offline=False) as directory:
                token = directory.parent / 'token'
                token.write_text('synthetic-test-token')
                token.chmod(0o600)
                os.environ.update(
                    AKAVION_ENDPOINT=f'http://127.0.0.1:{server.server_port}',
                    AKAVION_ORG_ID='00000000-0000-4000-8000-000000000001',
                    AKAVION_TOKEN_FILE=str(token),
                    AKAVION_DEV_LOOPBACK='1',
                )
                ok, client, reason = _usage.verify_startup_access()
                self.assertTrue(ok)
                self.assertIsNone(reason)
                monitor = LocalMonitor(directory, 'baseline', 15, client=client)
                monitor.start('trl_grpo', 2, gpus=[gpu0])
                self.assertTrue(started.wait(4), 'registration/events did not upload while run was active')
                self.assertFalse(monitor.finished)
                monitor.step(2, {'loss': 0.125})
                monitor.finish()
                kinds = [x['kind'] for x in received]
                self.assertIn('gpu_binding', kinds)
                self.assertIn('process_interval', kinds)
                self.assertNotIn('metrics', kinds)
                self.assertNotIn('progress', kinds)
                terminal = [x for x in received if x['kind'] == 'run_ended']
                self.assertEqual(len(terminal), 1)
                self.assertEqual(terminal[0]['body']['completed_steps'], 2)
                self.assertFalse(list((directory / 'outbox').glob('*/seg-*.jsonl')))
                self.assertEqual(monitor.metadata()['errors'], 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    @contextmanager
    def tracking(self):
        paths = ['verl', 'verl.trainer', 'verl.trainer.ppo', 'verl.trainer.ppo.v1',
                 'verl.trainer.ppo.v1.trainer_base', 'verl.utils', 'verl.utils.tracking']
        modules = {path: ModuleType(path) for path in paths}
        for path, module in modules.items():
            if '.' in path:
                parent, key = path.rsplit('.', 1)
                setattr(modules[parent], key, module)
        calls = []

        class Tracking:
            def __init__(self, project_name, experiment_name, **kwargs):
                calls.append(('init', project_name, experiment_name, kwargs))

            def log(self, data, step, backend=None):
                calls.append(('log', data, step, backend))
                return 'customer-result'

        base = modules[paths[4]]
        base.Tracking = modules['verl.utils.tracking'].Tracking = Tracking
        config = SimpleNamespace(trainer=SimpleNamespace(project_name='p', experiment_name='e',
            total_training_steps=2, nnodes=1, n_gpus_per_node=1))
        with patch.dict(sys.modules, modules):
            yield base, Tracking, config, calls

    def test_verl_preserves_backends_returns_restoration_and_observation_scope(self):
        with self.tracking() as (base, original, config, calls), self.folder() as directory:
            monitor = LocalMonitor(directory, 'baseline', 15)
            monitor.start('verl_ppo', 2)
            with self.assertRaisesRegex(RuntimeError, 'customer-failure'):
                with observe_verl_tracking(monitor, config):
                    other = base.Tracking('p', 'other')
                    tracked = base.Tracking(project_name='p', experiment_name='e', default_backend=['wandb', 'console'])
                    other.log({'timing_s/step': 1.0}, 2)
                    tracked.log({'validation/acc': 1.0}, 1)
                    self.assertEqual(monitor.completed, 0)
                    self.assertEqual(tracked.log({'timing_s/step': 1.0}, 1, ['wandb']), 'customer-result')
                    thread = threading.Thread(target=lambda: tracked.log({'timing_s/step': 1.0}, 2))
                    thread.start()
                    thread.join()
                    self.assertEqual(monitor.completed, 1)
                    with observe_verl_tracking(monitor, config):
                        self.assertEqual(monitor.errors, 1)
                    raise RuntimeError('customer-failure')
            self.assertIs(base.Tracking, original)
            self.assertEqual(len([x for x in calls if x[0] == 'log']), 4)
            self.assertEqual(calls[1][-1]['default_backend'], ['wandb', 'console'])
            with observe_verl_tracking(monitor, config):
                base.Tracking('p', 'e').log({'timing_s/step': 1.0}, 2)
            self.assertEqual(monitor.completed, 2)

    def test_unavailable_verl_observer_has_no_trainer_observed_registration(self):
        with self.tracking() as (base, original, config, _calls), self.folder(['accounting', 'lifecycle']) as directory:
            class CustomerTracking(original):
                pass

            base.Tracking = CustomerTracking
            monitor = LocalMonitor(directory, 'baseline', 15)
            with observe_verl_tracking(monitor, config):
                self.assertIs(base.Tracking, CustomerTracking)
            monitor.finish()
            self.assertFalse(monitor.metadata()['enabled'])
            self.assertEqual(monitor.setup_error, 'trainer_observer_unavailable')
            self.assertFalse((directory / 'registration.json').exists())


if __name__ == '__main__':
    unittest.main()
