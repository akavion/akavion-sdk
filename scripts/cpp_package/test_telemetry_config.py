"""Explicit consent, official OTel metrics and actual OTLP/HTTP exporter checks."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import importlib.util
import gzip
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
from uuid import UUID, uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
from akavion import _telemetry_config as config, telemetry
from akavion._token_usage import UsageSpool, flush_usage
from akavion._credentials import coordinator_environment

HAS_OTLP = importlib.util.find_spec('opentelemetry.exporter') is not None

ENV = {'AKAVION_TELEMETRY_ENABLED': 'true', 'AKAVION_TELEMETRY_CATEGORIES': 'lifecycle,accounting',
       'AKAVION_USAGE_ENABLED': 'true'}


class Consent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.root.chmod(0o700)
        self.env = patch.dict(os.environ, {**ENV, 'AKAVION_CONFIG_DIR': str(self.root / 'profile')}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_environment_grants_and_global_disables(self):
        self.assertEqual(config.categories(), {'lifecycle', 'accounting'})
        self.assertTrue(config.usage_enabled())
        for key, value in (('AKAVION_TELEMETRY_ENABLED', 'false'), ('OTEL_SDK_DISABLED', 'true'),
                           ('AKAVION_TELEMETRY_ENABLED', 'typo')):
            with self.subTest(key=key, value=value), patch.dict(os.environ, {key: value}):
                self.assertFalse(config.categories())
                self.assertFalse(config.usage_enabled())
        with patch.dict(os.environ, {'AKAVION_USAGE_ENABLED': 'false'}):
            self.assertTrue(config.categories())
            self.assertFalse(config.usage_enabled())
        for value in ('accounting', '', 'accounting,accounting', 'lifecycle,accounting,prompts'):
            with patch.dict(os.environ, {'AKAVION_TELEMETRY_CATEGORIES': value}):
                self.assertFalse(config.usage_enabled())

    def test_defaults_enable_categories_but_saved_withdrawal_remains_restrictive(self):
        os.environ.pop('AKAVION_TELEMETRY_CATEGORIES')
        os.environ.pop('AKAVION_USAGE_ENABLED')
        self.assertEqual(config.categories(), {'lifecycle', 'accounting'})
        consent = self.root / 'consent'
        consent.write_text(json.dumps({'schema':'akavion.telemetry-consent.v1','categories':['lifecycle','accounting']}))
        consent.chmod(0o600)
        usage = self.root / 'usage'
        usage.write_text(json.dumps({'schema':'akavion.usage-consent.v1','enabled':True}))
        usage.chmod(0o600)
        os.environ.update(AKAVION_CONSENT_FILE=str(consent), AKAVION_USAGE_CONSENT_FILE=str(usage))
        self.assertTrue(config.usage_enabled())
        os.environ.update(ENV)
        usage.write_text(json.dumps({'schema':'akavion.usage-consent.v1','enabled':False}))
        self.assertFalse(config.usage_enabled())
        usage.unlink()
        self.assertFalse(config.usage_enabled())
        consent.unlink()
        self.assertFalse(config.categories())

    def test_coordinator_controls_forward_and_dominate_actor_overrides(self):
        os.environ.update(OTEL_SDK_DISABLED='true', OTEL_EXPORTER_OTLP_ENDPOINT='http://localhost:4318')
        parent = coordinator_environment()
        for key in (*ENV, 'OTEL_SDK_DISABLED', 'OTEL_EXPORTER_OTLP_ENDPOINT'):
            self.assertEqual(parent[key], os.environ[key])
        child = config.merge_worker_environment(parent, {'OTEL_SDK_DISABLED':'false',
            'AKAVION_TELEMETRY_ENABLED':'false', 'CUSTOMER_SETTING':'preserved'})
        self.assertEqual(child['OTEL_SDK_DISABLED'], 'true')
        self.assertEqual(child['CUSTOMER_SETTING'], 'preserved')
        self.assertEqual(child['AKAVION_TELEMETRY_ENABLED'], 'false')
        for parent, child in (({'AKAVION_USAGE_ENABLED':'false'}, {'AKAVION_USAGE_ENABLED':'true'}),
                              ({'AKAVION_USAGE_ENABLED':'true'}, {'AKAVION_USAGE_ENABLED':'false'})):
            self.assertEqual(config.merge_worker_environment(parent, child)['AKAVION_USAGE_ENABLED'], 'false')
        self.assertEqual(config.merge_worker_environment(
            {'AKAVION_TELEMETRY_CATEGORIES':'lifecycle,accounting'},
            {'AKAVION_TELEMETRY_CATEGORIES':'lifecycle'})['AKAVION_TELEMETRY_CATEGORIES'], 'lifecycle')
        for malformed in (None, 7, []):
            self.assertEqual(config.merge_worker_environment(
                {'AKAVION_TELEMETRY_CATEGORIES':'lifecycle,accounting'},
                {'AKAVION_TELEMETRY_CATEGORIES':malformed})['AKAVION_TELEMETRY_CATEGORIES'], '')
        os.environ['OTEL_EXPORTER_OTLP_HEADERS'] = 'authorization=private-test-value'
        os.environ['OTEL_EXPORTER_OTLP_METRICS_HEADERS'] = 'x-key=private-test-value'
        forwarded = coordinator_environment()
        self.assertNotIn('OTEL_EXPORTER_OTLP_HEADERS', forwarded)
        self.assertNotIn('OTEL_EXPORTER_OTLP_METRICS_HEADERS', forwarded)


class Metrics(Consent):
    def setUp(self):
        super().setUp()
        # Legacy provider/transport checks are fully offline. Cadence and real
        # default sender lifecycle are exercised by the dedicated analytics suite.
        from akavion import _anonymous_telemetry as anonymous
        starter = patch.object(anonymous, '_start')
        starter.start()
        self.addCleanup(starter.stop)
        self.addCleanup(lambda: anonymous._PENDING.clear())
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader
        from opentelemetry.sdk.resources import Resource
        self.reader = InMemoryMetricReader()
        self.provider = MeterProvider(metric_readers=[self.reader], resource=Resource({}), shutdown_on_exit=False)
        self.addCleanup(self.provider.shutdown)
        previous = telemetry._PROVIDER
        self.addCleanup(setattr, telemetry, '_PROVIDER', previous)
        telemetry.configure(meter_provider=self.provider)

    def points(self):
        data = self.reader.get_metrics_data()
        if data is None:
            return {}
        return {m.name: sum(p.value for p in m.data.data_points)
                for r in data.resource_metrics for s in r.scope_metrics for m in s.metrics}

    def test_real_metrics_cover_lifecycle_gpu_but_exclude_usage_with_finite_labels(self):
        run = telemetry.Run('trl_grpo')
        run.event('run_started', {})
        run.event('gpu_binding', {'gpus':[{},{}]})
        run.event('process_interval', {'start_mono_ns':0, 'end_mono_ns':None}, mono_ns=1_000_000_000)
        run.event('process_interval', {'start_mono_ns':0, 'end_mono_ns':2_000_000_000})
        run.usage({'input_tokens':7, 'requests':1})
        run.event('run_ended', {})
        points = self.points()
        self.assertEqual(points['akavion.runs'], 2)
        self.assertEqual(points['akavion.gpu.process.duration'], 4)
        self.assertFalse(any(name.startswith('akavion.inference.') for name in points))
        with patch.dict(os.environ, {'OTEL_SDK_DISABLED':'true'}):
            run.usage({'input_tokens':100})
            run.event('run_started', {})
        self.assertEqual(self.points(), points)
        data = self.reader.get_metrics_data()
        for r in data.resource_metrics:
            self.assertEqual(dict(r.resource.attributes), {})
            for s in r.scope_metrics:
                for metric in s.metrics:
                    for point in metric.data.data_points:
                        self.assertLessEqual(set(point.attributes), {'framework','phase'})

    @unittest.skipIf(os.name == 'nt', 'durable training outbox requires the supported POSIX runtime')
    def test_durable_new_identity_counts_once_and_disabled_replay_is_silent(self):
        authenticated = patch('akavion._telemetry_config.dashboard_configured', return_value=True)
        authenticated.start()
        self.addCleanup(authenticated.stop)
        run = telemetry.Run('inference')
        spool = UsageSpool(self.root, str(uuid4()), 'inference', str(uuid4()), observe=run.usage)
        first = spool.record({'input_tokens':7}, observation_id='same')
        self.assertEqual(spool.record({'input_tokens':7}, observation_id='same'), first)
        self.assertFalse(any(name.startswith('akavion.inference.') for name in self.points()))
        client = Mock()
        with patch.dict(os.environ, {'OTEL_SDK_DISABLED':'true'}):
            self.assertEqual(flush_usage(self.root, client), 0)
            self.assertIsNone(spool.record({'input_tokens':100}, observation_id='new'))
        client.register.assert_not_called()
        client.upload_usage.assert_not_called()
        self.assertFalse(any(name.startswith('akavion.inference.') for name in self.points()))

    def test_injected_provider_is_not_shutdown_or_global_provider(self):
        from opentelemetry.metrics import get_meter_provider
        before = get_meter_provider()
        run = telemetry.Run('trl_grpo')
        with patch.object(self.provider, 'shutdown') as shutdown:
            run.close(time.monotonic() + 0.05)
        shutdown.assert_not_called()
        self.assertIs(get_meter_provider(), before)

    def test_default_json_collector_and_bad_configuration_is_isolated(self):
        telemetry._PROVIDER = None
        with patch('akavion.telemetry._exporter', wraps=telemetry._exporter) as exporter:
            run = telemetry.Run('inference')
            self.assertEqual(run.errors, 0)
            run.close(time.monotonic() + 0.2)
            exporter.assert_not_called()
        with patch.dict(os.environ, {'OTEL_EXPORTER_OTLP_ENDPOINT':'https://user:password@example.invalid'}):
            run = telemetry.Run('inference')
            self.assertEqual(run.errors, 1)
            self.assertIsNone(run.provider)

    def test_owned_provider_disables_trace_exemplars(self):
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader
        from opentelemetry.trace import SpanContext, NonRecordingSpan, TraceFlags, use_span
        reader = InMemoryMetricReader()
        telemetry._PROVIDER = None
        with patch('akavion.telemetry._exporter', return_value=Mock()), patch(
                'opentelemetry.sdk.metrics.export.PeriodicExportingMetricReader', return_value=reader):
            run = telemetry.Run('inference')
        context = SpanContext(123, 456, False, TraceFlags(TraceFlags.SAMPLED))
        with use_span(NonRecordingSpan(context)):
            run.usage({'input_tokens':7})
            run.event('run_started', {})
        data = reader.get_metrics_data()
        for resource in data.resource_metrics:
            for scope in resource.scope_metrics:
                for metric in scope.metrics:
                    for point in metric.data.data_points:
                        self.assertFalse(point.exemplars)
        run.close(time.monotonic()+0.2)

    def test_invalid_file_is_diagnosed_and_warnings_are_sanitized(self):
        bad = self.root / 'bad-consent'
        bad.write_text('bad-json-synthetic')
        bad.chmod(0o600)
        with patch.dict(os.environ, {'AKAVION_CONSENT_FILE':str(bad)}):
            self.assertFalse(config.categories())
            with self.assertRaisesRegex(ValueError, 'invalid_consent'):
                config.categories(strict=True)
        import io
        from contextlib import redirect_stderr
        telemetry._PROVIDER = None
        with patch.dict(os.environ, {'OTEL_EXPORTER_OTLP_ENDPOINT':'https://secret@example.invalid',
                                     'OTEL_EXPORTER_OTLP_PROTOCOL':'unsupported'}):
            with patch.object(telemetry, '_WARNED', set()), redirect_stderr(io.StringIO()) as warning:
                first = telemetry.Run('inference')
                second = telemetry.Run('inference')
            self.assertEqual(first.reason, 'unsupported_otlp_protocol')
            self.assertEqual(second.reason, first.reason)
            self.assertEqual(warning.getvalue().count('unsupported_otlp_protocol'), 1)
            self.assertNotIn('secret', warning.getvalue())
            self.assertNotIn('example.invalid', warning.getvalue())
        with patch.dict(os.environ, {'OTEL_METRICS_EXPORTER': 'otlp'}), patch.object(telemetry, '_WARNED', set()), patch('akavion.telemetry._exporter',
                side_effect=ModuleNotFoundError('synthetic-private-detail', name='opentelemetry.exporter')), \
                redirect_stderr(io.StringIO()) as warning:
            missing = telemetry.Run('inference')
        self.assertEqual(missing.reason, 'missing_otlp_extra')
        self.assertNotIn('synthetic-private-detail', warning.getvalue())

    @unittest.skipUnless(HAS_OTLP, 'optional OTLP/protobuf exporter not installed')
    def test_final_metrics_export_before_blocked_dashboard_upload(self):
        from akavion._telemetry import Telemetry
        from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import ExportMetricsServiceRequest
        received = []
        ready = threading.Event()
        release = threading.Event()
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass
            def do_POST(self):
                received.append(ExportMetricsServiceRequest.FromString(
                    self.rfile.read(int(self.headers['Content-Length']))))
                self.send_response(200)
                self.send_header('Content-Length','0')
                self.end_headers()
                ready.set()
        server = HTTPServer(('127.0.0.1',0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        telemetry._PROVIDER = None
        with patch.dict(os.environ, {'OTEL_EXPORTER_OTLP_ENDPOINT':f'http://127.0.0.1:{server.server_port}',
                                     'OTEL_METRIC_EXPORT_INTERVAL':'3600000'}):
            run = telemetry.Run('inference')
            self.assertEqual(run.errors, 0)
            run.event('run_started', {})
            run.event('gpu_binding', {'gpus':[{}]})
            # Exercise the real final-sealing method; only native IO/dashboard
            # transport are fixture boundaries, not OTel collection or export.
            target = Telemetry.__new__(Telemetry)
            target.lock = threading.RLock()
            target.finalized = False
            target.registration_bytes = b'fixture'
            target.phase = 'training'
            target.completed = 2
            target.binding_start = (0,0)
            target.errors = 0
            target.otel = run
            target.set_phase = Mock()
            target.tick = Mock()
            target._snapshot_drops = Mock()
            target._write_health = Mock()
            target._upload_final = lambda deadline: release.wait(2)
            target.emit = lambda kind, body: run.event(kind, body)
            deadline = time.monotonic()+0.75
            with patch('akavion._telemetry.clock', return_value=(1_000_000_000,1_000_000_000)):
                finalizer = threading.Thread(target=target._finalize,
                    args=({'status':'completed'},None,None,deadline), daemon=True)
                finalizer.start()
                try:
                    self.assertTrue(ready.wait(0.65), 'OTLP shutdown waited behind dashboard upload')
                    self.assertTrue(finalizer.is_alive(), 'fixture dashboard upload did not block')
                    points = {m.name: list(m.sum.data_points) for r in received[0].resource_metrics
                              for scope in r.scope_metrics for m in scope.metrics}
                    self.assertEqual(sum(p.as_int for p in points['akavion.runs']),2)
                    self.assertEqual(sum(p.as_double for p in points['akavion.gpu.process.duration']),1)
                finally:
                    release.set()
                    finalizer.join(1)
                    run.wait(deadline)

    def test_heartbeat_is_an_event_not_a_consent_category(self):
        os.environ.pop('AKAVION_TELEMETRY_CATEGORIES')
        path = self.root / 'consent-vocabulary'
        os.environ['AKAVION_CONSENT_FILE'] = str(path)
        valid = ['planning', 'lifecycle', 'accounting', 'progress', 'metrics', 'evals']
        for categories in (valid, ['heartbeat'], ['lifecycle', 'accounting', 'heartbeat']):
            path.write_text(json.dumps({'schema': 'akavion.telemetry-consent.v1', 'categories': categories}))
            path.chmod(0o600)
            if categories == valid:
                self.assertEqual(config.categories(strict=True), set(valid))
            else:
                with self.assertRaisesRegex(ValueError, 'invalid_consent'):
                    config.categories(strict=True)
                self.assertFalse(config.categories())

    def test_native_and_stdlib_consent_corpus_when_native_available(self):
        from akavion_runtime import native
        from akavion_runtime.status import Refusal
        try:
            module = native.module()
        except Refusal:
            self.skipTest('native extension absent: consent parser differential requires installed native SDK')
        os.environ.pop('AKAVION_TELEMETRY_CATEGORIES')
        path = self.root / 'native-consent'
        os.environ['AKAVION_CONSENT_FILE'] = str(path)
        cases = [dict(schema='akavion.telemetry-consent.v1', categories=value)
                 for value in ([], ['lifecycle'], ['lifecycle','accounting'],
                               ['planning','progress','metrics','evals'],
                               ['planning','lifecycle','accounting','progress','metrics','evals'],
                               ['heartbeat'], ['lifecycle','accounting','heartbeat'],
                               ['accounting','accounting'], ['prompt'], [True])]
        cases += [{}, dict(schema='bad',categories=[])]
        for value in cases:
            raw = json.dumps(value).encode()
            path.write_bytes(raw)
            path.chmod(0o600)
            try:
                expected = frozenset(module.parse_consent(raw))
            except (Refusal, ValueError, TypeError):
                with self.assertRaises(ValueError):
                    config.categories(strict=True)
            else:
                self.assertEqual(config.categories(strict=True), expected)

    @unittest.skipUnless(HAS_OTLP, 'optional OTLP/protobuf exporter not installed')
    def test_http_transport_refuses_redirects_and_oversize_requests(self):
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader, MetricExportResult
        from opentelemetry.sdk.resources import Resource
        observed = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass
            def do_POST(self):
                observed.append((self.path, len(self.rfile.read(int(self.headers['Content-Length'])))))
                self.send_response(307)
                self.send_header('Location', '/unapproved')
                self.send_header('Content-Length', '0')
                self.end_headers()
        server = HTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with patch.dict(os.environ, {'OTEL_EXPORTER_OTLP_METRICS_ENDPOINT':
                f'http://127.0.0.1:{server.server_port}/v1/metrics'}):
            exporter = telemetry._exporter()
            self.addCleanup(exporter.shutdown)
            for large in (False, True):
                reader = InMemoryMetricReader()
                provider = MeterProvider(metric_readers=[reader], shutdown_on_exit=False,
                    resource=Resource({'service.name': 'x' * 70000 if large else 'test'}))
                self.addCleanup(provider.shutdown)
                provider.get_meter('test').create_counter('akavion.runs').add(1, {'framework': 'inference', 'phase': 'started'})
                with self.assertLogs('opentelemetry.exporter', level='ERROR'):
                    result = exporter.export(reader.get_metrics_data())
                self.assertEqual(result, MetricExportResult.FAILURE)
            self.assertEqual(len(observed), 1)
            self.assertEqual(observed[0][0], '/v1/metrics')
            self.assertLess(observed[0][1], 65536)

    @unittest.skipUnless(HAS_OTLP, 'optional OTLP/protobuf exporter not installed')
    def test_official_http_exporter_sends_only_explicit_headers_and_safe_resource(self):
        from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import ExportMetricsServiceRequest
        observed = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass
            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                if self.headers.get('Content-Encoding') == 'gzip':
                    body = gzip.decompress(body)
                observed.append((self.path, dict(self.headers), body))
                self.send_response(200)
                self.send_header('Content-Length','0')
                self.end_headers()
        server = HTTPServer(('127.0.0.1',0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        telemetry._PROVIDER = None
        with patch.dict(os.environ, {'OTEL_EXPORTER_OTLP_ENDPOINT':f'http://127.0.0.1:{server.server_port}',
                'OTEL_EXPORTER_OTLP_HEADERS':'authorization=must-not-inherit',
                'OTEL_EXPORTER_OTLP_METRICS_HEADERS':'x-test=collector-only',
                'OTEL_EXPORTER_OTLP_COMPRESSION':'deflate', 'OTEL_EXPORTER_OTLP_METRICS_COMPRESSION':'gzip',
                'OTEL_METRIC_EXPORT_INTERVAL':'3600000'}):
            run = telemetry.Run('inference')
            self.assertEqual(run.errors, 0)
            run.usage({'input_tokens':9})
            run.event('run_started', {})
            run.provider.force_flush(timeout_millis=2000)
            if hasattr(os, 'fork'):
                before = len(observed)
                child = os.fork()
                if child == 0:
                    try:
                        run.provider.force_flush(timeout_millis=500)
                        time.sleep(0.15)
                        os._exit(0)
                    except BaseException:
                        os._exit(7)
                _, status = os.waitpid(child, 0)
                self.assertEqual(os.waitstatus_to_exitcode(status), 0)
                self.assertEqual(len(observed), before, 'inherited child exporter sent parent metrics/credentials')
            with patch.dict(os.environ, {'AKAVION_USAGE_ENABLED':'false'}):
                run.provider.force_flush(timeout_millis=2000)
                filtered = ExportMetricsServiceRequest.FromString(observed[-1][2])
                self.assertFalse(any(m.name.startswith('akavion.inference.') for r in filtered.resource_metrics
                    for s in r.scope_metrics for m in s.metrics))
            with patch.dict(os.environ, {'OTEL_SDK_DISABLED':'true'}):
                before = len(observed)
                run.provider.force_flush(timeout_millis=2000)
                self.assertEqual(len(observed), before)
            run.close(time.monotonic()+1)
            other = telemetry.Run('inference')
            self.assertEqual(other.errors, 0)
            other.usage({'input_tokens':3})
            other.event('run_started', {})
            other.provider.force_flush(timeout_millis=2000)
            other.close(time.monotonic()+1)
        self.assertGreaterEqual(len(observed), 2)
        path, headers, body = observed[0]
        self.assertEqual(path, '/v1/metrics')
        self.assertEqual(headers.get('x-test'), 'collector-only')
        self.assertEqual(headers.get('content-encoding'), 'gzip')
        self.assertNotIn('Authorization',headers)
        message = ExportMetricsServiceRequest.FromString(body)
        resources = [{x.key: x.value.string_value for x in resource.resource.attributes}
                     for resource in message.resource_metrics]
        self.assertEqual(set(resources[0]), {'service.name', 'service.instance.id'})
        self.assertEqual(UUID(resources[0]['service.instance.id']).version, 4)
        self.assertEqual(resources[0]['service.name'], 'akavion-sdk')
        self.assertNotIn(b'AKAVION_TOKEN_FILE',body)
        all_resources = [{x.key: x.value.string_value for x in resource.resource.attributes}
            for _, _, payload in observed
            for resource in ExportMetricsServiceRequest.FromString(payload).resource_metrics]
        self.assertEqual({resource['service.name'] for resource in all_resources}, {'akavion-sdk'})
        instance_ids = {resource['service.instance.id'] for resource in all_resources}
        self.assertEqual(len(instance_ids), 2)
        self.assertTrue(all(UUID(identity).version == 4 for identity in instance_ids))


if __name__ == '__main__':
    unittest.main()
