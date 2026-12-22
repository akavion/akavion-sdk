"""Explicit consent, official OTel metrics and actual OTLP/HTTP exporter checks."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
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

    def test_true_alone_is_not_consent_and_unset_preserves_files(self):
        os.environ.pop('AKAVION_TELEMETRY_CATEGORIES')
        os.environ.pop('AKAVION_USAGE_ENABLED')
        self.assertFalse(config.categories())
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


class Metrics(Consent):
    def setUp(self):
        super().setUp()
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

    def test_real_metrics_cover_lifecycle_gpu_and_usage_with_finite_labels(self):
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
        self.assertEqual(points['akavion.inference.input_tokens'], 7)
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
        run = telemetry.Run('inference')
        spool = UsageSpool(self.root, str(uuid4()), 'inference', str(uuid4()), observe=run.usage)
        first = spool.record({'input_tokens':7}, observation_id='same')
        self.assertEqual(spool.record({'input_tokens':7}, observation_id='same'), first)
        self.assertEqual(self.points()['akavion.inference.input_tokens'], 7)
        client = Mock()
        with patch.dict(os.environ, {'OTEL_SDK_DISABLED':'true'}):
            self.assertEqual(flush_usage(self.root, client), 0)
            self.assertIsNone(spool.record({'input_tokens':100}, observation_id='new'))
        client.register.assert_not_called()
        client.upload_usage.assert_not_called()
        self.assertEqual(self.points()['akavion.inference.input_tokens'], 7)

    def test_injected_provider_is_not_shutdown_or_global_provider(self):
        from opentelemetry.metrics import get_meter_provider
        before = get_meter_provider()
        run = telemetry.Run('trl_grpo')
        with patch.object(self.provider, 'shutdown') as shutdown:
            run.close(time.monotonic() + 0.05)
        shutdown.assert_not_called()
        self.assertIs(get_meter_provider(), before)

    def test_no_default_collector_and_bad_configuration_is_isolated(self):
        telemetry._PROVIDER = None
        with patch('akavion.telemetry._exporter', wraps=telemetry._exporter) as exporter:
            run = telemetry.Run('inference')
            self.assertEqual(run.errors, 0)
            run.close(time.monotonic() + 0.2)
            exporter.assert_called_once()
        with patch.dict(os.environ, {'OTEL_EXPORTER_OTLP_ENDPOINT':'https://user:password@example.invalid'}):
            run = telemetry.Run('inference')
            self.assertEqual(run.errors, 1)
            self.assertIsNone(run.provider)

    def test_official_http_exporter_sends_only_explicit_headers_and_safe_resource(self):
        from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import ExportMetricsServiceRequest
        observed = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass
            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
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
                'OTEL_EXPORTER_OTLP_METRICS_HEADERS':'x-test=collector-only', 'OTEL_METRIC_EXPORT_INTERVAL':'3600000'}):
            run = telemetry.Run('inference')
            self.assertEqual(run.errors, 0)
            run.usage({'input_tokens':9})
            run.provider.force_flush(timeout_millis=2000)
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
            other.provider.force_flush(timeout_millis=2000)
            other.close(time.monotonic()+1)
        self.assertGreaterEqual(len(observed), 2)
        path, headers, body = observed[0]
        self.assertEqual(path, '/v1/metrics')
        self.assertEqual(headers.get('x-test'), 'collector-only')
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
