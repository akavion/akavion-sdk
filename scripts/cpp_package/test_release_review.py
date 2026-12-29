"""Release-review regressions: withdrawal, metadata, routing and metric snapshots."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
from akavion import _anonymous_telemetry as analytics, _telemetry_config as config, telemetry
from akavion._local_telemetry import LocalMonitor


class ReleaseReview(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.root.chmod(0o700)
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith(('AKAVION_', 'OTEL_'))}
        environment['AKAVION_CONFIG_DIR'] = str(self.root / 'profile')
        for guard in (patch.dict(os.environ, environment, clear=True),
                      patch.object(analytics, '_start'), patch.object(analytics, '_STARTED', False),
                      patch.object(analytics, '_send'), patch.object(telemetry, '_PROVIDER', None)):
            guard.start()
            self.addCleanup(guard.stop)
        analytics._PENDING.clear()
        self.addCleanup(lambda: analytics._PENDING.clear())

    def test_empty_file_overrides_fail_closed_including_saved_connection(self):
        from akavion._credentials import sign_in
        with patch('akavion._transport.Client.verify_access'):
            sign_in('https://api.example.invalid', str(uuid4()), 'synthetic-review-token',
                    gpu_accounting=True, usage=True)
        self.assertTrue(config.categories())
        for value in ('', ' ', '\t\n'):
            with self.subTest(value=value), patch.dict(os.environ, {'AKAVION_CONSENT_FILE': value}):
                self.assertFalse(config.categories())
                self.assertFalse(config.category_enabled('hardware'))
                self.assertFalse(config.usage_enabled())
                with self.assertRaisesRegex(ValueError, 'invalid_consent'):
                    config.categories(strict=True)
            with patch.dict(os.environ, {'AKAVION_USAGE_CONSENT_FILE': value}):
                self.assertTrue(config.categories())
                self.assertFalse(config.usage_enabled())
                with self.assertRaisesRegex(ValueError, 'invalid_consent'):
                    config.usage_enabled(strict=True)
        with self.assertRaisesRegex(ValueError, 'invalid_consent'):
            config.categories('', strict=True)

    @unittest.skipIf(os.name == 'nt', 'native execution summaries use the supported POSIX file writer')
    def test_unsigned_completion_metadata_survives_in_existing_execution_directory(self):
        directory = self.root / 'execution'
        directory.mkdir(mode=0o700)
        monitor = LocalMonitor(directory, 'baseline', 60)
        with patch('akavion._local_telemetry.discover_gpus', return_value=[]):
            monitor.start('verl_ppo', 2, world_size=1)
        monitor.step(2)
        monitor.finish()
        record = json.loads((directory / 'telemetry-local.json').read_bytes())
        self.assertEqual(record['completed_steps'], 2)
        self.assertFalse(record['usage_enabled'])
        self.assertIsNone(record['run_id'])
        self.assertFalse((directory / 'outbox').exists())
        self.assertFalse((directory / 'usage').exists())
        self.assertFalse((directory / 'registration.json').exists())

    def test_cpu_run_has_no_gpu_duration_measurement(self):
        run = telemetry.Run('trl_grpo')
        self.addCleanup(lambda: run.close(time.monotonic() + 1))
        run.event('run_started', {})
        run.event('process_interval', {'start_mono_ns': 0, 'end_mono_ns': 1_000_000_000})
        run.provider.force_flush()
        self.assertNotIn('akavion.gpu.process.duration', json.dumps(analytics.preview()['payloads']))

    def test_status_and_preview_show_effective_custom_none_and_default_routing(self):
        from akavion._control_cli import main
        cases = [
            ({}, 'akavion', analytics.ENDPOINT, 900),
            ({'OTEL_METRIC_EXPORT_INTERVAL': '1800000'}, 'akavion', analytics.ENDPOINT, 1800),
            ({'OTEL_METRICS_EXPORTER': 'none'}, 'none', None, None),
            ({'OTEL_EXPORTER_OTLP_ENDPOINT': 'https://collector.example.invalid',
              'OTEL_METRIC_EXPORT_INTERVAL': '250'}, 'custom_collector',
             'https://collector.example.invalid/v1/metrics', 0.25),
            ({'OTEL_EXPORTER_OTLP_METRICS_ENDPOINT': 'https://collector.example.invalid/custom'},
             'custom_collector', 'https://collector.example.invalid/custom', 900),
            ({'OTEL_EXPORTER_OTLP_ENDPOINT': 'https://private:secret@collector.example.invalid'},
             'invalid', None, None),
        ]
        for environment, destination, endpoint, interval in cases:
            with self.subTest(environment=environment), patch.dict(os.environ, environment):
                values = []
                for command in ('status', 'preview'):
                    with redirect_stdout(io.StringIO()) as output:
                        self.assertEqual(main(['telemetry', command]), 0)
                    result = json.loads(output.getvalue())
                    self.assertNotIn('secret', output.getvalue())
                    values.append((result['analytics_destination'], result['endpoint'], result['interval_seconds']))
                self.assertEqual(values, [(destination, endpoint, interval)] * 2)
        with patch.object(telemetry, '_PROVIDER', object()):
            self.assertEqual(analytics.effective_export()['analytics_destination'], 'application_provider')
            self.assertIsNone(analytics.effective_export()['endpoint'])

    def test_status_and_runtime_share_owned_collector_validation(self):
        endpoint = {'OTEL_EXPORTER_OTLP_ENDPOINT': 'https://collector.example.invalid'}
        cases = [
            ({'OTEL_SERVICE_NAME': ''}, 'invalid_otel_service_name'),
            ({'OTEL_EXPORTER_OTLP_PROTOCOL': 'grpc'}, 'unsupported_otlp_protocol'),
            ({'OTEL_EXPORTER_OTLP_COMPRESSION': 'invalid'}, 'unsupported_otlp_compression'),
            ({'OTEL_EXPORTER_OTLP_TIMEOUT': 'nan'}, 'invalid_otel_configuration'),
            ({'OTEL_EXPORTER_OTLP_HEADERS': 'Host=secret-review'}, 'invalid_otlp_headers'),
        ]
        with patch.object(telemetry, '_WARNED', set()):
            for environment, expected in cases:
                with self.subTest(expected=expected), patch.dict(os.environ, {**endpoint, **environment}):
                    selected = analytics.effective_export()
                    self.assertEqual(selected['analytics_destination'], 'invalid')
                    self.assertEqual(selected['configuration_error'], expected)
                    self.assertNotIn('secret-review', json.dumps(selected))
                    run = telemetry.Run('trl_grpo')
                    self.assertIsNone(run.provider)
                    self.assertEqual(run.reason, expected)

    def test_new_nonempty_binding_discards_unknown_prior_memory(self):
        run = telemetry.Run('trl_grpo')
        self.addCleanup(lambda: run.close(time.monotonic() + 1))
        run.event('gpu_binding', {'gpus': [{'model': 'H100', 'memory_gib': 80}]})
        self.assertEqual(run.hardware['gpu.memory_gib'], 80)
        run.event('gpu_binding', {'gpus': [{'model': 'H200'}]})
        self.assertEqual(run.hardware['gpu.model'], 'H200')
        self.assertNotIn('gpu.memory_gib', run.hardware)

    @unittest.skipIf(os.name == 'nt', 'native execution summaries use POSIX directories')
    def test_unsigned_summary_does_not_follow_directory_symlink(self):
        target, linked = self.root / 'target', self.root / 'linked'
        target.mkdir(mode=0o700)
        linked.symlink_to(target, target_is_directory=True)
        with patch.dict(os.environ, {'AKAVION_TELEMETRY_ENABLED': 'false'}):
            monitor = LocalMonitor(linked, 'baseline', 60)
            monitor.start('trl_grpo', 1)
            monitor.step(1)
            monitor.finish()
        self.assertEqual(list(target.iterdir()), [])

    @staticmethod
    def data(start, end):
        point = SimpleNamespace(attributes={'framework': 'trl_grpo', 'phase': 'started'},
                                start_time_unix_nano=start, time_unix_nano=end, value=1)
        metric = SimpleNamespace(name='akavion.runs', unit='{run}',
                                 data=SimpleNamespace(data_points=[point]))
        return SimpleNamespace(resource_metrics=[SimpleNamespace(
            scope_metrics=[SimpleNamespace(metrics=[metric])])])

    def test_out_of_order_exports_preserve_enclosing_time_window(self):
        exporter = analytics.exporter({})
        exporter.export(self.data(50, 80))
        exporter.export(self.data(10, 20))
        point = analytics.preview()['payloads'][0]['resourceMetrics'][0]['scopeMetrics'][0]['metrics'][0]['sum']['dataPoints'][0]
        self.assertEqual((point['startTimeUnixNano'], point['timeUnixNano'], point['asInt']), ('10', '80', '2'))

    def test_export_waits_for_consistent_hardware_snapshot(self):
        hardware = {'gpu.model': 'A100', 'gpu.count': 2, 'gpu.memory_gib': 40}
        lock, entered, finished = threading.Lock(), threading.Event(), threading.Event()
        exporter = analytics.exporter(hardware, hardware_lock=lock)
        original = analytics._resource
        failures = []
        def snapshot(*args):
            entered.set()
            return original(*args)
        def export():
            try:
                exporter.export(self.data(10, 20))
            except Exception as error:
                failures.append(error)
            finally:
                finished.set()
        with patch.object(analytics, '_resource', side_effect=snapshot):
            with lock:
                thread = threading.Thread(target=export, daemon=True)
                thread.start()
                self.assertTrue(entered.wait(2))
                hardware.update({'gpu.model': 'H100', 'gpu.count': 1, 'gpu.memory_gib': 80})
                self.assertFalse(finished.is_set())
            thread.join(2)
            self.assertFalse(thread.is_alive())
        self.assertFalse(failures)
        resource = analytics.preview()['payloads'][0]['resourceMetrics'][0]['resource']['attributes']
        values = {item['key']: item['value'] for item in resource}
        self.assertEqual(values['gpu.model'], {'stringValue': 'H100'})
        self.assertEqual(values['gpu.memory_gib'], {'intValue': '80'})

    def test_unknown_memory_and_l40_are_not_invented_as_l4_eight_gib(self):
        for model in ('NVIDIA L40', 'NVIDIA L40S'):
            attributes = analytics.hardware_attributes([{'model': model}], 1)
            self.assertEqual(attributes['gpu.model'], 'other')
            self.assertNotIn('gpu.memory_gib', attributes)
        self.assertEqual(analytics.hardware_attributes([{'model': 'nvidia_l4', 'memory_gib': 24}], 1)['gpu.model'], 'L4')

    @unittest.skipIf(os.name == 'nt', 'POSIX profile directory custody')
    def test_saved_choice_checks_profile_directory_privacy(self):
        from akavion._credentials import sign_in
        with patch('akavion._transport.Client.verify_access'):
            sign_in('https://api.example.invalid', str(uuid4()), 'synthetic-review-token',
                    gpu_accounting=True, usage=True)
        directory = Path(os.environ['AKAVION_CONFIG_DIR'])
        directory.chmod(0o755)
        self.addCleanup(directory.chmod, 0o700)
        self.assertFalse(config.categories())
        self.assertFalse(config.category_enabled('hardware'))


if __name__ == '__main__':
    unittest.main()
