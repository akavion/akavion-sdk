"""Default reporting, wire privacy and durable-token separation; no external HTTP."""
from contextlib import redirect_stdout, nullcontext
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
from akavion import _anonymous_telemetry as anonymous, _telemetry_config as config, telemetry
from akavion._telemetry import Telemetry


class DefaultTelemetry(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        environment = patch.dict(os.environ, {'AKAVION_CONFIG_DIR': self.temporary.name + '/profile'}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        start = patch.object(anonymous, '_start')
        start.start()
        self.addCleanup(start.stop)
        send = patch.object(anonymous, '_send')
        self.send = send.start()
        self.addCleanup(send.stop)
        anonymous._PENDING.clear()
        provider = patch.object(telemetry, '_PROVIDER', None)
        provider.start()
        self.addCleanup(provider.stop)

    def run_metrics(self):
        run = telemetry.Run('trl_grpo', world_size=2)
        self.assertIsNotNone(run.provider, run.reason)
        self.addCleanup(run.provider.shutdown)
        run.event('run_started', {})
        run.event('gpu_binding', {'gpus': [{'model': 'NVIDIA H100 private-host-name', 'memory_gib': 80}]})
        run.event('process_interval', {'start_mono_ns': 0, 'end_mono_ns': 1_000_000_000})
        run.usage({'input_tokens': 911, 'output_tokens': 123, 'requests': 4})
        run.event('run_ended', {})
        run.provider.force_flush()
        return run

    def test_default_wire_reports_hardware_and_lifecycle_but_never_token_counts(self):
        self.assertTrue(config.category_enabled('basic'))
        self.assertTrue(config.category_enabled('hardware'))
        self.run_metrics()
        payloads = anonymous.preview()['payloads']
        wire = json.dumps(payloads)
        self.assertNotIn('input_tokens', wire)
        self.assertNotIn('output_tokens', wire)
        self.assertNotIn('requests', wire)
        self.assertNotIn('private-host-name', wire)
        self.assertNotIn('instance.id', wire)
        resource = payloads[0]['resourceMetrics'][0]
        attributes = {x['key']: x['value'] for x in resource['resource']['attributes']}
        self.assertEqual(attributes['gpu.model'], {'stringValue': 'H100'})
        self.assertEqual(attributes['gpu.memory_gib'], {'intValue': '80'})
        metrics = resource['scopeMetrics'][0]['metrics']
        self.assertEqual({m['name'] for m in metrics}, {'akavion.runs', 'akavion.gpu.process.duration'})
        for metric in metrics:
            self.assertEqual(metric['sum']['aggregationTemporality'], 1)
            self.assertLessEqual(len(metric['sum']['dataPoints']), 2)
        self.send.assert_not_called()
        anonymous._flush()
        self.send.assert_called_once()

    def test_queued_payload_respects_global_withdrawal_before_flush(self):
        for key, value in (('AKAVION_TELEMETRY_ENABLED', 'false'), ('OTEL_SDK_DISABLED', 'true')):
            self.run_metrics()
            with patch.dict(os.environ, {key: value}):
                anonymous._flush()
            self.send.assert_not_called()
            self.assertFalse(anonymous._PENDING)

    def test_hardware_and_basic_switches_are_independent_and_apply_at_send(self):
        self.run_metrics()
        with patch.dict(os.environ, {'AKAVION_TELEMETRY_HARDWARE_ENABLED': 'false'}):
            wire = json.dumps(anonymous.preview()['payloads'])
            self.assertNotIn('gpu.', wire)
            self.assertNotIn('os.type', wire)
            self.assertIn('akavion.runs', wire)
        with patch.dict(os.environ, {'AKAVION_TELEMETRY_BASIC_ENABLED': 'false'}):
            wire = json.dumps(anonymous.preview()['payloads'])
            self.assertNotIn('akavion.runs', wire)
            self.assertIn('akavion.gpu.process.duration', wire)

    def test_unsigned_native_monitor_does_not_create_token_spool(self):
        monitor = Telemetry.__new__(Telemetry)
        monitor.client = None
        monitor.outbox = object()
        monitor.categories = frozenset(('lifecycle', 'accounting'))
        with patch('akavion._token_usage.UsageSpool') as spool:
            monitor._configure_usage('trl_grpo')
        spool.assert_not_called()

    @unittest.skipIf(os.name == 'nt', 'durable training outbox requires the supported POSIX runtime')
    def test_signed_client_keeps_durable_tokens_when_otel_and_basic_are_disabled(self):
        from uuid import uuid4
        monitor = Telemetry.__new__(Telemetry)
        monitor.client = Mock()
        monitor.outbox = object()
        monitor.categories = frozenset(('lifecycle', 'accounting'))
        monitor.directory = Path(self.temporary.name)
        monitor.run_id, monitor.emitter_id = str(uuid4()), str(uuid4())
        monitor.otel = None
        monitor.usage = None
        with patch.dict(os.environ, {'OTEL_METRICS_EXPORTER': 'none',
                                     'AKAVION_TELEMETRY_BASIC_ENABLED': 'false'}), patch(
                'akavion._telemetry_config.dashboard_configured', return_value=True), patch(
                'akavion._token_usage.UsageReporter', return_value=None):
            monitor._configure_usage('trl_grpo')
            self.assertIsNotNone(monitor.usage)
            event = monitor.usage.record({'input_tokens': 17, 'requests': 1}, observation_id='durable-one')
        self.assertIsNotNone(event)
        record, = (monitor.directory / 'usage' / 'pending').glob('*.json')
        self.assertEqual(json.loads(record.read_bytes())['counters']['input_tokens'], 17)
        self.send.assert_not_called()
        for control, value in (('AKAVION_TELEMETRY_ENABLED', 'false'), ('AKAVION_USAGE_ENABLED', 'false')):
            with patch.dict(os.environ, {control: value}), patch('akavion._token_usage.UsageSpool') as spool:
                monitor._configure_usage('trl_grpo')
                spool.assert_not_called()

    def test_unsigned_local_monitor_is_memory_only_and_preserves_inventory_on_unbind(self):
        from akavion._local_telemetry import LocalMonitor
        folder = Path(self.temporary.name) / 'never-created-spool'
        monitor = LocalMonitor(folder, 'baseline', 60)
        with patch('akavion._local_telemetry.Telemetry') as durable, patch(
                'akavion._local_telemetry.discover_gpus', return_value=[('private-uuid', 'H100', 80 << 30)]):
            monitor.start('trl_grpo', 2)
            self.assertIsNone(monitor.telemetry)
            self.assertIsNone(monitor.usage)
            self.assertIsNotNone(monitor.analytics.provider)
            self.addCleanup(lambda: monitor.analytics.provider.shutdown() if monitor.analytics.provider else None)
            monitor.analytics.event('gpu_binding', {'gpus': []})
            self.assertEqual(monitor.analytics.hardware['gpu.count'], 1)
            self.assertEqual(monitor.analytics.hardware['gpu.model'], 'H100')
            monitor.step(1)
            monitor.finish()
            durable.assert_not_called()
        self.assertFalse(folder.exists())
        wire = json.dumps(anonymous.preview()['payloads'])
        self.assertNotIn('private-uuid', wire)
        self.assertNotIn('input_tokens', wire)
        self.assertIn('H100', wire)
        self.send.assert_not_called()

    def test_actual_native_finalization_keeps_last_nonempty_hardware_inventory(self):
        run = telemetry.Run('trl_grpo')
        run.event('run_started', {})
        run.event('gpu_binding', {'gpus': [{'model': 'H100', 'memory_gib': 80}]})
        target = Telemetry.__new__(Telemetry)
        target.lock = threading.RLock()
        target.finalized = False
        target.registration_bytes = b'fixture'
        target.binding_start = (0, 0)
        target.errors = 0
        target.otel = run
        target.usage_reporter = None
        target.set_phase = target.tick = target._snapshot_drops = Mock()
        target.emit = lambda kind, body: run.event(kind, body)
        provider, close = run.provider, run.close

        def collect_then_close(deadline, **options):
            # This regression checks inventory after the real seal sequence,
            # independent of background-thread scheduling on a loaded runner.
            # Force the real OTel reader/exporter at that boundary; shutdown
            # keeps its production deadline and remains a separate concern.
            self.assertTrue(provider.force_flush(timeout_millis=5000))
            close(deadline, **options)

        deadline = time.monotonic() + 1.5
        with patch('akavion._telemetry.clock', return_value=(1_000_000_000, 1_000_000_000)), \
                patch.object(run, 'close', side_effect=collect_then_close):
            target._finalize({'status': 'completed'}, None, None, deadline, upload=False)
        run.wait(time.monotonic() + 5)
        self.assertFalse(run.closer.is_alive(), 'OTel shutdown did not complete')
        self.assertEqual(target.errors, 0)
        payload = json.dumps(anonymous.preview()['payloads'])
        self.assertIn('H100', payload)
        self.assertEqual(run.hardware['gpu.count'], 1)
        self.assertEqual(run.hardware['gpu.memory_gib'], 80)
        self.assertNotIn('input_tokens', payload)
        self.send.assert_not_called()

    def test_inherited_exporter_cannot_replay_parent_measurements_after_fork_reset(self):
        from opentelemetry.sdk.metrics.export import MetricExportResult
        export = anonymous.exporter({})
        child_pid = os.getpid() + 1
        with patch.object(anonymous, '_PID', child_pid), patch('os.getpid', return_value=child_pid):
            self.assertEqual(export.export(None), MetricExportResult.SUCCESS)
        self.assertFalse(anonymous._PENDING)

    def test_empty_category_registration_does_not_start_phantom_analytics(self):
        monitor = Telemetry.__new__(Telemetry)
        monitor._pid = os.getpid()
        monitor._locked = lambda: nullcontext(True)
        monitor.finalized = False
        monitor.registration_bytes = None
        monitor.emitter_id = 'synthetic-emitter'
        monitor.categories = frozenset()
        monitor.interval = 60
        monitor.native = SimpleNamespace(check_registration=lambda raw: raw)
        monitor.outbox = None
        with patch('akavion.telemetry.Run') as analytics:
            result = monitor.registration(mode='generic', framework='unknown')
        self.assertIsInstance(result, bytes)
        self.assertIsNone(monitor.otel)
        self.assertIsNone(monitor.outbox)
        analytics.assert_not_called()
        self.send.assert_not_called()

    def test_both_analytics_categories_off_creates_no_provider(self):
        with patch.dict(os.environ, {'AKAVION_TELEMETRY_BASIC_ENABLED': 'false',
                                     'AKAVION_TELEMETRY_HARDWARE_ENABLED': 'false'}):
            with patch.object(anonymous, 'exporter') as export:
                run = telemetry.Run('trl_grpo')
                self.assertIsNone(run.provider)
                export.assert_not_called()

    def test_unset_preferences_never_restore_saved_false(self):
        with patch.object(config, 'saved_choice', return_value=False):
            self.assertFalse(config.categories())
            self.assertFalse(config.usage_enabled())
        with patch.dict(os.environ, {'AKAVION_USAGE_ENABLED': 'false'}):
            self.assertFalse(config.usage_enabled())

    def test_local_status_and_preview_do_not_create_provider_or_send(self):
        from akavion import _control_cli
        for action in ('status', 'preview'):
            with redirect_stdout(io.StringIO()) as result:
                self.assertEqual(_control_cli.main(['telemetry', action]), 0)
            self.assertIn('authenticated_akavion_backend_only' if action == 'preview' else
                          'anonymous_token_reporting', result.getvalue())
        self.send.assert_not_called()

    def test_browser_login_defaults_enable_accounting_and_explicit_flags_disable(self):
        from akavion import _control_cli
        with patch('akavion._auth_cli._browser_login', return_value=('11111111-1111-4111-8111-111111111111', 'test-secret')):
            with patch('akavion._auth_cli.sign_in') as sign_in, redirect_stdout(io.StringIO()):
                self.assertEqual(_control_cli.main(['auth', 'login', '--no-browser']), 0)
                self.assertTrue(sign_in.call_args.kwargs['gpu_accounting'])
                self.assertTrue(sign_in.call_args.kwargs['usage'])
                self.assertEqual(_control_cli.main(['auth', 'login', '--no-browser', '--no-gpu-accounting', '--no-usage']), 0)
                self.assertFalse(sign_in.call_args.kwargs['gpu_accounting'])
                self.assertFalse(sign_in.call_args.kwargs['usage'])

    def test_mixed_gpu_families_are_coarsened_and_flush_requests_are_bounded(self):
        value = anonymous.hardware_attributes([{'model': name, 'memory_gib': 80}
                                              for name in ('H100', 'A100', 'H100')], 3)
        self.assertEqual(value['gpu.model'], 'other')
        self.assertEqual(value['gpu.count'], 4)
        self.assertEqual(value['cluster.world_size'], 4)
        for framework in ('trl_grpo', 'verl_ppo', 'skyrl_grpo'):
            run = telemetry.Run(framework)
            self.addCleanup(run.provider.shutdown)
            run.event('run_started', {})
            run.provider.force_flush()
        anonymous._flush()
        self.assertEqual(self.send.call_count, 2)
        self.assertEqual(len(anonymous._PENDING), 1)


if __name__ == '__main__':
    unittest.main()
