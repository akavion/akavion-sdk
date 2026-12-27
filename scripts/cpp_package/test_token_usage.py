"""Content-free usage, identity/retry, consent and destination boundary checks."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
from akavion._token_usage import (COUNTERS, UsageSpool, flush_usage, observed_log_counters,
                                  usage_consent, validated_counters)
from akavion.usage import from_anthropic, from_openai


class TokenUsage(unittest.TestCase):
    def setUp(self):
        authenticated = patch('akavion._telemetry_config.dashboard_configured', return_value=True)
        authenticated.start()
        self.addCleanup(authenticated.stop)
        anonymous = patch('akavion._anonymous_telemetry._start')
        anonymous.start()
        self.addCleanup(anonymous.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.directory.chmod(0o700)
        self.run_id, self.emitter = str(uuid4()), str(uuid4())
        self.consent = self.directory / 'consent.json'
        self.consent.write_text(json.dumps({'schema': 'akavion.usage-consent.v1', 'enabled': True}))
        self.consent.chmod(0o600)
        self.accounting_consent = self.directory / 'accounting-consent.json'
        self.accounting_consent.write_text(json.dumps({'schema': 'akavion.telemetry-consent.v1', 'categories': ['lifecycle', 'accounting']}))
        self.accounting_consent.chmod(0o600)
        self.env = patch.dict(os.environ, {'AKAVION_USAGE_CONSENT_FILE': str(self.consent), 'AKAVION_CONSENT_FILE': str(self.accounting_consent)})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.spool = UsageSpool(self.directory, self.run_id, 'trl_grpo', self.emitter)
        self.client = SimpleNamespace(origin='https://api.example:443', org=str(uuid4()), register=lambda *_, **__: None, ready_to_upload=lambda: True)
        registration = self.directory / 'registration.json'
        registration.write_text(json.dumps({'emitter_id': self.emitter, 'consent_categories': ['accounting', 'lifecycle']}))
        registration.chmod(0o600)
        self.pins = {'endpoint_origin': self.client.origin, 'org_id': self.client.org}

    def flush(self):
        with patch('akavion._spool.upload_metadata', return_value=(self.run_id, self.pins)):
            return flush_usage(self.directory, self.client)

    def test_all_counter_bounds_and_privacy(self):
        for name in COUNTERS:
            self.assertEqual(validated_counters({name: 0}), {name: 0})
            self.assertEqual(validated_counters({name: (1 << 53) - 1})[name], (1 << 53) - 1)
        for value in ({}, {'prompt': 'secret'}, {'input_tokens': True}, {'input_tokens': -1},
                      {'output_tokens': 1.5}, {'output_tokens': 1 << 53}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validated_counters(value)

    def test_consent_must_be_explicit_independent_and_private(self):
        for value in ({'schema': 'akavion.usage-consent.v1', 'enabled': 1},
                      {'schema': 'akavion.usage-consent.v1', 'enabled': False},
                      {'schema': 'akavion.telemetry-consent.v1', 'categories': ['accounting', 'lifecycle']}):
            self.consent.write_text(json.dumps(value))
            self.assertFalse(usage_consent())
            self.assertIsNone(self.spool.record({'requests': 1}, observation_id='request:1'))
        self.assertFalse((self.directory / 'usage').exists())

    def test_retry_preserves_event_bytes_and_acknowledged_identity(self):
        identifier = self.spool.record({'input_tokens': 42, 'requests': 1}, observation_id='request:1')
        path, = (self.directory / 'usage' / 'pending').glob('*.json')
        original = path.read_bytes()
        def unavailable(*_, **__):
            raise OSError('offline')
        self.client.upload_usage = unavailable
        with self.assertRaises(OSError):
            self.flush()
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(self.spool.record({'input_tokens': 42, 'requests': 1}, observation_id='request:1'), identifier)
        def accepted(run_id, event, **_):
            self.assertEqual(run_id, self.run_id)
            self.assertEqual(event['emitter_id'], self.emitter)
            self.assertEqual(event, json.loads(original))
            return {'event_id': event['event_id'], 'result': 'duplicate'}
        self.client.upload_usage = accepted
        self.assertEqual(self.flush(), 1)
        self.assertFalse(path.exists())
        self.assertTrue((self.directory / 'usage' / 'receipts' / path.stem[:2] / path.name).exists())
        self.assertEqual(self.spool.record({'input_tokens': 42, 'requests': 1}, observation_id='request:1'), identifier)
        self.assertEqual(self.flush(), 0)
        with self.assertRaisesRegex(ValueError, 'conflict'):
            self.spool.record({'input_tokens': 43}, observation_id='request:1')

    def test_bad_ack_and_destination_do_not_discard_records(self):
        self.spool.record({'output_tokens': 7}, observation_id='request:1')
        self.client.upload_usage = lambda *_, **__: {'event_id': str(uuid4()), 'result': 'accepted'}
        with self.assertRaisesRegex(ValueError, 'invalid_usage_ack'):
            self.flush()
        self.pins['org_id'] = str(uuid4())
        with self.assertRaisesRegex(ValueError, 'destination'):
            self.flush()
        self.assertEqual(len(list((self.directory / 'usage' / 'pending').glob('*.json'))), 1)

    def test_revocation_prevents_replay(self):
        self.spool.record({'requests': 1}, observation_id='request:1')
        self.consent.unlink()
        self.assertEqual(self.flush(), 0)
        self.assertEqual(len(list((self.directory / 'usage' / 'pending').glob('*.json'))), 1)

    def test_fork_or_worker_does_not_duplicate(self):
        with patch('akavion._token_usage.os.getpid', return_value=-1):
            self.assertIsNone(self.spool.record({'requests': 1}, observation_id='request:1'))
        self.assertFalse((self.directory / 'usage').exists())

    def test_logs_require_explicit_delta_names(self):
        self.assertEqual(observed_log_counters({'completion_length_mean': 42, 'num_tokens': 99}), {})
        self.assertEqual(observed_log_counters({'usage/input_tokens': 21}), {'input_tokens': 21})

    def test_local_monitor_ingests_only_explicit_counter_deltas(self):
        from akavion._local_telemetry import LocalMonitor
        monitor = LocalMonitor(self.directory, 'baseline', 60)
        monitor.usage = self.spool
        monitor.horizon = 2
        monitor.step(1, {'usage/input_tokens': 6, 'usage/output_tokens': 2, 'loss': 5.0})
        path, = (self.directory / 'usage' / 'pending').glob('*.json')
        self.assertEqual(json.loads(path.read_bytes())['counters'], {'input_tokens': 6, 'output_tokens': 2})
        monitor.step(1, {'usage/input_tokens': 6, 'usage/output_tokens': 2})
        self.assertEqual(len(list((self.directory / 'usage' / 'pending').glob('*.json'))), 1)
        monitor.step(2, {'completion_length_mean': 8.0})
        self.assertEqual(self.spool.records, 1)

    def test_explicit_flush_replays_usage_after_native_drain_and_registration(self):
        from akavion._telemetry import _flush_report
        order = []
        self.spool.record({'requests': 1}, observation_id='request:1')
        self.client.register = lambda *_, **__: order.append('register')
        def upload(_, event, **__):
            order.append('usage')
            return {'event_id': event['event_id'], 'result': 'accepted'}
        self.client.upload_usage = upload
        def drain(*_):
            order.append('native')
            return SimpleNamespace(outcome='sent')
        with patch('akavion._telemetry._drain', side_effect=drain), patch(
                'akavion._spool.upload_metadata', return_value=(self.run_id, self.pins)):
            _flush_report(self.directory, self.client)
        self.assertEqual(order, ['native', 'register', 'usage'])

    def test_expired_usage_deadline_retains_records_without_network(self):
        self.spool.record({'requests': 1}, observation_id='request:1')
        from akavion._token_usage import pending_usage_records
        self.client.register = lambda *_, **__: self.fail('expired registration')
        with patch('akavion._spool.upload_metadata', return_value=(self.run_id, self.pins)):
            self.assertEqual(flush_usage(self.directory, self.client, deadline=0), 0)
        self.assertEqual(pending_usage_records(self.directory), 1)

    def test_generic_public_record_uses_shared_telemetry_registration(self):
        from akavion import ACTIVE, usage
        from akavion._telemetry import Telemetry
        (self.directory / 'registration.json').unlink()
        fake_native = SimpleNamespace(
            Counters=lambda: SimpleNamespace(phase=lambda *_: None),
            check_registration=lambda raw: raw, Outbox=lambda *_: object())
        with patch('akavion._telemetry.native.module', return_value=fake_native), patch.object(
                Telemetry, 'emit'):
            telemetry = Telemetry(self.directory, {'lifecycle', 'accounting'}, (), (), 60, Mock(), run_id=self.run_id)
            calls = []
            def register(framework):
                calls.append(framework)
                telemetry.registration(mode='generic', framework=framework)
            context = SimpleNamespace(telemetry=telemetry, register_telemetry=register,
                                      telemetry_framework=None)
            token = ACTIVE.set(context)
            try:
                event_id = usage.record({'input_tokens': 5, 'output_tokens': 2}, observation_id='generic:1')
                self.assertIsNotNone(event_id)
                self.assertEqual(calls, ['unknown'])
                path, = (self.directory / 'usage' / 'pending').glob('*.json')
                event = json.loads(path.read_bytes())
                self.assertEqual(event['source'], 'inference')
                self.assertEqual(event['emitter_id'], telemetry.emitter_id)
                self.assertEqual(event['event_id'], event_id)
                self.consent.unlink()
                self.assertIsNone(usage.record({'requests': 1}, observation_id='generic:2'))
            finally:
                ACTIVE.reset(token)

    def test_hosted_public_record_uses_existing_shared_telemetry_spool(self):
        from akavion import ACTIVE, usage
        from akavion._telemetry import Telemetry
        telemetry = Telemetry.__new__(Telemetry)
        telemetry._pid, telemetry.finalized, telemetry.errors = os.getpid(), False, 0
        telemetry.registration_bytes, telemetry.usage = b'{}', self.spool
        context = SimpleNamespace(telemetry=telemetry)
        token = ACTIVE.set(context)
        try:
            identifier = usage.record({'requests': 1}, observation_id='hosted:1')
            self.assertIsNotNone(identifier)
            self.assertEqual(self.spool.records, 1)
            telemetry.finalized = True
            self.assertIsNone(usage.record({'requests': 1}, observation_id='hosted:2'))
        finally:
            ACTIVE.reset(token)

    def test_hosted_trl_selection_keeps_original_source_and_observes_generation(self):
        from akavion import trl
        from akavion._telemetry import Telemetry
        telemetry = Telemetry.__new__(Telemetry)
        telemetry._pid, telemetry.finalized, telemetry.errors = os.getpid(), False, 0
        telemetry.usage = self.spool
        class Owner:
            pass
        owner = Owner()
        owner.telemetry, owner.trainer = telemetry, None
        output = {'prompt_mask': [[1, 1]], 'completion_mask': [[1]]}
        class Pinned:
            _is_vlm = False
            rollout_func = None
            mask_truncated_completions = False
            args = SimpleNamespace(mask_truncated_completions=False)
            model = SimpleNamespace(training=True)
            def _generate_and_score_completions(self):
                return output
        original = Pinned._generate_and_score_completions
        selected = trl._selected_trainer(Pinned, 'baseline', owner=owner)
        trainer = owner.trainer = selected()
        self.assertIs(trainer._generate_and_score_completions(), output)
        self.assertIs(Pinned._generate_and_score_completions, original)
        self.assertEqual(self.spool.records, 1)
        with patch.object(trl.composed, 'trainer_class', side_effect=lambda base, source: (base, source)):
            base, source = trl._selected_trainer(Pinned, 'composed_exact', owner=owner)
            self.assertIs(source, Pinned)
            self.assertTrue(issubclass(base, Pinned))

    def test_corrupt_and_permanently_rejected_heads_do_not_block_good_records(self):
        from akavion._transport import TransportError
        self.spool.record({'requests': 1}, observation_id='good')
        pending = self.directory / 'usage' / 'pending'
        good, = pending.glob('*.json')
        event = json.loads(good.read_bytes())
        corrupt = pending / ('0' * 64 + '.json')
        corrupt.write_bytes(b'')
        corrupt.chmod(0o600)
        partial = pending / ('0' * 63 + '2.json')
        partial.write_bytes(b'{')
        partial.chmod(0o600)
        event['event_id'], event['counters'] = str(uuid4()), {'requests': 7}
        rejected = pending / ('0' * 63 + '1.json')
        rejected.write_text(json.dumps(event))
        rejected.chmod(0o600)
        def upload(_, value, **__):
            if value['counters']['requests'] == 7:
                raise TransportError('http_rejected', 422)
            return {'event_id': value['event_id'], 'result': 'accepted'}
        self.client.upload_usage = upload
        self.assertEqual(self.flush(), 1)
        self.assertFalse(list(pending.glob('*.json')))
        self.assertEqual(len(list((self.directory / 'usage' / 'quarantine').glob('*/*.json'))), 3)

    def test_withdrawn_accounting_or_original_lifecycle_prevents_registration(self):
        self.spool.record({'requests': 1}, observation_id='good')
        self.client.register = lambda *_, **__: self.fail('withdrawn consent registered')
        self.accounting_consent.write_text(json.dumps({'schema': 'akavion.telemetry-consent.v1', 'categories': ['lifecycle']}))
        self.assertEqual(self.flush(), 0)
        self.accounting_consent.write_text(json.dumps({'schema': 'akavion.telemetry-consent.v1', 'categories': ['lifecycle', 'accounting']}))
        (self.directory / 'registration.json').write_text(json.dumps({'consent_categories': ['accounting']}))
        self.assertEqual(self.flush(), 0)

    def test_consent_is_rechecked_after_registration(self):
        self.spool.record({'requests': 1}, observation_id='good')
        self.client.register = lambda *_, **__: self.accounting_consent.unlink()
        self.client.upload_usage = lambda *_, **__: self.fail('revoked consent uploaded')
        self.assertEqual(self.flush(), 0)

    def test_over_ten_thousand_acknowledged_receipts_do_not_fill_pending_capacity(self):
        self.spool.record({'requests': 1}, observation_id='old')
        self.client.upload_usage = lambda _, event, **__: {'event_id': event['event_id'], 'result': 'accepted'}
        self.assertEqual(self.flush(), 1)
        receipts = self.directory / 'usage' / 'receipts'
        receipt, = receipts.glob('*/*.json')
        shard = receipts / '00'
        shard.mkdir(exist_ok=True, mode=0o700)
        for i in range(10001):
            os.link(receipt, shard / f'{i:064x}.json')
        self.assertIsNotNone(self.spool.record({'requests': 1}, observation_id='new'))

    def test_storage_interruption_never_publishes_partial_pending_event(self):
        with patch('akavion._token_usage.os.fsync', side_effect=OSError('interrupted')):
            self.assertIsNone(self.spool.record({'requests': 1}, observation_id='new'))
        self.assertEqual(self.spool.errors, 1)
        self.assertFalse(list((self.directory / 'usage').glob('pending/*.json')))

    def test_usage_exception_cannot_discard_successful_native_flush_all_counts(self):
        from akavion import _telemetry
        counts = _telemetry._counts()
        counts['accepted'] = 3
        report = _telemetry._DrainReport(counts, 'sent', None, True)
        with patch('akavion._telemetry._current_consent'), patch('akavion._telemetry._spool.scan_runs',
                return_value=([self.directory], False)), patch('akavion._telemetry._drain', return_value=report), patch(
                'akavion._token_usage.flush_usage', side_effect=OSError('offline')):
            total, directories, _ = _telemetry.flush_all(self.client)
        self.assertEqual(total['accepted'], 3)
        self.assertEqual(directories['sent'], 1)
        self.assertEqual(directories['invalid'], 0)

    def test_independent_usage_reporter_wakes_on_new_record(self):
        from akavion._token_usage import UsageReporter
        import threading
        import time
        called = threading.Event()
        reporter = UsageReporter(self.directory, self.client)
        with patch('akavion._token_usage.flush_usage', side_effect=lambda *_: called.set() or 0):
            reporter.notify()
            self.assertTrue(called.wait(1.0))
            reporter.close(time.monotonic() + 1)
            self.assertFalse(reporter.thread.is_alive())

    def test_foreign_thread_observation_is_visible_as_an_error(self):
        import threading
        result = []
        worker = threading.Thread(target=lambda: result.append(
            self.spool.record({'requests': 1}, observation_id='foreign-thread')))
        worker.start()
        worker.join(1.0)
        self.assertFalse(worker.is_alive())
        self.assertEqual(result, [None])
        self.assertEqual(self.spool.errors, 1)
        self.assertEqual(self.spool.records, 0)

    def test_worker_buffers_and_durable_loss_markers_prevent_clean_replay_status(self):
        from akavion._token_usage import pending_usage_records, quarantined_usage_records
        owner = self.directory / 'owner-usage'
        owner.mkdir(mode=0o700)
        (owner / 'pending').mkdir(mode=0o700)
        (owner / 'quarantine').mkdir(mode=0o700)
        for path in (owner / 'worker-test.live', owner / 'pending' / 'batch.json',
                     owner / 'error-test.json', owner / 'loss-test.json',
                     owner / 'quarantine' / 'corrupt.json'):
            path.write_text('{}')
            path.chmod(0o600)
        self.assertEqual(pending_usage_records(self.directory), 2)
        self.assertEqual(quarantined_usage_records(self.directory), 3)
        (owner / 'worker-test.live').unlink()
        self.assertEqual(pending_usage_records(self.directory), 1)

    def test_repeated_corrupt_quarantined_identity_is_retained_without_raising(self):
        self.spool.record({'requests': 1}, observation_id='damaged')
        path, = (self.directory / 'usage' / 'pending').glob('*.json')
        path.write_bytes(b'{')
        self.assertEqual(self.flush(), 0)
        self.assertIsNone(self.spool.record({'requests': 1}, observation_id='damaged'))
        self.assertEqual(self.spool.errors, 1)
        self.assertEqual(len(list((self.directory / 'usage' / 'quarantine').glob('*/*.json'))), 1)

    def test_thread_start_failure_does_not_misreport_a_durable_record(self):
        from akavion._token_usage import UsageReporter, pending_usage_records
        reporter = UsageReporter(self.directory, self.client)
        self.spool.notify = reporter.notify
        with patch('threading.Thread.start', side_effect=RuntimeError('synthetic')):
            identifier = self.spool.record({'requests': 1}, observation_id='durable')
        self.assertIsNotNone(identifier)
        self.assertIsNone(reporter.thread)
        self.assertEqual(reporter.errors, 1)
        self.assertEqual(pending_usage_records(self.directory), 1)

    def test_automatic_and_explicit_producers_cannot_double_count(self):
        self.assertIsNotNone(self.spool.record({'requests': 1}, observation_id='auto', producer='automatic'))
        self.assertIsNone(self.spool.record({'requests': 1}, observation_id='manual'))
        reopened = UsageSpool(self.directory, self.run_id, 'trl_grpo', self.emitter)
        self.assertIsNone(reopened.record({'requests': 1}, observation_id='manual-after-reopen'))
        self.assertEqual(self.spool.records, 1)

    def test_nullable_provider_breakdowns_remain_absent(self):
        self.assertEqual(from_openai({'prompt_tokens': 4, 'completion_tokens': None,
                         'prompt_tokens_details': {'cached_tokens': None}}), {'input_tokens': 4})
        self.assertEqual(from_anthropic({'input_tokens': 4, 'cache_read_input_tokens': None}), {'input_tokens': 4})

    def test_explicit_mode_disables_automatic_counts_without_errors(self):
        with patch.dict(os.environ, {'AKAVION_USAGE_MODE': 'explicit'}):
            spool = UsageSpool(self.directory, self.run_id, 'trl_grpo', self.emitter)
        self.assertIsNone(spool.record({'requests': 1}, observation_id='auto', producer='automatic'))
        self.assertEqual(spool.errors, 0)
        self.assertIsNotNone(spool.record({'input_tokens': 4, 'cache_read_tokens': 3}, observation_id='engine'))

    def test_verl_context_routes_explicit_usage_without_outer_active_context(self):
        from types import ModuleType
        from akavion import ACTIVE, usage
        from akavion._local_telemetry import LocalMonitor, observe_verl_tracking
        class Tracking:
            def __init__(self, *_, **__):
                pass
            def log(self, *_, **__):
                pass
        names = ['verl', 'verl.trainer', 'verl.trainer.ppo', 'verl.trainer.ppo.v1',
                 'verl.trainer.ppo.v1.trainer_base', 'verl.utils', 'verl.utils.tracking']
        modules = {name: ModuleType(name) for name in names}
        modules['verl.trainer.ppo.v1'].trainer_base = modules['verl.trainer.ppo.v1.trainer_base']
        modules['verl.utils'].tracking = modules['verl.utils.tracking']
        modules['verl.trainer.ppo.v1.trainer_base'].Tracking = Tracking
        modules['verl.utils.tracking'].Tracking = Tracking
        config = SimpleNamespace(trainer=SimpleNamespace(project_name='project', experiment_name='experiment'))
        monitor = LocalMonitor(self.directory, 'baseline', 60)
        monitor.usage = self.spool
        token = ACTIVE.set(None)
        try:
            with patch.dict(sys.modules, modules), patch.object(monitor, 'start_verl'):
                with observe_verl_tracking(monitor, config):
                    self.assertIsNotNone(usage.record({'requests': 1}, observation_id='runner'))
                self.assertIsNone(usage.record({'requests': 1}, observation_id='outside-runner'))
        finally:
            ACTIVE.reset(token)

    def test_registration_usage_constructor_failure_does_not_disable_native_gpu_setup(self):
        from akavion._telemetry import Telemetry
        (self.directory / 'registration.json').unlink()
        fake_native = SimpleNamespace(Counters=lambda: SimpleNamespace(phase=lambda *_: None),
                                      check_registration=lambda raw: raw, Outbox=lambda *_: object())
        with patch('akavion._telemetry.native.module', return_value=fake_native), patch.object(Telemetry, 'emit'), patch(
                'akavion._token_usage.UsageSpool', side_effect=OSError('storage')):
            telemetry = Telemetry(self.directory, {'lifecycle', 'accounting'}, (), (), 60, Mock())
            raw = telemetry.registration(mode='profile', framework='trl_grpo')
        self.assertIsNotNone(raw)
        self.assertIsNotNone(telemetry.outbox)
        self.assertEqual(telemetry.errors, 1)

    def test_usage_reporter_honors_retry_after_and_credential_parking(self):
        from akavion._token_usage import UsageReporter
        from akavion._transport import TransportError
        class Stop:
            stopped = False
            def __init__(self):
                self.waits = []
            def is_set(self):
                return self.stopped
            def wait(self, seconds):
                self.waits.append(seconds)
                self.stopped = True
                return True
        reporter = UsageReporter(self.directory, self.client)
        reporter.stop = Stop()
        reporter.wake.set()
        with patch('akavion._token_usage.flush_usage', side_effect=TransportError('http_rejected', 429, retry_after=7)):
            reporter._run()
        self.assertEqual(reporter.stop.waits, [7])
        reporter = UsageReporter(self.directory, self.client)
        reporter.client.ready_to_upload = lambda: False
        reporter.stop = Stop()
        reporter.wake.set()
        with patch('akavion._token_usage.flush_usage') as upload:
            reporter._run()
        upload.assert_not_called()
        self.assertEqual(reporter.stop.waits, [1.0])

    def test_interrupted_event_staging_leaves_only_previous_complete_event(self):
        from akavion import _token_usage
        self.spool.record({'requests': 1}, observation_id='old')
        key = _token_usage.digest(_token_usage.encoded(['trl_grpo', 'new']))
        _token_usage._identity_path(self.directory / 'usage' / 'receipts', key)
        _token_usage._identity_path(self.directory / 'usage' / 'quarantine', key)
        with patch('akavion._token_usage.os.fsync', side_effect=OSError('interrupted')):
            self.assertIsNone(self.spool.record({'requests': 1}, observation_id='new'))
        pending = self.directory / 'usage' / 'pending'
        self.assertEqual(len(list(pending.glob('*.json'))), 1)
        self.assertFalse(list(pending.glob('*.tmp')))

    def test_explicit_storage_failure_is_observation_error_not_training_exception(self):
        from akavion import ACTIVE, usage
        from akavion._telemetry import Telemetry
        telemetry = Telemetry.__new__(Telemetry)
        telemetry._pid, telemetry.finalized, telemetry.errors = os.getpid(), False, 0
        telemetry.registration_bytes, telemetry.usage = b'{}', self.spool
        token = ACTIVE.set(SimpleNamespace(telemetry=telemetry))
        try:
            with patch.object(self.spool, 'record', side_effect=OSError('disk full')):
                self.assertIsNone(usage.record({'requests': 1}, observation_id='storage'))
            self.assertEqual(telemetry.errors, 1)
        finally:
            ACTIVE.reset(token)

    def test_integer_log_scalars_normalize_without_accepting_floats_or_bool(self):
        class Integral(int):
            pass
        self.assertIs(type(observed_log_counters({'usage/input_tokens': Integral(7)})['input_tokens']), int)
        for value in (True, 7.0):
            with self.assertRaises(ValueError):
                observed_log_counters({'usage/input_tokens': value})

    def test_subset_consistency(self):
        for value in ({'input_tokens': 10, 'cache_read_tokens': 8, 'cache_write_tokens': 3},
                      {'input_tokens': 10, 'prefill_tokens': 8, 'cache_read_tokens': 3},
                      {'output_tokens': 1, 'reasoning_tokens': 2},
                      {'requests': 1, 'failed_requests': 2}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validated_counters(value)

    def test_assembled_trl_observer_counts_fresh_generation_and_preserves_result(self):
        from akavion._token_usage import observed_trainer_class
        calls = []
        monitor = SimpleNamespace(usage=object(), errors=0,
            record_usage=lambda counters, **kw: calls.append((counters, kw)))
        class Owner:
            pass
        owner = Owner()
        owner.monitor, owner.trainer = monitor, None
        result = {'prompt_mask': [[0, 1, 1], [1, 1, 1]],
                  'completion_mask': [[1, 1], [1, 0]]}
        class Pinned:
            _is_vlm = False
            rollout_func = None
            mask_truncated_completions = False
            args = SimpleNamespace(mask_truncated_completions=False)
            model = SimpleNamespace(training=True)
            def _generate_and_score_completions(self):
                return result
        # Wrap before an execution schedule, mirroring the actual class assembly.
        observed = observed_trainer_class(Pinned, owner)
        class Scheduled(observed):
            def _generate_and_score_completions(self):
                value = super()._generate_and_score_completions()
                return value
        trainer = owner.trainer = Scheduled()
        self.assertIs(trainer._generate_and_score_completions(), result)
        self.assertEqual(calls, [({'input_tokens': 5, 'output_tokens': 3, 'requests': 2},
                                 {'observation_id': 'trl-generation:0', 'producer': 'automatic'})])
        trainer._generate_and_score_completions()
        self.assertEqual(calls[-1][1]['observation_id'], 'trl-generation:1')
        trainer.use_vllm, trainer.vllm_mode = True, 'server'
        trainer._generate_and_score_completions()
        self.assertEqual(len(calls), 2)
        trainer.vllm_mode = 'colocate'
        trainer.model = SimpleNamespace(training=False)
        trainer._generate_and_score_completions()
        self.assertEqual(len(calls), 3)
        trainer.args = SimpleNamespace(mask_truncated_completions=True)
        trainer._generate_and_score_completions()
        self.assertEqual(len(calls), 3)

    def test_observation_failure_does_not_change_generation_output(self):
        from akavion._token_usage import observed_trainer_class
        monitor = SimpleNamespace(usage=object(), errors=0)
        class Owner:
            pass
        owner = Owner()
        owner.monitor, owner.trainer = monitor, None
        output = {'prompt_mask': [[2]], 'completion_mask': [[1]]}
        class Pinned:
            _is_vlm = False
            rollout_func = None
            mask_truncated_completions = False
            args = SimpleNamespace(mask_truncated_completions=False)
            model = SimpleNamespace(training=True)
            def _generate_and_score_completions(self):
                return output
        trainer = owner.trainer = observed_trainer_class(Pinned, owner)()
        self.assertIs(trainer._generate_and_score_completions(), output)
        self.assertEqual(monitor.errors, 1)

    def test_openai_inclusive_totals_and_absent_details(self):
        result = from_openai({'prompt_tokens': 100, 'completion_tokens': 70,
                             'prompt_tokens_details': {'cached_tokens': 80},
                             'completion_tokens_details': {'reasoning_tokens': 60}})
        self.assertEqual(result, {'input_tokens': 100, 'output_tokens': 70,
                                  'cache_read_tokens': 80, 'reasoning_tokens': 60})
        self.assertEqual(from_openai({'input_tokens': 5}), {'input_tokens': 5})
        self.assertNotIn('prefill_tokens', result)

    def test_anthropic_cache_exclusive_input_becomes_inclusive(self):
        result = from_anthropic({'input_tokens': 20, 'cache_read_input_tokens': 70,
                                 'cache_creation_input_tokens': 10, 'output_tokens': 42})
        self.assertEqual(result, {'input_tokens': 100, 'cache_read_tokens': 70,
                                  'cache_write_tokens': 10, 'output_tokens': 42})
        with self.assertRaises(ValueError):
            from_anthropic({'input_tokens': (1 << 53) - 1, 'cache_read_input_tokens': 1})


if __name__ == '__main__':
    unittest.main()
