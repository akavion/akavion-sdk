"""Credential and withdrawal boundaries for durable, authenticated-only usage."""
from contextlib import ExitStack
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
from akavion import _telemetry_config as config
from akavion._token_usage import export_consent
from akavion._usage import gpu_usage_consent


class DashboardGate(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.root.chmod(0o700)
        self.token = self.root / 'private-token'
        self.token.write_text('synthetic-unit-token')
        self.token.chmod(0o600)
        self.connection = {'AKAVION_ENDPOINT': 'https://api.example.invalid',
                           'AKAVION_ORG_ID': str(uuid4()),
                           'AKAVION_TOKEN_FILE': str(self.token)}
        # Windows TLS/DPAPI initialization needs the host runtime environment
        # (notably SystemRoot). Isolate SDK settings, not the operating system.
        isolated = {name: value for name, value in os.environ.items()
                    if not name.startswith(('AKAVION_', 'OTEL_'))}
        isolated['AKAVION_CONFIG_DIR'] = str(self.root / 'account')
        environment = patch.dict(os.environ, isolated, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def test_unsigned_defaults_have_analytics_but_no_durable_collectors(self):
        self.assertTrue(config.category_enabled('hardware'))
        self.assertTrue(config.category_enabled('basic'))
        self.assertFalse(config.dashboard_configured())
        self.assertFalse(export_consent())
        self.assertFalse(gpu_usage_consent())

    @unittest.skipIf(os.name == 'nt', 'training owner inbox uses POSIX file locks')
    def test_unsigned_training_owners_create_no_inbox(self):
        from akavion import _owner_usage, _verl_usage
        context = SimpleNamespace(directory=self.root / 'not-created', telemetry_id=str(uuid4()))
        with ExitStack() as stack:
            self.assertIsNone(_owner_usage.prepare_context(stack, context, 'skyrl_grpo', single_node=True))
        ray = SimpleNamespace(is_initialized=lambda: False, init=object())
        original = ray.init
        with _verl_usage.prepare(ray, context, SimpleNamespace()) as descriptor:
            self.assertIsNone(descriptor)
        self.assertIs(ray.init, original)
        with self.assertRaisesRegex(ValueError, 'owner_usage_not_consented'):
            _owner_usage.OwnerInbox(context.directory, context.telemetry_id, 'skyrl_grpo', single_node=True)
        self.assertFalse(context.directory.exists())

    def test_only_complete_private_credentials_enable_durable_collection(self):
        with patch.dict(os.environ, self.connection), patch('akavion._transport.Client.call', side_effect=AssertionError('no network')):
            self.assertTrue(config.dashboard_configured())
            self.assertTrue(export_consent())
            self.assertEqual(gpu_usage_consent(), {'lifecycle', 'accounting'})
            for key in self.connection:
                with patch.dict(os.environ, {key: ''}):
                    self.assertFalse(config.dashboard_configured())
                    self.assertFalse(export_consent())
            self.token.unlink()
            self.assertFalse(config.dashboard_configured())
            self.assertFalse(export_consent())

    def test_saved_refusal_survives_environment_connection_override(self):
        from akavion._credentials import sign_in
        with patch('akavion._transport.Client.verify_access'):
            sign_in('https://api.example.invalid', str(uuid4()), 'synthetic-saved-token',
                    gpu_accounting=False, usage=False)
        with patch.dict(os.environ, self.connection):
            self.assertTrue(config.dashboard_configured())
            self.assertFalse(config.categories())
            self.assertFalse(export_consent())
            self.assertFalse(gpu_usage_consent())

    def test_missing_explicit_consent_is_withdrawal_not_default_on(self):
        with patch.dict(os.environ, {**self.connection, 'AKAVION_CONSENT_FILE': str(self.root / 'removed-consent')}):
            self.assertFalse(config.categories())
            self.assertFalse(export_consent())
            self.assertFalse(config.category_enabled('hardware'))


if __name__ == '__main__':
    unittest.main()
