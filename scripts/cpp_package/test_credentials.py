"""Account setup isolation, secret custody, CLI behavior and transport contracts."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python'))
from akavion import _credentials as credentials
from akavion.__main__ import main
from akavion._transport import Client, TransportError, destination

ORG = '11111111-2222-4333-8444-555555555555'
OTHER_ORG = 'aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee'
TOKEN = 'synthetic-private-api-token'


class Credentials(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / 'config'
        environment = {name: value for name, value in os.environ.items() if not name.startswith('AKAVION_')}
        environment['AKAVION_CONFIG_DIR'] = str(self.root)
        self.env = patch.dict(os.environ, environment, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.verify = patch.object(Client, 'verify_access', return_value={'items': []})
        self.verified = self.verify.start()
        self.addCleanup(self.verify.stop)

    def login(self, **kwargs):
        credentials.sign_in('https://app.akavion.com', ORG, TOKEN, **kwargs)

    def test_login_sets_connection_and_separate_explicit_consents_without_exporting_token(self):
        self.login(gpu_accounting=True, usage=True)
        self.verified.assert_called_once_with()
        client = Client.environment()
        self.assertEqual(client.org, ORG)
        self.assertEqual(client._read_token(), TOKEN)
        self.assertEqual(destination(), ('https://app.akavion.com:443', ORG))
        saved = credentials.saved_connection()
        self.assertNotIn(TOKEN, (self.root / 'config.json').read_text())
        self.assertNotIn('AKAVION_TOKEN_FILE', os.environ)
        self.assertEqual(json.loads(Path(saved['AKAVION_USAGE_CONSENT_FILE']).read_bytes()),
                         dict(schema='akavion.usage-consent.v1', enabled=True))
        if os.name != 'nt':
            self.assertEqual(Path(saved['AKAVION_TOKEN_FILE']).stat().st_mode & 0o777, 0o600)
            self.assertEqual(self.root.stat().st_mode & 0o777, 0o700)

    def test_login_alone_never_consents_to_usage(self):
        self.login()
        saved = credentials.saved_connection()
        self.assertTrue(all(name not in saved for name in credentials.CONSENT_KEYS))

    def test_actor_environment_keeps_saved_rotation_and_forwards_explicit_usage_consent(self):
        self.login(gpu_accounting=True, usage=True)
        forwarded = credentials.coordinator_environment()
        self.assertEqual(forwarded, {'AKAVION_CONFIG_DIR': str(self.root)})
        with patch.dict(os.environ, {'AKAVION_ENDPOINT': 'https://example.com',
                                    'AKAVION_USAGE_CONSENT_FILE': '/private/consent.json'}):
            forwarded = credentials.coordinator_environment()
            self.assertEqual(forwarded['AKAVION_ENDPOINT'], 'https://example.com')
            self.assertEqual(forwarded['AKAVION_USAGE_CONSENT_FILE'], '/private/consent.json')
            self.assertNotIn('AKAVION_TOKEN_FILE', forwarded)

    def test_explicit_partial_environment_cannot_send_saved_secret_to_another_destination(self):
        self.login()
        for variable, value in (('AKAVION_ENDPOINT', 'https://example.com'),
                                ('AKAVION_ORG_ID', OTHER_ORG), ('AKAVION_TOKEN_FILE', '')):
            with self.subTest(variable=variable), patch.dict(os.environ, {variable: value}):
                with self.assertRaises(TransportError):
                    Client.environment()
                self.assertNotIn('AKAVION_CONSENT_FILE', credentials.connection_environment())

    def test_rejected_login_preserves_previous_verified_credentials(self):
        self.login()
        saved = credentials.saved_connection()
        self.verified.side_effect = TransportError('http_rejected', 401)
        with self.assertRaises(TransportError):
            credentials.sign_in('https://example.com', OTHER_ORG, 'different-secret')
        self.assertEqual(saved, credentials.saved_connection())
        self.assertEqual(Client.environment()._read_token(), TOKEN)

    def test_rotation_removes_old_secret_and_logout_keeps_unrelated_environment(self):
        self.login()
        live_client = Client.environment()
        old = Path(credentials.saved_connection()['AKAVION_TOKEN_FILE'])
        self.login(gpu_accounting=True)
        self.assertFalse(old.exists())
        self.assertEqual(live_client._read_token(), TOKEN)
        current = Path(credentials.saved_connection()['AKAVION_TOKEN_FILE'])
        with patch.dict(os.environ, {'AKAVION_ENDPOINT': 'https://example.com'}):
            self.assertTrue(credentials.sign_out())
            self.assertEqual(os.environ['AKAVION_ENDPOINT'], 'https://example.com')
        self.assertFalse(current.exists())
        self.assertEqual(credentials.saved_connection(), {})
        self.assertFalse(credentials.sign_out())
        with self.assertRaises(TransportError):
            live_client._read_token()

    def test_saved_client_never_follows_credentials_to_another_organization(self):
        self.login()
        client = Client.environment()
        credentials.sign_in('https://app.akavion.com', OTHER_ORG, 'other-private-token')
        with self.assertRaises(TransportError):
            client._read_token()

    def test_failed_publication_removes_new_secret_and_keeps_old_profile(self):
        self.login()
        previous = credentials.saved_connection()
        with patch.object(credentials, '_publish', side_effect=OSError('synthetic failure')):
            with self.assertRaises(OSError):
                self.login()
        self.assertEqual(credentials.saved_connection(), previous)
        self.assertEqual(len(list(self.root.glob('*/token'))), 1)

    def test_failed_sync_after_replace_retains_active_credential(self):
        self.login()
        original = credentials._publish
        def fail_after_replace(root, profile):
            original(root, profile)
            raise OSError('synthetic fsync failure after replace')
        with patch.object(credentials, '_publish', side_effect=fail_after_replace):
            with self.assertRaisesRegex(credentials.CredentialError, 'signed_in_sync_unconfirmed'):
                self.login()
        self.assertEqual(Client.environment()._read_token(), TOKEN)
        self.assertEqual(len(list(self.root.glob('*/token'))), 1)

    @unittest.skipIf(os.name == 'nt', 'POSIX profile recovery')
    def test_login_and_logout_can_recover_broken_profiles_without_following_paths(self):
        self.login()
        (self.root / 'config.json').chmod(0o644)
        self.login()
        self.assertEqual(Client.environment()._read_token(), TOKEN)
        (self.root / 'config.json').write_text('{"schema":"broken"}')
        self.assertFalse(credentials.sign_out())
        self.assertEqual(credentials.saved_connection(), {})
        self.assertEqual(list(self.root.glob('*/token')), [])

    def test_doctor_reports_broken_profile_as_json(self):
        self.login()
        (self.root / 'config.json').write_text('{}')
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(['doctor']), 3)
        result = json.loads(output.getvalue())
        self.assertEqual(result['token'], 'credential_profile_invalid')
        self.assertEqual(result['consent'], 'credential_profile_invalid')

    def test_binary_flag_is_used_for_secret_reads_writes_and_lock(self):
        sentinel = 1 << 29
        original = os.open
        flags_seen = []
        def open_binary(path, flags, *args, **kwargs):
            if Path(path).name in ('token', 'config.json', '.config.lock') or '.config-' in Path(path).name:
                flags_seen.append(flags)
            return original(path, flags & ~sentinel, *args, **kwargs)
        with patch.object(os, 'O_BINARY', sentinel, create=True), patch.object(os, 'open', side_effect=open_binary):
            self.login()
            saved = credentials.saved_connection()
            self.assertEqual(credentials.read_token_file(saved['AKAVION_TOKEN_FILE']), TOKEN)
        self.assertTrue(flags_seen)
        self.assertTrue(all(flags & sentinel for flags in flags_seen))

    @unittest.skipIf(os.name == 'nt', 'POSIX ownership and permissions')
    def test_public_or_symlinked_config_and_token_are_refused(self):
        self.login()
        path = self.root / 'config.json'
        path.chmod(0o644)
        with self.assertRaises(credentials.CredentialError):
            credentials.saved_connection()
        path.chmod(0o600)
        token = Path(credentials.saved_connection()['AKAVION_TOKEN_FILE'])
        target = token.with_name('other')
        token.rename(target)
        token.symlink_to(target)
        with self.assertRaises(TransportError):
            Client.environment()._read_token()
        token.unlink()
        token.symlink_to('missing')
        with self.assertRaises(TransportError):
            Client.environment()._read_token()

    def test_cli_file_login_status_and_logout_have_no_secrets_in_output(self):
        token = Path(self.temporary.name) / 'input-token'
        token.write_text(TOKEN)
        token.chmod(0o600)
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            self.assertEqual(main(['login', '--org', ORG, '--token-file', str(token),
                                   '--gpu-accounting', '--usage']), 0)
            self.assertEqual(main(['status', '--verify']), 0)
            self.assertEqual(main(['logout']), 0)
            self.assertEqual(main(['status']), 3)
        self.assertNotIn(TOKEN, output.getvalue())
        self.assertIn('signed_in', output.getvalue())
        self.assertIn('verified', output.getvalue())

    def device_result(self, **changes):
        result = dict(device_code='d' * 64, user_code='ABCD-EFGH',
                      verification_uri='/auth/device',
                      verification_uri_complete='/auth/device?user_code=ABCD-EFGH',
                      expires_in=600, interval=5)
        result.update(changes)
        return result

    def browser_login(self, replies, arguments=None):
        output = io.StringIO()
        from akavion import _auth_cli
        clock = [0.0]
        def sleep(seconds):
            clock[0] += seconds
        with patch('sys.stdin.isatty', return_value=True), \
                patch.object(_auth_cli, '_browser_available', return_value=True), \
                patch.object(_auth_cli.DeviceClient, 'post', side_effect=replies) as post, \
                patch.object(_auth_cli.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(_auth_cli.time, 'sleep', side_effect=sleep), \
                patch.object(_auth_cli, '_open_browser') as browser, \
                redirect_stdout(output), redirect_stderr(output):
            code = main(arguments or ['auth', 'login', '--gpu-accounting', '--usage'])
        return code, output.getvalue(), post, browser, clock[0]

    def test_browser_login_polls_and_saves_without_token_or_device_secret_output(self):
        replies = [self.device_result(), {'error': 'authorization_pending'},
                   {'error': 'slow_down'}, dict(access_token=TOKEN, org_id=ORG, expires_at=12345)]
        code, output, post, browser, elapsed = self.browser_login(replies)
        self.assertEqual(code, 0)
        self.assertEqual(elapsed, 20)
        self.assertEqual(Client.environment()._read_token(), TOKEN)
        self.assertIn('ABCD-EFGH', output)
        self.assertNotIn(TOKEN, output)
        self.assertNotIn('d' * 64, output)
        browser.assert_called_once_with('https://app.akavion.com:443/auth/device?user_code=ABCD-EFGH', False)
        self.assertEqual(post.call_args_list[0].args,
                         ('/api/v1/auth/device', {'device_name': 'Akavion CLI'}))
        self.assertTrue(credentials.saved_connection().get('AKAVION_USAGE_CONSENT_FILE'))

    def test_browser_login_rejects_untrusted_urls_codes_bounds_and_noninteger_times(self):
        for change in ({'verification_uri': 'https://evil.example/auth/device'},
                       {'verification_uri_complete': 'https://evil.example/?token=secret'},
                       {'verification_uri_complete': '/auth/device?user_code=ABCD-EFGH&secret=x'},
                       {'device_code': 'short'}, {'user_code': '\x1b[31m'},
                       {'expires_in': True}, {'expires_in': 901}, {'interval': 0}):
            with self.subTest(change=change):
                code, output, post, browser, _ = self.browser_login([self.device_result(**change)])
                self.assertEqual(code, 3)
                self.assertIn('invalid_device_response', output)
                browser.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_browser_terminal_errors_expiry_org_mismatch_and_cancel_preserve_profile(self):
        self.login()
        old = credentials.saved_connection()
        for reply in ({'error': 'access_denied'}, {'error': 'expired_token'},
                      {'error': 'unexpected_secret_string'}, dict(access_token=TOKEN, org_id=OTHER_ORG)):
            code, output, _, _, _ = self.browser_login([self.device_result(), reply],
                                                      ['auth', 'login', '--org', ORG])
            self.assertEqual(code, 3)
            self.assertEqual(credentials.saved_connection(), old)
        code, output, post, _, elapsed = self.browser_login([self.device_result(expires_in=1)])
        self.assertEqual((code, elapsed, post.call_count), (3, 1, 1))
        self.assertIn('device_authorization_expired', output)
        code, output, _, _, _ = self.browser_login([self.device_result(), KeyboardInterrupt()])
        self.assertEqual(code, 130)
        self.assertNotIn('Traceback', output)
        self.assertEqual(credentials.saved_connection(), old)

    def test_browser_login_default_reporting_and_explicit_optout(self):
        code, _, post, _, _ = self.browser_login([], ['auth', 'login', '--usage', '--no-gpu-accounting'])
        self.assertEqual(code, 3)
        post.assert_not_called()
        code, _, _, _, _ = self.browser_login([self.device_result(), dict(access_token=TOKEN, org_id=ORG)],
                                             ['login', '--no-browser'])
        self.assertEqual(code, 0)
        self.assertTrue(all(k in credentials.saved_connection() for k in credentials.CONSENT_KEYS))

    def test_device_login_requires_explicit_opt_in_in_scripts_and_headless_sessions(self):
        from akavion import _auth_cli
        for tty, graphical in ((False, True), (True, False)):
            with patch('sys.stdin.isatty', return_value=tty), \
                    patch.object(_auth_cli, '_browser_available', return_value=graphical), \
                    patch.object(_auth_cli.DeviceClient, 'post') as post, \
                    redirect_stderr(io.StringIO()):
                self.assertEqual(main(['auth', 'login']), 3)
                post.assert_not_called()
        with patch('sys.stdin.isatty', return_value=False), \
                patch.object(_auth_cli.DeviceClient, 'post', side_effect=[self.device_result(),
                    dict(access_token=TOKEN, org_id=ORG)]), \
                patch.object(_auth_cli.time, 'sleep'), redirect_stdout(io.StringIO()):
            self.assertEqual(main(['auth', 'login', '--no-browser']), 0)

    def test_poll_retries_transient_errors_and_rate_limits_with_bounded_backoff(self):
        replies = [self.device_result(), TransportError('request_deadline'),
                   TransportError('device_authorization_unavailable', 503),
                   TransportError('device_rate_limited', 429),
                   dict(access_token=TOKEN, org_id=ORG)]
        code, _, post, _, elapsed = self.browser_login(replies)
        self.assertEqual((code, elapsed), (0, 75))
        self.assertTrue(all(0 < c.kwargs['seconds'] <= 5 for c in post.call_args_list[1:]))
        code, output, post, _, elapsed = self.browser_login([
            self.device_result(expires_in=12), TransportError('request_deadline')])
        self.assertEqual((code, elapsed, post.call_count), (3, 12, 2))
        self.assertIn('device_authorization_expired', output)

    def test_requested_org_is_bound_before_browser_approval(self):
        code, output, post, _, _ = self.browser_login(
            [self.device_result(), dict(access_token=TOKEN, org_id=OTHER_ORG)],
            ['auth', 'login', '--org', ORG])
        self.assertEqual(code, 3)
        self.assertIn('device_organization_mismatch', output)
        self.assertEqual(post.call_args_list[0].args[1]['org_id'], ORG)
        self.assertFalse(self.root.exists())

    def test_device_name_matches_backend_printable_ascii_label_contract(self):
        for name in ('', 'x' * 81, 'münchen', 'line\nbreak'):
            code, output, post, _, _ = self.browser_login([], ['auth', 'login', '--device-name', name])
            self.assertEqual(code, 3)
            self.assertIn('invalid_device_name', output)
            post.assert_not_called()
        code, _, post, _, _ = self.browser_login(
            [self.device_result(), dict(access_token=TOKEN, org_id=ORG)],
            ['auth', 'login', '--device-name', 'x' * 80])
        self.assertEqual(code, 0)
        self.assertEqual(post.call_args_list[0].args[1]['device_name'], 'x' * 80)

    def test_device_token_quota_is_actionable_without_polling_until_expiry(self):
        from akavion import _auth_cli
        client = _auth_cli.DeviceClient('https://app.akavion.com')
        with patch.object(_auth_cli, '_TelemetryConnection') as connection:
            reply = connection.return_value.getresponse.return_value.__enter__.return_value
            reply.status = 429
            reply.read.return_value = b'{"error":"quota_exceeded"}'
            with self.assertRaisesRegex(TransportError, 'device_token_quota_exceeded'):
                client._telemetry_http(Mock(), 'POST', '/api/v1/auth/device/token', b'{}', 8192)
        code, output, post, _, elapsed = self.browser_login([
            self.device_result(), TransportError('device_token_quota_exceeded', 429)])
        self.assertEqual((code, post.call_count, elapsed), (3, 2, 5))
        self.assertIn('Revoke an unused CLI credential', output)
        self.assertNotIn('device_authorization_expired', output)
        self.assertFalse(self.root.exists())

    def test_browser_open_handles_headless_and_launch_failure(self):
        from akavion import _auth_cli
        import webbrowser
        with patch.dict(os.environ, {'SSH_CONNECTION': 'synthetic'}), patch('webbrowser.open') as opened:
            _auth_cli._open_browser('https://app.akavion.com/auth/device', False)
            opened.assert_not_called()
        with patch.dict(os.environ, {'DISPLAY': ':synthetic', 'SSH_CONNECTION': ''}), \
                patch('webbrowser.open', side_effect=webbrowser.Error('synthetic')), \
                redirect_stderr(io.StringIO()):
            _auth_cli._open_browser('https://app.akavion.com/auth/device', False)

    def test_device_transport_bounds_and_sanitizes_responses(self):
        from akavion import _auth_cli
        client = _auth_cli.DeviceClient('https://app.akavion.com')
        body = {'device_code': 'd' * 64}
        with patch.object(client, '_telemetry_call', return_value=b'{"error":"authorization_pending"}') as call:
            self.assertEqual(client.post('/api/v1/auth/device/token', body),
                             {'error': 'authorization_pending'})
            self.assertEqual(call.call_args.args[-2:], (8192, 5))
        for raw in (b'[]', b'{"device_code":"x","device_code":"y"}', b'{'):
            with patch.object(client, '_telemetry_call', return_value=raw):
                with self.assertRaisesRegex(TransportError, 'invalid_device_response'):
                    client.post('/api/v1/auth/device/token', body)

    def test_device_transport_never_redirects_or_sends_bearer_credentials(self):
        from akavion import _auth_cli
        client = _auth_cli.DeviceClient('https://app.akavion.com')
        request = Mock()
        with patch.object(_auth_cli, '_TelemetryConnection') as connection:
            reply = connection.return_value.getresponse.return_value.__enter__.return_value
            reply.status = 302
            reply.read.return_value = b'{}'
            with self.assertRaises(TransportError):
                client._telemetry_http(request, 'POST', '/api/v1/auth/device', b'{}', 8192)
            headers = connection.return_value.request.call_args.args[-1]
            self.assertNotIn('Authorization', headers)
            connection.return_value.close.assert_called_once_with()

    def test_usage_transport_pins_run_event_identity_and_exact_ack(self):
        self.login()
        client = Client.environment()
        event = dict(event_id=str(uuid4()), run_id=str(uuid4()), counters={'input_tokens': 5})
        reply = dict(event_id=event['event_id'], result='accepted')
        with patch.object(client, '_telemetry_call', return_value=json.dumps(reply).encode()) as request:
            self.assertEqual(client.upload_usage(event['run_id'], event), reply)
            self.assertEqual(request.call_args.args[1], '/training-runs/' + event['run_id'] + '/usage')
        with patch.object(client, '_telemetry_call', return_value=b'{"result":"accepted"}'):
            with self.assertRaises(TransportError):
                client.upload_usage(event['run_id'], event)
        with self.assertRaises(TransportError):
            client.upload_usage(str(uuid4()), event)

    def test_strict_flush_reports_quarantined_usage_after_native_success(self):
        from akavion._telemetry import _counts
        self.login()
        run = Path(self.temporary.name) / 'run'
        quarantine = run / 'usage' / 'quarantine' / 'aa'
        for directory in (run, run / 'usage', run / 'usage' / 'quarantine', quarantine):
            directory.mkdir(mode=0o700)
        (quarantine / ('a' * 64 + '.json')).write_text('{}')
        report = SimpleNamespace(counts=_counts(), health=None)
        output = io.StringIO()
        with patch('akavion.__main__._flush_report', return_value=report), \
                redirect_stdout(output), redirect_stderr(output):
            self.assertEqual(main(['flush', '--dir', str(run), '--strict']), 4)
        self.assertIn('quarantined=1', output.getvalue())


if __name__ == '__main__':
    unittest.main()
