"""Dependency-free CLI account setup, shared by control and native packages."""
import argparse
import json
import os
import re
import ssl
import sys
import threading
import time
from types import SimpleNamespace
import urllib.parse
import webbrowser

from ._credentials import (CONNECTION_KEYS, CredentialError, DEFAULT_ENDPOINT, connection_environment,
                           read_token_file, sign_in, sign_out)
from ._transport import Client, TransportError, _TelemetryConnection, endpoint_origin, uuid4
from ._files import decoded, encoded


def _add_account_commands(commands):
    login = commands.add_parser('login', help='Connect this device through browser sign-in')
    login.add_argument('--endpoint', default=DEFAULT_ENDPOINT)
    login.add_argument('--org', help='Require the browser-selected organization to match this UUID')
    login.add_argument('--device-name', default='Akavion CLI', help='Name shown when approving this device')
    login.add_argument('--token-file', help='Advanced: use an existing private API-token file')
    login.add_argument('--no-browser', action='store_true',
                       help='Opt in to device authorization without a local browser (required in scripts/SSH)')
    login.add_argument('--gpu-accounting', action=argparse.BooleanOptionalAction, default=None,
                       help='Consent to GPU accounting and minimum run lifecycle metadata')
    login.add_argument('--usage', action=argparse.BooleanOptionalAction, default=None,
                       help='Consent to aggregate token counts; requires --gpu-accounting for run registration')
    commands.add_parser('logout', help='Remove this CLI profile and its saved API token')
    status = commands.add_parser('status', help='Show account setup without displaying secrets')
    status.add_argument('--verify', action='store_true', help='Verify access with the platform (5 s limit)')


def add_commands(commands):
    _add_account_commands(commands)
    auth = commands.add_parser('auth', help='Connect and manage this device')
    _add_account_commands(auth.add_subparsers(dest='auth_command', required=True))


class DeviceClient(Client):
    """Unauthenticated HTTPS with the existing hard deadline/socket cancellation."""
    def __init__(self, origin):
        self.origin = endpoint_origin(origin)
        self._tls = ssl.create_default_context()
        self._flight = SimpleNamespace(lock=threading.Lock(), finished=threading.Event(), worker=None)

    def _telemetry_http(self, request, method, path, body, limit):
        origin = urllib.parse.urlsplit(self.origin)
        connection = _TelemetryConnection(origin.hostname, origin.port, self._tls, request)
        try:
            request.check()
            connection.connect()
            request.check()
            connection.request(method, path, body, {'Content-Type': 'application/json',
                               'Accept': 'application/json', 'Connection': 'close'})
            with connection.getresponse() as reply:
                raw = reply.read(limit + 1)
                if len(raw) > limit:
                    raise TransportError('response_too_large')
                if reply.status not in (200, 201, 400, 429):
                    raise TransportError('device_authorization_unavailable', reply.status)
                if reply.status in (400, 429):
                    if reply.status == 429:
                        try:
                            rejection = decoded(raw)
                        except (ValueError, TypeError, RecursionError):
                            rejection = None
                        if isinstance(rejection, dict) and rejection.get('error') == 'quota_exceeded':
                            raise TransportError('device_token_quota_exceeded', 429)
                        raise TransportError('device_rate_limited', 429)
                    result = decoded(raw)
                    allowed = ('authorization_pending', 'slow_down', 'expired_token', 'access_denied')
                    if not isinstance(result, dict) or result.get('error') not in allowed:
                        raise TransportError('invalid_device_response')
                return raw
        finally:
            connection.close()
            request.untrack()

    def post(self, path, body, *, seconds=5):
        try:
            result = decoded(self._telemetry_call('POST', path, encoded(body), 8192, seconds))
            if not isinstance(result, dict):
                raise ValueError
            return result
        except (ValueError, TypeError, RecursionError):
            raise TransportError('invalid_device_response') from None


def _browser_available():
    graphical = (sys.platform in ('darwin', 'win32')
                 or os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
    return bool(graphical and not os.environ.get('SSH_CONNECTION'))


def _open_browser(url, disabled):
    if not disabled and _browser_available():
        try:
            webbrowser.open(url)
        except (webbrowser.Error, OSError):
            print('akavion: open the sign-in URL in your browser to continue.', file=sys.stderr)


def _browser_login(origin, options):
    requested_org = uuid4(options.org) if options.org else None
    if not options.no_browser and (not sys.stdin.isatty() or not _browser_available()):
        raise CredentialError('device_login_requires_no_browser_in_headless_session')
    client = DeviceClient(origin)
    body = {'device_name': options.device_name}
    if requested_org is not None:
        body['org_id'] = requested_org
    result = client.post('/api/v1/auth/device', body)
    code, public_code = result.get('device_code'), result.get('user_code')
    seconds, interval = result.get('expires_in'), result.get('interval')
    # Only the short public confirmation code belongs in a browser URL. Construct
    # the URL locally; never trust a server-supplied credential-bearing redirect.
    if (not isinstance(code, str) or not re.fullmatch('[A-Za-z0-9_-]{32,256}', code)
            or not isinstance(public_code, str) or not re.fullmatch('[A-Z0-9-]{6,16}', public_code)
            or type(seconds) is not int or not 1 <= seconds <= 900
            or type(interval) is not int or not 1 <= interval <= 30
            or result.get('verification_uri') not in ('/auth/device', origin + '/auth/device')):
        raise TransportError('invalid_device_response')
    url = origin + '/auth/device?user_code=' + urllib.parse.quote(public_code, safe='')
    complete = result.get('verification_uri_complete')
    if complete not in (url, '/auth/device?user_code=' + public_code):
        raise TransportError('invalid_device_response')
    deadline = time.monotonic() + seconds
    print('Open ' + url + ' and confirm code ' + public_code + ' to connect this device.')
    _open_browser(url, options.no_browser)
    retry_interval = interval
    while time.monotonic() < deadline:
        time.sleep(min(retry_interval, max(0, deadline - time.monotonic())))
        if time.monotonic() >= deadline:
            break
        try:
            reply = client.post('/api/v1/auth/device/token', {'device_code': code},
                                seconds=min(5, max(0, deadline - time.monotonic())))
        except TransportError as error:
            if error.code == 'device_token_quota_exceeded':
                raise
            if error.status == 429 or (error.status is not None and 500 <= error.status <= 599) or error.code in (
                    'telemetry_transport_failure', 'request_deadline', 'transport_busy'):
                if error.status == 429:
                    interval = min(interval + 5, 60)
                retry_interval = min(max(interval, retry_interval * 2), 60)
                continue
            raise
        retry_interval = interval
        error = reply.get('error')
        if error == 'authorization_pending':
            continue
        if error == 'slow_down':
            interval = min(interval + 5, 60)
            retry_interval = interval
            continue
        if error in ('access_denied', 'expired_token'):
            raise CredentialError('device_' + error)
        if error is not None:
            raise TransportError('invalid_device_response')
        token, org = reply.get('access_token'), reply.get('org_id')
        try:
            org = uuid4(org)
        except (ValueError, TypeError, AttributeError):
            raise TransportError('invalid_device_response') from None
        if requested_org is not None and org != requested_org:
            raise CredentialError('device_organization_mismatch')
        if not isinstance(token, str):
            raise TransportError('invalid_device_response')
        return org, token
    raise CredentialError('device_authorization_expired')


def account_command(options):
    if options.command == 'auth':
        options.command = options.auth_command
    if options.command not in ('login', 'logout', 'status'):
        return None
    try:
        if options.command == 'login':
            from ._telemetry_config import categories, usage_enabled, disabled
            if options.gpu_accounting is None:
                options.gpu_accounting = {'lifecycle', 'accounting'} <= categories()
            if options.usage is None:
                options.usage = options.gpu_accounting and usage_enabled()
            if disabled():
                options.gpu_accounting = options.usage = False
            origin = endpoint_origin(options.endpoint)
            if options.usage and not options.gpu_accounting:
                raise CredentialError('usage_requires_gpu_accounting_consent')
            if (not 1 <= len(options.device_name) <= 80
                    or not options.device_name.isascii()
                    or any(ord(c) < 32 or ord(c) == 127 for c in options.device_name)):
                raise CredentialError('invalid_device_name')
            if options.token_file:
                if not options.org:
                    raise CredentialError('organization_required_use_org')
                org = uuid4(options.org)
                token = read_token_file(options.token_file)
            else:
                org, token = _browser_login(origin, options)
            sign_in(origin, org, token, gpu_accounting=options.gpu_accounting, usage=options.usage)
            print(json.dumps(dict(status='signed_in', organization=org, endpoint=origin,
                                  gpu_accounting=options.gpu_accounting, usage=options.usage), sort_keys=True))
            if any(key in os.environ for key in CONNECTION_KEYS):
                print('akavion: environment connection settings override the saved profile; '
                      'unset all three AKAVION_ENDPOINT, AKAVION_ORG_ID and AKAVION_TOKEN_FILE '
                      'to use this sign-in.', file=sys.stderr)
        elif options.command == 'logout':
            sign_out()
            print('Signed out. Existing environment credentials and pending usage records are unchanged.')
        else:
            environment = connection_environment()
            configured = all(environment.get(name) for name in
                             ('AKAVION_ENDPOINT', 'AKAVION_ORG_ID', 'AKAVION_TOKEN_FILE'))
            explicit = any(key in os.environ for key in CONNECTION_KEYS)
            result = dict(status='configured' if configured else 'signed_out',
                          source='environment' if explicit else 'saved_profile')
            if explicit and not configured:
                result['reason'] = 'partial_environment_overrides_saved_profile'
            if configured:
                result.update(endpoint=endpoint_origin(environment['AKAVION_ENDPOINT'],
                              environment.get('AKAVION_DEV_LOOPBACK') == '1'),
                              organization=uuid4(environment['AKAVION_ORG_ID']))
                if options.verify:
                    Client.environment().verify_access()
                    result['status'] = 'verified'
            print(json.dumps(result, sort_keys=True))
            if not configured:
                return 3
        return 0
    except KeyboardInterrupt:
        print('akavion: sign_in_cancelled', file=sys.stderr)
        return 130
    except TransportError as error:
        print('akavion: ' + error.code, file=sys.stderr)
        if error.code == 'device_token_quota_exceeded':
            print('Revoke an unused CLI credential in dashboard settings, then sign in again.', file=sys.stderr)
    except CredentialError as error:
        print('akavion: ' + str(error), file=sys.stderr)
    except (OSError, ValueError, UnicodeError, EOFError):
        print('akavion: account_setup_failed', file=sys.stderr)
    return 3
