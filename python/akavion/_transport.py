"""One bounded HTTPS client for explicitly consented pilot requests."""
from copy import copy
from http.client import HTTPConnection, HTTPException
import ipaddress
import os
from pathlib import Path
import socket
import ssl
import threading
import time
from types import SimpleNamespace
import urllib.error
import urllib.parse
import urllib.request
from uuid import UUID

from akavion_runtime.status import Refusal
from ._credentials import CredentialError
from ._files import decoded, digest, encoded, read

MAX_RESOLVE = 8192
MAX_AUTH_RESPONSE = 16384
MAX_BATCH_RESPONSE = 128 << 10
MAX_HEALTH_RESPONSE = 4096
MAX_PROFILE = 8192
REGISTER_SECONDS = 15
VERIFY_SECONDS = 5
EVENTS_SECONDS = 30
HEALTH_SECONDS = 15
SOCKET_SECONDS = 10
MAX_RETRY_AFTER = 900


class TransportError(Exception):
    def __init__(self, code, status=None, *, credential_sha256=None, retry_after=None):
        self.code, self.status = code, status
        self.credential_sha256 = credential_sha256
        self.retry_after = retry_after
        super().__init__(code)

    @property
    def credential_blocked(self):
        return self.status in (401, 403) or self.code in ('token_file_invalid', 'credential_parked')


def uuid4(value):
    parsed = UUID(value)
    if parsed.version != 4 or str(parsed) != value:
        raise ValueError('invalid_uuid')
    return value


def endpoint_origin(endpoint, dev_loopback=False):
    try:
        url = urllib.parse.urlsplit(endpoint)
        if (not endpoint.isascii() or any(c.isspace() or ord(c) < 32 for c in endpoint)
                or any(c in endpoint for c in '\\?#%') or url.path not in ('', '/')
                or url.username is not None or not url.hostname or url.port == 0):
            raise ValueError
        host = url.hostname
        if url.scheme != 'https':
            if not (url.scheme == 'http' and dev_loopback and ipaddress.ip_address(host).is_loopback):
                raise ValueError
        if ':' in host:
            host = f'[{ipaddress.IPv6Address(host).compressed}]'
        return f'{url.scheme}://{host}:{url.port or (443 if url.scheme == "https" else 80)}'
    except (AttributeError, TypeError, ValueError):
        raise TransportError('endpoint_invalid') from None


def destination():
    """Pin independently known fields without opening a token or CA file."""
    from ._credentials import CredentialError, connection_environment
    try:
        environment = connection_environment()
    except CredentialError:
        return None, None
    try:
        origin = endpoint_origin(environment.get('AKAVION_ENDPOINT', ''), environment.get('AKAVION_DEV_LOOPBACK') == '1')
    except TransportError:
        origin = None
    try:
        org = uuid4(environment.get('AKAVION_ORG_ID', ''))
    except ValueError:
        org = None
    return origin, org


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


class _TelemetryRequest:
    def __init__(self):
        self._lock = threading.Lock()
        self._abandoned = threading.Event()
        self._interrupt = None
        self.status = None
        self.retry_after = None
        self.result = self.error = None

    def check(self):
        if self._abandoned.is_set():
            raise TransportError('request_deadline')

    def track(self, raw):
        with self._lock:
            self.check()
            # Keep a plain socket handle through TLS fd transfer and through
            # HTTPConnection closing its socket while a response is still read.
            self._interrupt = raw.dup()

    def untrack(self):
        with self._lock:
            if self._interrupt is not None:
                self._interrupt.close()
                self._interrupt = None

    def abandon(self):
        self._abandoned.set()
        with self._lock:
            if self._interrupt is not None:
                try:
                    self._interrupt.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass  # A connect may still be pending. The worker checks after connect.


class _TelemetryConnection(HTTPConnection):
    def __init__(self, host, port, context, request):
        self.default_port = 443 if context is not None else 80
        super().__init__(host, port, timeout=SOCKET_SECONDS)
        self._context = context
        self._request = request

    def connect(self):
        request = self._request
        request.check()
        addresses = socket.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM)
        for family, kind, proto, _, address in addresses[:2]:
            request.check()
            raw = None
            try:
                raw = socket.socket(family, kind, proto)
                raw.settimeout(SOCKET_SECONDS)
                request.track(raw)
                request.check()
                raw.connect(address)
            except OSError:
                if raw is not None:
                    raw.close()
                request.untrack()
                continue
            except TransportError:
                if raw is not None:
                    raw.close()
                raise
            self.sock = raw
            request.check()
            if self._context is not None:
                self.sock = self._context.wrap_socket(raw, server_hostname=self.host,
                                                      do_handshake_on_connect=False)
                request.check()
                self.sock.do_handshake()
            request.check()
            return
        raise TransportError('telemetry_transport_failure')


def _retry_after(status, headers):
    if status not in (429, 503):
        return None
    raw = headers.get('Retry-After', '').strip(' \t')
    if not raw.isascii() or not raw.isdecimal():
        return None
    digits = raw.lstrip('0') or '0'
    return MAX_RETRY_AFTER if len(digits) > 3 else min(MAX_RETRY_AFTER, int(digits))


class Client:
    def __init__(self, endpoint, org, token_file, *, dev_loopback=False, ca_file=None,
                 saved_profile=False, protected_token=False):
        self.origin = endpoint_origin(endpoint, dev_loopback)
        self.org = uuid4(org)
        self.base = endpoint.rstrip('/') + '/api/v1/orgs/' + self.org
        self.token_file = Path(token_file)
        self._saved_profile = saved_profile
        self._protected_token = protected_token
        self._tls = ssl.create_default_context(cafile=ca_file)
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect(),
            urllib.request.HTTPSHandler(context=self._tls))
        self._flight = SimpleNamespace(lock=threading.Lock(), finished=threading.Event(), worker=None)
        self._background = False
        self._credential_waiting = False
        self._rejected_credential = None

    @classmethod
    def environment(cls):
        from ._credentials import CredentialError, connection_environment
        try:
            environment = connection_environment()
        except CredentialError:
            raise TransportError('credential_profile_invalid') from None
        endpoint, org, token = (environment.get(name) for name in
                                ('AKAVION_ENDPOINT', 'AKAVION_ORG_ID', 'AKAVION_TOKEN_FILE'))
        if not endpoint or not org or not token:
            raise TransportError('authorization_unavailable')
        try:
            saved = not any(key in os.environ for key in
                            ('AKAVION_ENDPOINT', 'AKAVION_ORG_ID', 'AKAVION_TOKEN_FILE'))
            return cls(endpoint, org, token, dev_loopback=os.environ.get('AKAVION_DEV_LOOPBACK') == '1',
                       ca_file=os.environ.get('AKAVION_CA_FILE'), saved_profile=saved,
                       protected_token=saved and os.name == 'nt')
        except (ValueError, OSError):
            raise TransportError('endpoint_invalid') from None

    def background_upload(self):
        # Admission and explicit sends retain their request semantics. Only
        # the live uploader and final drain share this private parking state.
        uploader = copy(self)
        uploader._background = True
        return uploader

    def usage_upload(self):
        """Independent request slot/backoff state for aggregate usage uploads."""
        uploader = self.background_upload()
        uploader._flight = SimpleNamespace(lock=threading.Lock(), finished=threading.Event(), worker=None)
        uploader._credential_waiting = False
        uploader._rejected_credential = None
        return uploader

    def _read_token(self):
        try:
            path = self.token_file
            if self._saved_profile:
                from ._credentials import saved_connection
                saved = saved_connection()
                if (saved.get('AKAVION_ENDPOINT') != self.origin
                        or saved.get('AKAVION_ORG_ID') != self.org):
                    raise ValueError
                path = Path(saved['AKAVION_TOKEN_FILE'])
            if os.name == 'nt':
                from ._credentials import read_token_file
                token = read_token_file(path, protected=self._protected_token)
            else:
                token = read(path, 4096).decode('ascii').strip()
            if not token or not all(33 <= ord(ch) <= 126 for ch in token):
                raise ValueError
            return token
        except (OSError, ValueError, UnicodeError, Refusal, CredentialError):
            raise TransportError('token_file_invalid') from None

    def credential_sha256(self):
        try:
            return digest(self._read_token().encode('ascii'))
        except TransportError:
            return None

    def ready_to_upload(self):
        if not self._credential_waiting:
            return True
        current = self.credential_sha256()
        return current is not None and current != self._rejected_credential

    def _request_token(self):
        try:
            token = self._read_token()
        except TransportError:
            if self._background:
                self._credential_waiting = True
            raise
        if self._background:
            # Recheck the very bytes that will be sent, including within a
            # multi-request pass. A file rotation can race a readiness poll.
            self._credential_waiting = self._rejected_credential == digest(token.encode('ascii'))
            if self._credential_waiting:
                raise TransportError('credential_parked')
        return token

    @staticmethod
    def _headers(token):
        return {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json',
                'Accept': 'application/json', 'User-Agent': 'akavion-sdk/0.8.0', 'Connection': 'close'}

    def _response_error(self, reply, status, token, retry_after=None):
        fingerprint = None
        if status in (401, 403):
            fingerprint = digest(token.encode('ascii'))
            if self._background:
                self._rejected_credential = fingerprint
                self._credential_waiting = True
        try:
            data = decoded(reply.read(4097))
            code = (data.get('error') or {}).get('code') if isinstance(data.get('error'), dict) else data.get('code')
        except (OSError, ValueError, AttributeError, TypeError, HTTPException, RecursionError):
            code = None
        safe = {'planner_unavailable', 'planner_timeout', 'planner_busy', 'strategy_not_approved',
                'strategy_mismatch', 'run_not_registered', 'emitter_not_seen', 'run_conflict', 'quota_exceeded',
                'invalid_event_batch', 'invalid_request', 'body_too_large'}
        return TransportError(code if isinstance(code, str) and code in safe else 'http_rejected', status,
                              credential_sha256=fingerprint, retry_after=retry_after)

    def call(self, method, path, body, limit):
        token = self._request_token()
        request = urllib.request.Request(self.base + path, data=body, method=method,
                                         headers=self._headers(token))
        try:
            with self.opener.open(request, timeout=10) as reply:
                result = reply.read(limit + 1)
                if len(result) > limit:
                    raise TransportError('response_too_large')
                return result, reply.headers
        except urllib.error.HTTPError as err:
            with err:
                error = self._response_error(err, err.code, token)
            raise error from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise TransportError('authorization_unavailable') from None

    def _telemetry_http(self, request, method, path, body, limit):
        request.check()
        token = self._request_token()
        origin = urllib.parse.urlsplit(self.origin)
        context = self._tls if origin.scheme == 'https' else None
        connection = _TelemetryConnection(origin.hostname, origin.port, context, request)
        try:
            connection.connect()
            request.check()
            route = '/api/v1/orgs/' + self.org + path
            connection.request(method, route, body, self._headers(token))
            with connection.getresponse() as reply:
                request.status = reply.status
                if not 200 <= reply.status < 300:
                    request.retry_after = _retry_after(reply.status, reply.headers)
                    raise self._response_error(reply, reply.status, token, request.retry_after)
                expected = reply.length
                result = reply.read(limit + 1)
                if len(result) > limit:
                    raise TransportError('response_too_large')
                if expected is not None and len(result) != expected:
                    raise TransportError('telemetry_transport_failure')
                return result
        finally:
            try:
                connection.close()
            finally:
                request.untrack()

    def _telemetry_call(self, method, path, body, limit, seconds):
        deadline = time.monotonic() + seconds
        request = _TelemetryRequest()
        flight = self._flight

        def work():
            try:
                request.result = self._telemetry_http(request, method, path, body, limit)
            except TransportError as err:
                # Carry closed fields only. The worker traceback holds request credentials.
                request.error = TransportError(err.code, err.status, credential_sha256=err.credential_sha256,
                                               retry_after=err.retry_after)
            except Exception:
                request.error = TransportError('telemetry_transport_failure')
            finally:
                flight.finished.set()

        # Shallow copies share the slot. A caller interrupted during start or
        # join cannot release it while the worker still owns the request.
        with flight.lock:
            if flight.worker is not None and (not flight.finished.is_set() or flight.worker.is_alive()):
                raise TransportError('transport_busy')
            worker = threading.Thread(target=work, name='akavion-telemetry-request', daemon=True)
            flight.finished.clear()
            flight.worker = worker
            try:
                worker.start()
            except RuntimeError:
                flight.worker = None
                raise TransportError('telemetry_transport_failure') from None
            except BaseException:
                request.abandon()
                raise
        try:
            worker.join(max(0, deadline - time.monotonic()))
        except BaseException:
            request.abandon()
            raise
        if worker.is_alive():
            request.abandon()
            status = request.status if request.status in (401, 403, 429, 503) else None
            raise TransportError('request_deadline', status, retry_after=request.retry_after)
        if request.error is not None:
            raise request.error
        if request.result is None:
            raise TransportError('telemetry_transport_failure')
        return request.result

    def verify_access(self, timeout_s=VERIFY_SECONDS):
        raw = self._telemetry_call('GET', '/training-runs?limit=1', None, MAX_RESOLVE, timeout_s)
        try:
            obj = decoded(raw)
        except (ValueError, RecursionError):
            raise TransportError('authorization_invalid') from None
        if not isinstance(obj, (dict, list)):
            raise TransportError('authorization_invalid')
        return obj

    def upload_usage(self, run_id, event, *, timeout_s=EVENTS_SECONDS):
        """Send immutable aggregate usage; retries preserve the event identity."""
        from ._files import encoded
        try:
            event_id = uuid4(event['event_id'])
            if event['run_id'] != run_id:
                raise ValueError
            body = encoded(event)
            if len(body) > 8192:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise TransportError('invalid_usage_event') from None
        if (type(timeout_s) not in (int, float) or not 0 < timeout_s <= EVENTS_SECONDS):
            raise TransportError('request_deadline')
        raw = self._telemetry_call('POST', self.run_path(run_id) + '/usage', body,
                                   MAX_RESOLVE, timeout_s)
        try:
            reply = decoded(raw)
            if (not isinstance(reply, dict) or set(reply) != {'event_id', 'result'}
                    or reply['event_id'] != event_id or reply['result'] not in ('accepted', 'duplicate')):
                raise ValueError
        except (TypeError, ValueError, RecursionError):
            raise TransportError('invalid_usage_ack') from None
        return reply

    def resolve(self, selector, version):
        path = '/strategies/resolve?' + urllib.parse.urlencode({'selector': selector})
        raw, _ = self.call('GET', path, None, MAX_RESOLVE)
        try:
            obj = decoded(raw)
            if obj['state'] not in ('draft', 'approved'):
                raise ValueError
            if obj['version'] != version or type(obj['version']) is not int or not isinstance(obj['config'], dict):
                raise ValueError
            return {'strategy_id': uuid4(obj['strategy_id']), 'version': version}, encoded(obj['config'])
        except (ValueError, KeyError, TypeError):
            raise TransportError('authorization_invalid') from None

    @staticmethod
    def run_path(run_id):
        return '/training-runs/' + uuid4(run_id)

    def register(self, run_id, exact_registration, *, from_drain=False, timeout_s=REGISTER_SECONDS):
        path = self.run_path(run_id)
        if from_drain:
            if (type(timeout_s) not in (int, float) or not 0 < timeout_s <= REGISTER_SECONDS):
                raise TransportError('request_deadline')
            self._telemetry_call('PUT', path, exact_registration, MAX_RESOLVE, timeout_s)
        else:
            self.call('PUT', path, exact_registration, MAX_RESOLVE)

    def authorize(self, run_id, strategy, request):
        suffix = '/authorizations?' + urllib.parse.urlencode(
            {'strategy': strategy['strategy_id'], 'version': strategy['version']})
        raw, headers = self.call('POST', self.run_path(run_id) + suffix, request, MAX_AUTH_RESPONSE)
        try:
            return raw, uuid4(headers['X-Authorization-Id'])
        except (AttributeError, TypeError, ValueError):
            raise TransportError('authorization_invalid') from None

    def events(self, run_id, batch, *, timeout_s=EVENTS_SECONDS):
        if type(timeout_s) not in (int, float) or not 0 < timeout_s <= EVENTS_SECONDS:
            raise TransportError("request_deadline")
        return self._telemetry_call('POST', self.run_path(run_id) + '/events/batch',
                                    batch, MAX_BATCH_RESPONSE, timeout_s)

    def health(self, run_id, snapshot, *, timeout_s=HEALTH_SECONDS):
        if type(timeout_s) not in (int, float) or not 0 < timeout_s <= HEALTH_SECONDS:
            raise TransportError("request_deadline")
        return self._telemetry_call('PUT', self.run_path(run_id) + '/health',
                                    snapshot, MAX_HEALTH_RESPONSE, timeout_s)

    def upload_profile(self, raw):
        if len(raw) > MAX_PROFILE:
            raise TransportError('profile_binding_mismatch')
        return self.call('POST', '/profiles', raw, MAX_RESOLVE)[0]
