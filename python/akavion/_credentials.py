"""Local CLI credentials, separate from training artifacts and export consent.

An explicit connection environment replaces the entire saved connection. Never
combine a saved secret with a caller-supplied endpoint or organization.
"""
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import stat
import tempfile
from uuid import uuid4

DEFAULT_ENDPOINT = 'https://app.akavion.com'
CONNECTION_KEYS = ('AKAVION_ENDPOINT', 'AKAVION_ORG_ID', 'AKAVION_TOKEN_FILE')
CONSENT_KEYS = ('AKAVION_CONSENT_FILE', 'AKAVION_USAGE_CONSENT_FILE')
_DPAPI = b'AKAVION-DPAPI-v1\n'


class CredentialError(Exception):
    pass


def config_directory():
    if value := os.environ.get('AKAVION_CONFIG_DIR'):
        return Path(value).absolute()
    if os.name == 'nt':
        base = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local'))
    else:
        base = Path(os.environ.get('XDG_CONFIG_HOME', Path.home() / '.config'))
    return base / 'akavion'


def _private(info, directory=False):
    valid = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    if not valid or (os.name != 'nt' and (info.st_mode & 0o077 or info.st_uid != os.geteuid())):
        raise CredentialError('credentials_not_private')


def _directory(path, create=False):
    if create:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    _private(path.lstat(), directory=True)
    return path


def _read(path, cap=8192):
    # lstat rejects links even on platforms without O_NOFOLLOW; validate the
    # opened inode too. The private parent prevents untrusted entry replacement.
    _private(path.lstat())
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0)
                 | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        _private(info)
        if info.st_size > cap:
            raise CredentialError('credential_file_invalid')
        raw = stream.read(cap + 1)
    if not raw or len(raw) > cap:
        raise CredentialError('credential_file_invalid')
    return raw


def _sync(directory):
    if os.name != 'nt':
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _write(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                 | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    _sync(path.parent)


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=pairs)


def _dpapi(raw, *, decrypt=False):
    """Windows user-bound secret storage through the OS, with UI disabled."""
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('data', ctypes.POINTER(ctypes.c_ubyte))]

    buffer = ctypes.create_string_buffer(raw)
    source = Blob(len(raw), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    target = Blob()
    crypt = ctypes.WinDLL('crypt32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    function = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    function.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    function.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    if not function(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target)):
        raise CredentialError('credential_protection_failed')
    try:
        return ctypes.string_at(target.data, target.size)
    finally:
        kernel.LocalFree(target.data)


def read_token_file(path, *, protected=False):
    raw = _read(Path(path))
    if protected and not raw.startswith(_DPAPI):
        raise CredentialError('credential_protection_required')
    if raw.startswith(_DPAPI):
        if os.name != 'nt':
            raise CredentialError('credential_platform_mismatch')
        raw = _dpapi(raw[len(_DPAPI):], decrypt=True)
    token = raw.decode('ascii').strip()
    if not token or len(token) > 4096 or not all(33 <= ord(char) <= 126 for char in token):
        raise CredentialError('token_file_invalid')
    return token


def _profile(root):
    raw = _read(root / 'config.json')
    if os.name == 'nt':
        if not raw.startswith(_DPAPI):
            raise CredentialError('credential_profile_invalid')
        raw = _dpapi(raw[len(_DPAPI):], decrypt=True)
    value = _json(raw)
    if not isinstance(value, dict) or value.get('schema') != 'akavion.credentials.v1':
        raise CredentialError('credential_profile_invalid')
    if value == {'schema': 'akavion.credentials.v1', 'signed_out': True}:
        return None
    if (set(value) != {'schema', 'endpoint', 'org_id', 'account', 'gpu_accounting', 'usage'}
            or type(value['gpu_accounting']) is not bool or type(value['usage']) is not bool
            or any(type(value[key]) is not str for key in ('endpoint', 'org_id', 'account'))):
        raise CredentialError('credential_profile_invalid')
    from ._transport import TransportError, endpoint_origin, uuid4 as checked_uuid
    try:
        checked_uuid(value['account'])
        checked_uuid(value['org_id'])
        if value['endpoint'] != endpoint_origin(value['endpoint']):
            raise ValueError
    except (ValueError, TransportError):
        raise CredentialError('credential_profile_invalid') from None
    return value


def saved_connection():
    root = config_directory()
    if not root.exists():
        return {}
    try:
        _directory(root)
        if not (root / 'config.json').exists():
            return {}
        profile = _profile(root)
        if profile is None:
            return {}
        account = _directory(root / profile['account'])
        result = dict(zip(CONNECTION_KEYS, (profile['endpoint'], profile['org_id'], str(account / 'token'))))
        if profile['gpu_accounting']:
            result[CONSENT_KEYS[0]] = str(account / 'consent.json')
        if profile['usage']:
            result[CONSENT_KEYS[1]] = str(account / 'usage-consent.json')
        return result
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise CredentialError('credential_profile_invalid') from None


def connection_environment():
    if any(key in os.environ for key in CONNECTION_KEYS):
        return dict(os.environ)
    result = saved_connection()
    result.update(os.environ)
    return result


def coordinator_environment():
    """Forward config paths, preserving saved-profile rotation on local actors."""
    from ._telemetry_config import AKAVION_CONTROLS, OTEL_CONTROLS
    allowed = (*CONNECTION_KEYS, *CONSENT_KEYS, *AKAVION_CONTROLS, *OTEL_CONTROLS, 'AKAVION_CONFIG_DIR',
               'AKAVION_DEV_LOOPBACK', 'AKAVION_CA_FILE', 'AKAVION_USAGE_MODE')
    result = {key: os.environ[key] for key in allowed if key in os.environ and not key.endswith("_HEADERS")}
    if not any(key in os.environ for key in CONNECTION_KEYS):
        # Do not freeze a saved account's generation-specific token/consent
        # paths into the actor environment. Resolve the same profile on read.
        result['AKAVION_CONFIG_DIR'] = str(config_directory())
    return result


@contextmanager
def _lock(root):
    path = root / '.config.lock'
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0)
                 | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(fd, 'r+b') as stream:
        _private(os.fstat(stream.fileno()))
        try:
            if os.name == 'nt':
                import msvcrt
                if stream.seek(0, os.SEEK_END) == 0:
                    stream.write(b'0')
                    stream.flush()
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise CredentialError('credential_profile_busy') from None
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def _publish(root, profile):
    temporary = root / ('.config-' + str(uuid4()))
    try:
        raw = json.dumps(profile, sort_keys=True).encode()
        _write(temporary, _DPAPI + _dpapi(raw) if os.name == 'nt' else raw)
        os.replace(temporary, root / 'config.json')
        _sync(root)
    finally:
        temporary.unlink(missing_ok=True)


def _previous_connection():
    # Replacing a broken local profile is safe under the private directory's
    # lock. Never use an unvalidated old path for cleanup.
    try:
        return saved_connection()
    except (CredentialError, OSError, ValueError):
        return {}


def _retire_account(connection):
    if not connection:
        return
    account = Path(connection['AKAVION_TOKEN_FILE']).parent
    try:
        for name in ('token', 'consent.json', 'usage-consent.json'):
            (account / name).unlink(missing_ok=True)
        _sync(account)
        # Only an empty, validated former account directory is removed.
        if not any(account.iterdir()):
            account.rmdir()
            _sync(account.parent)
    except OSError:
        import sys
        print('akavion: previous_credential_cleanup_incomplete', file=sys.stderr)


def _sweep_accounts(root, active=None):
    """Retire only canonical, directly owned account directories under the lock."""
    from ._transport import uuid4 as checked_uuid
    for account in root.iterdir():
        if account.name == active:
            continue
        try:
            checked_uuid(account.name)
            _directory(account)
        except (CredentialError, OSError, ValueError):
            continue
        _retire_account({'AKAVION_TOKEN_FILE': str(account / 'token')})


def sign_in(endpoint, org_id, token, *, gpu_accounting=False, usage=False):
    from ._transport import Client, endpoint_origin, uuid4 as checked_uuid
    origin, org_id = endpoint_origin(endpoint), checked_uuid(org_id)
    if not token or len(token) > 4096 or not all(33 <= ord(char) <= 126 for char in token):
        raise CredentialError('token_invalid')
    root = _directory(config_directory(), create=True)
    # Verify before replacing any existing signed-in profile. Temporary tokens
    # never appear in command arguments, environment variables, or diagnostics.
    with tempfile.TemporaryDirectory(prefix='.verify-', dir=root) as temporary:
        token_path = Path(temporary) / 'token'
        raw = token.encode('ascii')
        _write(token_path, _DPAPI + _dpapi(raw) if os.name == 'nt' else raw)
        Client(origin, org_id, token_path, protected_token=os.name == 'nt').verify_access()
    with _lock(root):
        previous = _previous_connection()
        account_id = str(uuid4())
        account = _directory(root / account_id, create=True)
        try:
            raw = token.encode('ascii')
            _write(account / 'token', _DPAPI + _dpapi(raw) if os.name == 'nt' else raw)
            if gpu_accounting:
                _write(account / 'consent.json', json.dumps(dict(
                    schema='akavion.telemetry-consent.v1', categories=['accounting', 'lifecycle'])).encode())
            if usage:
                _write(account / 'usage-consent.json', json.dumps(dict(
                    schema='akavion.usage-consent.v1', enabled=True)).encode())
            _publish(root, dict(schema='akavion.credentials.v1', endpoint=origin, org_id=org_id,
                                account=account_id, gpu_accounting=gpu_accounting, usage=usage))
        except BaseException:
            # replace may have succeeded before a directory fsync failed. Never
            # erase the secret referenced by the newly published profile.
            try:
                published = _profile(root)
                active = published is not None and published.get('account') == account_id
            except Exception:
                active = False
            if not active:
                _retire_account({'AKAVION_TOKEN_FILE': str(account / 'token')})
            else:
                _sweep_accounts(root, active=account_id)
                raise CredentialError('signed_in_sync_unconfirmed') from None
            raise
        _retire_account(previous)
        _sweep_accounts(root, active=account_id)
    return org_id


def sign_out():
    root = config_directory()
    if not root.exists():
        return False
    _directory(root)
    with _lock(root):
        previous = _previous_connection()
        _publish(root, dict(schema='akavion.credentials.v1', signed_out=True))
        _retire_account(previous)
        _sweep_accounts(root)
        return bool(previous)
