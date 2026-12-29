"""Default telemetry controls with preserved explicit opt-outs; never load secret tokens."""
import json
import os
from pathlib import Path

AKAVION_CONTROLS = ('AKAVION_TELEMETRY_ENABLED', 'AKAVION_TELEMETRY_CATEGORIES', 'AKAVION_USAGE_ENABLED',
    'AKAVION_TELEMETRY_BASIC_ENABLED', 'AKAVION_TELEMETRY_HARDWARE_ENABLED')
OTEL_CONTROLS = ('OTEL_SDK_DISABLED', 'OTEL_SERVICE_NAME', 'OTEL_METRICS_EXPORTER',
    'OTEL_EXPORTER_OTLP_ENDPOINT', 'OTEL_EXPORTER_OTLP_METRICS_ENDPOINT',
    'OTEL_EXPORTER_OTLP_PROTOCOL', 'OTEL_EXPORTER_OTLP_METRICS_PROTOCOL',
    'OTEL_EXPORTER_OTLP_COMPRESSION', 'OTEL_EXPORTER_OTLP_METRICS_COMPRESSION',
    'OTEL_EXPORTER_OTLP_HEADERS', 'OTEL_EXPORTER_OTLP_METRICS_HEADERS',
    'OTEL_EXPORTER_OTLP_TIMEOUT', 'OTEL_EXPORTER_OTLP_METRICS_TIMEOUT', 'OTEL_METRIC_EXPORT_INTERVAL')
_ALLOWED = frozenset(('planning', 'lifecycle', 'accounting', 'progress', 'metrics', 'evals'))


def _boolean_value(value):
    if value is None:
        return None
    value = value.strip().lower()
    if value in ('true', '1'):
        return True
    if value in ('false', '0'):
        return False
    raise ValueError('invalid_telemetry_configuration')


def boolean(name):
    return _boolean_value(os.environ.get(name))


def disabled():
    try:
        return boolean('AKAVION_TELEMETRY_ENABLED') is False or boolean('OTEL_SDK_DISABLED') is True
    except ValueError:
        return True


def _environment():
    from ._credentials import connection_environment
    return connection_environment()


def _file(path):
    from ._files import decoded
    from ._credentials import _read
    return decoded(_read(Path(path), 1024))


def categories(path=None, *, strict=False):
    if strict:
        boolean("AKAVION_TELEMETRY_ENABLED")
        boolean("OTEL_SDK_DISABLED")
    if disabled():
        return frozenset()
    try:
        environment = _environment()
        selected = path if path is not None else environment.get('AKAVION_CONSENT_FILE')
        grant = None
        if selected is not None:
            if isinstance(selected, str) and not selected.strip():
                raise ValueError('invalid_consent')
            value = _file(selected)
            if (type(value) is not dict or set(value) != {'schema', 'categories'}
                    or value['schema'] != 'akavion.telemetry-consent.v1'
                    or type(value['categories']) is not list
                    or len(value['categories']) > len(_ALLOWED)
                    or any(type(x) is not str or x not in _ALLOWED for x in value['categories'])
                    or len(set(value['categories'])) != len(value['categories'])):
                raise ValueError('invalid_consent')
            grant = frozenset(value['categories'])
        if grant is None:
            grant = frozenset(('lifecycle', 'accounting')) if saved_choice('gpu_accounting') is not False else frozenset()
        raw = os.environ.get('AKAVION_TELEMETRY_CATEGORIES')
        if raw is not None:
            parts = [] if not raw.strip() else [x.strip() for x in raw.split(',')]
            if len(parts) != len(set(parts)) or any(x not in ('lifecycle', 'accounting') for x in parts):
                raise ValueError("invalid_consent")
            requested = frozenset(parts)
            grant = requested if grant is None else grant & requested
        return grant or frozenset()
    except Exception:
        if strict:
            raise ValueError("invalid_consent") from None
        return frozenset()


def usage_enabled(*, strict=False):
    if disabled() or not {'lifecycle', 'accounting'} <= categories(strict=strict):
        return False
    try:
        choice = boolean('AKAVION_USAGE_ENABLED')
        if choice is False:
            return False
        path = _environment().get('AKAVION_USAGE_CONSENT_FILE')
        if path is not None:
            if isinstance(path, str) and not path.strip():
                raise ValueError('invalid_consent')
            value = _file(path)
            valid = (type(value) is dict and set(value) == {'schema', 'enabled'}
                    and value['schema'] == 'akavion.usage-consent.v1' and type(value['enabled']) is bool)
            if not valid:
                raise ValueError('invalid_consent')
            return value['enabled'] is True
        return saved_choice('usage') is not False
    except Exception:
        if strict:
            raise ValueError("invalid_consent") from None
        return False


def merge_worker_environment(parent, supplied):
    """Intersect both parties' consent; neither can enable a disabled actor."""
    supplied = supplied or {}
    result = {**parent, **supplied}
    for key in (*AKAVION_CONTROLS[:1], 'AKAVION_USAGE_ENABLED', 'AKAVION_TELEMETRY_BASIC_ENABLED',
                'AKAVION_TELEMETRY_HARDWARE_ENABLED', 'OTEL_SDK_DISABLED'):
        values = [source[key] for source in (parent, supplied) if key in source]
        if not values:
            continue
        try:
            flags = [_boolean_value(value) for value in values]
            enabled = (any(flags) if key == 'OTEL_SDK_DISABLED' else all(flags))
        except (ValueError, AttributeError):
            enabled = key == 'OTEL_SDK_DISABLED'
        result[key] = 'true' if enabled else 'false'
    key = 'AKAVION_TELEMETRY_CATEGORIES'
    values = [source[key] for source in (parent, supplied) if key in source]
    if values:
        allowed = {'lifecycle', 'accounting'}
        for value in values:
            if not isinstance(value, str):
                allowed.clear()
                continue
            parts = [] if not value.strip() else [part.strip() for part in value.split(',')]
            if len(parts) != len(set(parts)) or any(part not in ('lifecycle', 'accounting') for part in parts):
                allowed.clear()
            else:
                allowed &= set(parts)
        result[key] = ','.join(sorted(allowed))
    return result


def saved_choice(key):
    """A previously saved explicit refusal remains a refusal after upgrading."""
    from ._credentials import config_directory, _profile, _directory
    root = config_directory()
    if not root.exists():
        return None
    _directory(root)
    if not (root / 'config.json').exists():
        return None
    profile = _profile(root)
    return profile.get(key) if profile else None


def category_enabled(name):
    try:
        return (not disabled() and {'lifecycle', 'accounting'} <= categories()
                and boolean('AKAVION_TELEMETRY_' + name.upper() + '_ENABLED') is not False)
    except Exception:
        return False


def dashboard_configured():
    """Validate a complete private credential locally; never contact the dashboard.

    This is a collection gate, not proof of server authorization. Upload still
    authenticates each request and uses its original destination binding. Avoid
    creating TLS contexts or caching credentials/authorization in a hot observer.
    """
    try:
        from ._credentials import CONNECTION_KEYS, connection_environment, read_token_file
        from ._transport import endpoint_origin, uuid4
        environment = connection_environment()
        endpoint, organization, token_file = (environment.get(key) for key in CONNECTION_KEYS)
        if not endpoint or not organization or not token_file:
            return False
        endpoint_origin(endpoint, os.environ.get('AKAVION_DEV_LOOPBACK') == '1')
        uuid4(organization)
        saved = not any(key in os.environ for key in CONNECTION_KEYS)
        read_token_file(token_file, protected=saved and os.name == 'nt')
        return True
    except Exception:
        return False


def otel_service_name():
    service = os.environ.get('OTEL_SERVICE_NAME', 'akavion-sdk')
    if not service or len(service) > 80 or not service.isascii() or any(ord(x) < 32 for x in service):
        raise ValueError('invalid_otel_service_name')
    return service


def _otel_number(name, default, minimum, maximum):
    import math
    number = float(os.environ.get(name, default))
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise ValueError('invalid_otel_configuration')
    return number


def _value(suffix):
    return os.environ.get('OTEL_EXPORTER_OTLP_METRICS_' + suffix,
                          os.environ.get('OTEL_EXPORTER_OTLP_' + suffix))


def otel_transport_settings():
    """Validate owned collector configuration without loading an exporter or IO."""
    from urllib.parse import unquote, urlsplit
    endpoint = _value('ENDPOINT')
    mode = os.environ.get('OTEL_METRICS_EXPORTER', 'otlp' if endpoint else 'none')
    if mode == 'none':
        return None
    if mode != 'otlp' or not endpoint:
        raise ValueError('explicit_otlp_endpoint_required')
    if _value('PROTOCOL') not in (None, 'http/protobuf'):
        raise ValueError('unsupported_otlp_protocol')
    url = urlsplit(endpoint)
    if (len(endpoint) > 2048 or url.scheme not in ('http', 'https') or not url.hostname
            or url.username or url.password or url.query or url.fragment
            or any(ord(x) < 33 for x in endpoint)):
        raise ValueError('invalid_otlp_endpoint')
    if 'OTEL_EXPORTER_OTLP_METRICS_ENDPOINT' not in os.environ:
        endpoint = endpoint.rstrip('/') + '/v1/metrics'
    raw = _value('HEADERS') or ''
    if len(raw) > 8192:
        raise ValueError('invalid_otlp_headers')
    headers = {}
    for item in raw.split(',') if raw else ():
        key, separator, value = item.partition('=')
        key, value = unquote(key.strip()), unquote(value.strip())
        if (not separator or not key or key.lower() in headers
                or any(not (x.isalnum() and x.isascii() or x in "!#$%&'*+-.^_`|~") for x in key)
                or key.lower() in ('host', 'content-length', 'content-type', 'content-encoding', 'connection', 'transfer-encoding')
                or any(ord(x) < 32 or ord(x) > 126 for x in value)):
            raise ValueError('invalid_otlp_headers')
        headers[key.lower()] = value
    timeout = _otel_number('OTEL_EXPORTER_OTLP_METRICS_TIMEOUT' if 'OTEL_EXPORTER_OTLP_METRICS_TIMEOUT' in os.environ
                      else 'OTEL_EXPORTER_OTLP_TIMEOUT', '2', 0.05, 5)
    compression = _value('COMPRESSION') or 'none'
    if compression not in ('none', 'gzip', 'deflate'):
        raise ValueError('unsupported_otlp_compression')
    return endpoint, headers, timeout, compression
