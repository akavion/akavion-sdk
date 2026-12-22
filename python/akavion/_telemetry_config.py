"""Explicit consent resolution; never load a telemetry provider or a secret token."""
import json
import os
from pathlib import Path

AKAVION_CONTROLS = ('AKAVION_TELEMETRY_ENABLED', 'AKAVION_TELEMETRY_CATEGORIES', 'AKAVION_USAGE_ENABLED')
OTEL_CONTROLS = ('OTEL_SDK_DISABLED', 'OTEL_SERVICE_NAME', 'OTEL_METRICS_EXPORTER',
    'OTEL_EXPORTER_OTLP_ENDPOINT', 'OTEL_EXPORTER_OTLP_METRICS_ENDPOINT',
    'OTEL_EXPORTER_OTLP_PROTOCOL', 'OTEL_EXPORTER_OTLP_METRICS_PROTOCOL',
    'OTEL_EXPORTER_OTLP_COMPRESSION', 'OTEL_EXPORTER_OTLP_METRICS_COMPRESSION',
    'OTEL_EXPORTER_OTLP_HEADERS', 'OTEL_EXPORTER_OTLP_METRICS_HEADERS',
    'OTEL_EXPORTER_OTLP_TIMEOUT', 'OTEL_EXPORTER_OTLP_METRICS_TIMEOUT', 'OTEL_METRIC_EXPORT_INTERVAL')
_ALLOWED = frozenset(('planning', 'lifecycle', 'accounting', 'progress', 'heartbeat', 'metrics', 'evals'))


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
        if selected:
            value = _file(selected)
            if (type(value) is not dict or set(value) != {'schema', 'categories'}
                    or value['schema'] != 'akavion.telemetry-consent.v1'
                    or type(value['categories']) is not list
                    or len(value['categories']) > len(_ALLOWED)
                    or any(type(x) is not str or x not in _ALLOWED for x in value['categories'])
                    or len(set(value['categories'])) != len(value['categories'])):
                raise ValueError('invalid_consent')
            grant = frozenset(value['categories'])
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
        if path:
            value = _file(path)
            valid = (type(value) is dict and set(value) == {'schema', 'enabled'}
                    and value['schema'] == 'akavion.usage-consent.v1' and type(value['enabled']) is bool)
            if not valid:
                raise ValueError('invalid_consent')
            return value['enabled'] is True
        return choice is True
    except Exception:
        if strict:
            raise ValueError("invalid_consent") from None
        return False


def merge_worker_environment(parent, supplied):
    """Intersect both parties' consent; neither can enable a disabled actor."""
    supplied = supplied or {}
    result = {**parent, **supplied}
    for key in ('AKAVION_TELEMETRY_ENABLED', 'AKAVION_USAGE_ENABLED', 'OTEL_SDK_DISABLED'):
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
