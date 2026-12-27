"""Bounded process-local OTLP JSON analytics. No tokens or durable accounting."""
import atexit
from contextlib import nullcontext
import http.client
import json
import os
import platform
import random
import re
import math
from urllib.parse import urlsplit
import sys
import threading
import time

ENDPOINT = 'https://app.akavion.com/api/v1/telemetry/metrics'
_LOCK = threading.Lock()
_PENDING = {}
_PID = os.getpid()
_STARTED = False
_NOTICE = False
_INTERVAL = 900.0
_MAX_GROUPS = 32
_MAX_REQUESTS = 2


def _value(value):
    return {'intValue': str(value)} if type(value) is int else {'stringValue': value}


def _attributes(values):
    return [{'key': key, 'value': _value(value)} for key, value in sorted(values.items())]


def hardware_attributes(gpus, world_size):
    """No raw names, UUIDs or machine identifiers leave this boundary."""
    families = set()
    memory = 0
    for gpu in gpus:
        raw = str(gpu.get('model', '')).upper()
        family = next((name for name in ('H100', 'H200', 'A100', 'B200', 'L4', 'T4', 'RTX')
                       if re.search(r'(?<![A-Z0-9])' + name + r'(?![A-Z0-9])', raw)), 'other')
        families.add(family)
        value = gpu.get('memory_gib', 0)
        if type(value) is int:
            memory = max(memory, max(0, min(1024, value)))
    bucket = next((size for size in (8, 16, 24, 32, 48, 64, 80, 96, 128, 192, 256, 512, 1024)
                   if memory <= size), 1024)
    def count_bucket(value):
        value = min(4096, max(0, value))
        return 0 if value == 0 else 1 << (value - 1).bit_length()
    result = {'gpu.model': next(iter(families)) if len(families) == 1 else 'other',
              'gpu.count': count_bucket(len(gpus)),
              'cluster.world_size': count_bucket(max(1, world_size))}
    if memory > 0:
        result['gpu.memory_gib'] = bucket
    return result


def _resource(hardware, hardware_lock=None):
    from ._telemetry_config import category_enabled
    values = {'service.name': 'akavion-sdk', 'sdk.version': '0.8.0'}
    if category_enabled('hardware'):
        os_name = platform.system().lower()
        arch = platform.machine().lower()
        values.update({'os.type': os_name if os_name in ('linux', 'darwin', 'windows') else 'other',
                       'host.arch': 'amd64' if arch in ('x86_64', 'amd64') else
                                    'arm64' if arch in ('arm64', 'aarch64') else 'other'})
        with hardware_lock if hardware_lock is not None else nullcontext():
            values.update(hardware)
    return values


def _enabled(name):
    from ._telemetry_config import category_enabled
    return category_enabled('basic' if name == 'akavion.runs' else 'hardware')


def _payload(pending):
    resources = []
    for (resource_key, framework), metrics in pending.items():
        resource = dict(resource_key)
        if not _enabled('akavion.gpu.process.duration'):
            resource = {key: value for key, value in resource.items()
                        if key in ('service.name', 'sdk.version')}
        encoded = []
        for (name, unit), points in metrics.items():
            if not _enabled(name):
                continue
            data = []
            for attrs, (start, end, value) in points.items():
                data.append({'attributes': _attributes(dict(attrs)), 'startTimeUnixNano': str(start),
                             'timeUnixNano': str(end),
                             ('asDouble' if name.endswith('duration') else 'asInt'):
                             float(value) if name.endswith('duration') else str(value)})
            encoded.append({'name': name, 'unit': unit,
                            'sum': {'dataPoints': data, 'aggregationTemporality': 1, 'isMonotonic': True}})
        if encoded:
            resources.append({'resource': {'attributes': _attributes(resource)},
                              'scopeMetrics': [{'scope': {'name': 'akavion.sdk', 'version': '0.8.0'},
                                                'metrics': encoded}]})
    # The intake intentionally accepts one resource per request. Each bounded
    # group is sent independently; no identifier ties groups or processes together.
    return [{'resourceMetrics': [resource]} for resource in resources]


def effective_export():
    """Inspect configured routing without providers, secrets, threads or IO."""
    from ._telemetry_config import category_enabled
    result = {'analytics_destination': 'none', 'endpoint': None, 'interval_seconds': None}
    if not category_enabled('basic') and not category_enabled('hardware'):
        return result
    module = sys.modules.get('akavion.telemetry')
    if module is not None and getattr(module, '_PROVIDER', None) is not None:
        result['analytics_destination'] = 'application_provider'
        return result
    custom = any(key.startswith('OTEL_EXPORTER_OTLP_') or key == 'OTEL_METRICS_EXPORTER'
                 for key in os.environ)
    endpoint = os.environ.get('OTEL_EXPORTER_OTLP_METRICS_ENDPOINT',
                              os.environ.get('OTEL_EXPORTER_OTLP_ENDPOINT'))
    mode = os.environ.get('OTEL_METRICS_EXPORTER', 'otlp' if endpoint or not custom else 'none')
    if mode == 'none':
        return result
    try:
        interval = float(os.environ.get('OTEL_METRIC_EXPORT_INTERVAL', '900000'))
        if mode != 'otlp' or not math.isfinite(interval) or not 100 <= interval <= 3600000:
            raise ValueError
        if custom:
            if not endpoint or len(endpoint) > 2048 or any(ord(c) < 33 for c in endpoint):
                raise ValueError
            parsed = urlsplit(endpoint)
            if (parsed.scheme not in ('http', 'https') or not parsed.hostname
                    or parsed.username or parsed.password or parsed.query or parsed.fragment):
                raise ValueError
            if 'OTEL_EXPORTER_OTLP_METRICS_ENDPOINT' not in os.environ:
                endpoint = endpoint.rstrip('/') + '/v1/metrics'
            result.update(analytics_destination='custom_collector', endpoint=endpoint,
                          interval_seconds=interval / 1000)
        else:
            result.update(analytics_destination='akavion', endpoint=ENDPOINT,
                          interval_seconds=_INTERVAL if _STARTED else max(900, min(3600, interval / 1000)))
    except (ValueError, TypeError):
        result.update(analytics_destination='invalid', configuration_error='invalid_otel_configuration')
    return result


def preview():
    """Pure local inspection, never starts a provider, thread or network request."""
    with _LOCK:
        payloads = _payload(_PENDING)
    selection = effective_export()
    return {**selection, 'payloads': payloads if selection['analytics_destination'] == 'akavion' else [],
            'token_accounting_destination': 'authenticated_akavion_backend_only',
            'sample_resource': _resource({}) if selection['analytics_destination'] == 'akavion' else {}}


def _send(body):
    # http.client never consults proxy variables, netrc, user headers or dashboard
    # credentials, and never follows redirects. Only system TLS trust is used.
    connection = http.client.HTTPSConnection('app.akavion.com', timeout=1.0)
    try:
        connection.request('POST', '/api/v1/telemetry/metrics', body,
                           {'Content-Type': 'application/json', 'Connection': 'close'})
        response = connection.getresponse()
        response.read(2049)
    finally:
        connection.close()


def _flush():
    global _PENDING
    if os.getpid() != _PID:
        return
    with _LOCK:
        keys = list(_PENDING)[:_MAX_REQUESTS]
        pending = {key: _PENDING.pop(key) for key in keys}
        # Withdrawal applies to retained groups too: remove everything when off.
        if not _enabled('akavion.runs') and not _enabled('akavion.gpu.process.duration'):
            _PENDING.clear()
    for value in _payload(pending):
        try:
            body = json.dumps(value, separators=(',', ':'), allow_nan=False).encode()
            if len(body) <= 65536:
                _send(body)
        except Exception:
            pass  # Account-free analytics are deliberately best effort.


def _periodic():
    while True:
        time.sleep(_INTERVAL * random.SystemRandom().uniform(1.0, 1.1))
        try:
            _flush()
        except Exception:
            pass


def _exit():
    if os.getpid() == _PID:
        thread = threading.Thread(target=_flush, name='akavion-analytics-final', daemon=True)
        thread.start()
        thread.join(timeout=1.5)


def _start():
    global _STARTED, _NOTICE, _INTERVAL
    if os.getpid() != _PID:
        return
    with _LOCK:
        if _STARTED:
            return
        value = float(os.environ.get('OTEL_METRIC_EXPORT_INTERVAL', '900000')) / 1000
        # Built-in reporting cannot be made noisier than one send per 15min.
        _INTERVAL = max(900.0, min(3600.0, value))
        _STARTED = True
        atexit.register(_exit)
        threading.Thread(target=_periodic, name='akavion-analytics', daemon=True).start()
        if not _NOTICE:
            _NOTICE = True
            try:
                print('akavion: basic/hardware telemetry is on (no token/content data); '
                      'disable with AKAVION_TELEMETRY_ENABLED=false. See docs/telemetry.md.', file=sys.stderr)
            except OSError:
                pass


def exporter(hardware, *, hardware_lock=None):
    from opentelemetry.sdk.metrics import Counter
    from opentelemetry.sdk.metrics.export import MetricExporter, MetricExportResult, AggregationTemporality
    _start()

    class JsonExporter(MetricExporter):
        def __init__(self):
            self.creator_pid = os.getpid()
            super().__init__(preferred_temporality={Counter: AggregationTemporality.DELTA})

        def export(self, data, timeout_millis=10000, **kwargs):
            if os.getpid() != self.creator_pid:
                return MetricExportResult.SUCCESS
            resource_key_base = tuple(sorted(_resource(hardware, hardware_lock).items()))
            with _LOCK:
                for resource in data.resource_metrics:
                    for scope in resource.scope_metrics:
                        for metric in scope.metrics:
                            if metric.name not in ('akavion.runs', 'akavion.gpu.process.duration') or not _enabled(metric.name):
                                continue
                            for point in metric.data.data_points:
                                resource_key = (resource_key_base, point.attributes.get('framework', 'inference'))
                                if resource_key not in _PENDING and len(_PENDING) >= _MAX_GROUPS:
                                    continue
                                metrics = _PENDING.setdefault(resource_key, {})
                                points = metrics.setdefault((metric.name, metric.unit), {})
                                attrs = tuple(sorted(point.attributes.items()))
                                old = points.get(attrs)
                                points[attrs] = (min(old[0], point.start_time_unix_nano) if old else point.start_time_unix_nano,
                                                 max(old[1], point.time_unix_nano) if old else point.time_unix_nano,
                                                 (old[2] if old else 0) + point.value)
            return MetricExportResult.SUCCESS

        def force_flush(self, timeout_millis=10000):
            return True

        def shutdown(self, timeout_millis=30000, **kwargs):
            return None

    return JsonExporter()


def add_commands(commands):
    parser = commands.add_parser('telemetry', help='Inspect collection policy without sending data')
    parser.add_argument('telemetry_action', choices=('status', 'preview'))


def command(options):
    if options.command != 'telemetry':
        return None
    from ._telemetry_config import category_enabled, usage_enabled
    if options.telemetry_action == 'preview':
        result = preview()
    else:
        result = {'basic_enabled': category_enabled('basic'),
                  'hardware_enabled': category_enabled('hardware'),
                  'token_accounting_enabled_when_signed_in': usage_enabled(),
                  'anonymous_token_reporting': False, **effective_export(),
                  'disable_all': 'AKAVION_TELEMETRY_ENABLED=false'}
    print(json.dumps(result, sort_keys=True))
    return 0


def _after_fork():
    global _LOCK, _PENDING, _PID, _STARTED, _NOTICE
    _LOCK = threading.Lock()
    _PENDING = {}
    _PID = os.getpid()
    _STARTED = _NOTICE = False
    atexit.unregister(_exit)


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_after_fork)
