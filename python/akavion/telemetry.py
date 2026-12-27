"""Primary OpenTelemetry metrics; applications may inject their own MeterProvider.

No global provider is modified. Basic/hardware metrics use the default analytics
endpoint unless disabled or a customer collector is configured. Durable accounting is unaffected
by collector availability. No customer content, identifiers or exception text is
added to metrics.
"""
import math
import os
import sys
import threading
import time
from urllib.parse import unquote, urlsplit
from uuid import uuid4

_PROVIDER = None
_WARNED = set()
_WARN_LOCK = threading.Lock()
_COUNTERS = ('input_tokens', 'output_tokens', 'prefill_tokens', 'cache_read_tokens',
             'cache_write_tokens', 'reasoning_tokens', 'requests', 'failed_requests')
_FRAMEWORKS = frozenset(('trl_grpo', 'verl_ppo', 'skyrl_grpo', 'miles_grpo', 'slime_grpo', 'inference'))


def configure(*, meter_provider):
    """Use an application-owned provider for subsequently created runs, without owning its lifecycle."""
    if not callable(getattr(meter_provider, 'get_meter', None)):
        raise TypeError('invalid_meter_provider')
    global _PROVIDER
    _PROVIDER = meter_provider


def _number(name, default, minimum, maximum):
    number = float(os.environ.get(name, default))
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise ValueError('invalid_otel_configuration')
    return number


def _value(suffix):
    return os.environ.get('OTEL_EXPORTER_OTLP_METRICS_' + suffix,
                          os.environ.get('OTEL_EXPORTER_OTLP_' + suffix))


def _exporter():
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
    timeout = _number('OTEL_EXPORTER_OTLP_METRICS_TIMEOUT' if 'OTEL_EXPORTER_OTLP_METRICS_TIMEOUT' in os.environ
                      else 'OTEL_EXPORTER_OTLP_TIMEOUT', '2', 0.05, 5)
    compression = _value('COMPRESSION') or 'none'
    if compression not in ('none', 'gzip', 'deflate'):
        raise ValueError('unsupported_otlp_compression')
    import requests
    from opentelemetry.exporter.otlp.proto.http import Compression
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.sdk.metrics.export import MetricExporter, MetricExportResult
    transport_headers = {'content-type': 'application/x-protobuf', **headers}
    if compression != 'none':
        transport_headers['content-encoding'] = compression
    expected_url = requests.Request('POST', endpoint).prepare().url
    # Enforce the final request at the public Requests boundary. Different OTel
    # releases merge environment headers and store transport state differently.
    class NoRedirect(requests.Session):
        def send(self, request, **kwargs):
            body = request.body
            if (request.method != 'POST' or request.url != expected_url
                    or not isinstance(body, bytes) or len(body) > 65536):
                raise requests.RequestException('invalid_otlp_request')
            request.headers.clear()
            request.headers.update(transport_headers)
            request.headers['content-length'] = str(len(body))
            kwargs['allow_redirects'] = False
            response = super().send(request, **kwargs)
            if 300 <= response.status_code < 400:
                response.close()
                raise requests.RequestException('otlp_redirect_rejected')
            return response
    session = NoRedirect()
    session.trust_env = False
    wrapped = OTLPMetricExporter(endpoint=endpoint, headers=headers, timeout=timeout,
                                session=session, compression=Compression(compression))
    creator_pid = os.getpid()
    class ConsentedExporter(MetricExporter):
        def __init__(self):
            super().__init__(preferred_temporality=wrapped._preferred_temporality,
                             preferred_aggregation=wrapped._preferred_aggregation)
        def export(self, data, timeout_millis=10000, **kwargs):
            from ._telemetry_config import categories, usage_enabled
            if os.getpid() != creator_pid:
                return MetricExportResult.SUCCESS
            if not {'accounting', 'lifecycle'} <= categories():
                return MetricExportResult.SUCCESS
            from ._telemetry_config import category_enabled
            from dataclasses import replace
            data = replace(data, resource_metrics=tuple(replace(resource,
                scope_metrics=tuple(replace(scope, metrics=tuple(metric for metric in scope.metrics
                    if (metric.name == 'akavion.runs' and category_enabled('basic'))
                    or (metric.name == 'akavion.gpu.process.duration' and category_enabled('hardware'))))
                    for scope in resource.scope_metrics)) for resource in data.resource_metrics))
            if not any(scope.metrics for resource in data.resource_metrics for scope in resource.scope_metrics):
                return MetricExportResult.SUCCESS
            return wrapped.export(data, timeout_millis=timeout_millis, **kwargs)
        def force_flush(self, timeout_millis=10000):
            return True if os.getpid() != creator_pid else wrapped.force_flush(timeout_millis=timeout_millis)
        def shutdown(self, timeout_millis=30000, **kwargs):
            return None if os.getpid() != creator_pid else wrapped.shutdown(timeout_millis=timeout_millis, **kwargs)
    return ConsentedExporter()


class Run:
    """One run's finite-label metrics. Errors are isolated from customer execution."""
    def __init__(self, framework, *, world_size=1):
        self.pid = os.getpid()
        self.framework = framework if framework in _FRAMEWORKS else 'inference'
        self.errors = 0
        self.reason = None
        self.closer = None
        self.provider = None
        self.owned = False
        self.gpus = 0
        self.interval_start = self.interval_end = None
        self.counters = {}
        self.hardware = {}
        self.hardware_lock = threading.Lock()
        self.world_size = world_size
        try:
            from ._telemetry_config import categories
            from ._telemetry_config import category_enabled
            if not category_enabled('basic') and not category_enabled('hardware'):
                return
            if _PROVIDER is None:
                from opentelemetry.sdk.metrics import MeterProvider, AlwaysOffExemplarFilter
                from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
                from opentelemetry.sdk.resources import Resource
                service = os.environ.get('OTEL_SERVICE_NAME', 'akavion-sdk')
                if not service or len(service) > 80 or not service.isascii() or any(ord(x) < 32 for x in service):
                    raise ValueError('invalid_otel_service_name')
                interval = _number('OTEL_METRIC_EXPORT_INTERVAL', '900000', 100, 3600000)
                readers = []
                custom = ('OTEL_METRICS_EXPORTER' in os.environ
                          or any(name.startswith('OTEL_EXPORTER_OTLP_') for name in os.environ))
                if custom:
                    exporter = _exporter()
                else:
                    from ._anonymous_telemetry import exporter as anonymous_exporter
                    exporter = anonymous_exporter(self.hardware, hardware_lock=self.hardware_lock)
                if exporter is not None:
                    readers.append(PeriodicExportingMetricReader(exporter,
                        export_interval_millis=interval, export_timeout_millis=5000))
                self.provider = MeterProvider(metric_readers=readers,
                    resource=Resource({'service.name': service, 'service.instance.id': str(uuid4())}),
                    exemplar_filter=AlwaysOffExemplarFilter(), shutdown_on_exit=False)
                self.owned = True
            else:
                self.provider = _PROVIDER
            meter = self.provider.get_meter('akavion.sdk', '0.8.0')
            # Token/request accounting is exclusively the authenticated durable backend path.
            self.counters = {}
            self.runs = meter.create_counter('akavion.runs', unit='{run}')
            self.gpu_seconds = meter.create_counter('akavion.gpu.process.duration', unit='s',
                                                   description='Observed GPU process time lower bound')
        except Exception as error:
            self.errors += 1
            self.provider = None
            safe = {'invalid_otel_configuration', 'explicit_otlp_endpoint_required',
                    'unsupported_otlp_protocol', 'unsupported_otlp_compression', 'invalid_otlp_endpoint',
                    'invalid_otlp_headers', 'invalid_otel_service_name'}
            self.reason = (str(error) if type(error) is ValueError and str(error) in safe else
                           'missing_otlp_extra' if isinstance(error, ImportError) and
                           'exporter' in (getattr(error, 'name', None) or '') else
                           'otel_dependency_unavailable' if isinstance(error, ImportError) else
                           'otel_provider_unavailable')
            with _WARN_LOCK:
                warn = self.reason not in _WARNED
                _WARNED.add(self.reason)
            if warn:
                try:
                    print('akavion: OpenTelemetry disabled (' + self.reason + ')', file=sys.stderr)
                except OSError:
                    pass

    def usage(self, counters):
        """Token consumption is intentionally never exported through OTLP."""
        return None

    def event(self, kind, body, *, mono_ns=None):
        from ._telemetry_config import categories
        if self.pid != os.getpid() or self.provider is None or not {'accounting', 'lifecycle'} <= categories():
            return
        try:
            attributes = {'framework': self.framework}
            from ._telemetry_config import category_enabled
            basic = category_enabled('basic')
            hardware = category_enabled('hardware')
            if kind == 'run_started' and basic:
                self.runs.add(1, dict(attributes, phase='started'))
            elif kind == 'run_ended' and basic:
                self.runs.add(1, dict(attributes, phase='ended'))
            elif kind == 'gpu_binding':
                self.gpus = len(body['gpus'])
                from ._anonymous_telemetry import hardware_attributes
                if body['gpus']:
                    with self.hardware_lock:
                        self.hardware.update(hardware_attributes(body['gpus'], self.world_size))
            elif kind == 'process_interval' and hardware and self.gpus > 0:
                start = body['start_mono_ns']
                end = body['end_mono_ns'] if body['end_mono_ns'] is not None else mono_ns
                if type(start) is int and type(end) is int and end >= start:
                    prior = self.interval_end if self.interval_start == start else start
                    self.gpu_seconds.add(max(0, end - prior) / 1e9 * self.gpus, attributes)
                    self.interval_start, self.interval_end = start, max(prior, end)
        except Exception:
            self.errors += 1

    def wait(self, deadline):
        if self.closer is not None:
            self.closer.join(timeout=max(0, deadline - time.monotonic()))

    def close(self, deadline, *, wait=True):
        if self.owned and self.provider is not None and self.pid == os.getpid():
            provider, self.provider = self.provider, None
            def finish():
                try:
                    provider.shutdown(timeout_millis=max(1, int((deadline - time.monotonic()) * 1000)))
                except Exception:
                    self.errors += 1
            try:
                self.closer = threading.Thread(target=finish, name='akavion-otel-close', daemon=True)
                self.closer.start()
            except RuntimeError:
                self.closer = None
                self.errors += 1
        if wait:
            self.wait(deadline)
