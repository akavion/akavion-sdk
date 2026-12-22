"""Primary OpenTelemetry metrics; applications may inject their own MeterProvider.

No global provider is modified. Collector export requires explicit consent and
an explicit OTLP endpoint. Akavion's separate durable accounting is unaffected
by collector availability. No customer content, identifiers or exception text is
added to metrics.
"""
import math
import os
import threading
import time
from urllib.parse import unquote, urlsplit
from uuid import uuid4

_PROVIDER = None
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
                or any(ord(x) < 32 or ord(x) > 126 for x in value)):
            raise ValueError('invalid_otlp_headers')
        headers[key.lower()] = value
    timeout = _number('OTEL_EXPORTER_OTLP_METRICS_TIMEOUT' if 'OTEL_EXPORTER_OTLP_METRICS_TIMEOUT' in os.environ
                      else 'OTEL_EXPORTER_OTLP_TIMEOUT', '2', 0.05, 5)
    import requests
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.sdk.metrics.export import MetricExporter, MetricExportResult
    # Never forward caller-provided auth to a redirect destination.
    class NoRedirect(requests.Session):
        def request(self, *args, **kwargs):
            kwargs['allow_redirects'] = False
            return super().request(*args, **kwargs)
    session = NoRedirect()
    session.trust_env = False
    wrapped = OTLPMetricExporter(endpoint=endpoint, headers=headers, timeout=timeout,
                                session=session, max_request_size=65536)
    # The pinned 1.46.2 exporter merges common environment headers even when
    # signal-specific headers are supplied. Replace that private transport map
    # with the already validated, precedence-resolved values. Never mutate
    # process environment or monkey-patch the application's OTel classes.
    wrapped._client._headers = {'content-type': 'application/x-protobuf', **headers}
    class ConsentedExporter(MetricExporter):
        def __init__(self):
            super().__init__(preferred_temporality=wrapped._preferred_temporality,
                             preferred_aggregation=wrapped._preferred_aggregation)
        def export(self, data, timeout_millis=10000, **kwargs):
            from ._telemetry_config import categories, usage_enabled
            if not {'accounting', 'lifecycle'} <= categories():
                return MetricExportResult.SUCCESS
            if not usage_enabled():
                from dataclasses import replace
                data = replace(data, resource_metrics=tuple(replace(resource,
                    scope_metrics=tuple(replace(scope, metrics=tuple(metric for metric in scope.metrics
                        if not metric.name.startswith('akavion.inference.'))) for scope in resource.scope_metrics))
                    for resource in data.resource_metrics))
            return wrapped.export(data, timeout_millis=timeout_millis, **kwargs)
        def force_flush(self, timeout_millis=10000):
            return wrapped.force_flush(timeout_millis=timeout_millis)
        def shutdown(self, timeout_millis=30000, **kwargs):
            return wrapped.shutdown(timeout_millis=timeout_millis, **kwargs)
    return ConsentedExporter()


class Run:
    """One run's finite-label metrics. Errors are isolated from customer execution."""
    def __init__(self, framework):
        self.pid = os.getpid()
        self.framework = framework if framework in _FRAMEWORKS else 'inference'
        self.errors = 0
        self.provider = None
        self.owned = False
        self.gpus = 0
        self.interval_start = self.interval_end = None
        self.counters = {}
        try:
            from ._telemetry_config import categories
            if not {'accounting', 'lifecycle'} <= categories():
                return
            if _PROVIDER is None:
                from opentelemetry.sdk.metrics import MeterProvider
                from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
                from opentelemetry.sdk.resources import Resource
                service = os.environ.get('OTEL_SERVICE_NAME', 'akavion-sdk')
                if not service or len(service) > 80 or not service.isascii() or any(ord(x) < 32 for x in service):
                    raise ValueError('invalid_otel_service_name')
                interval = _number('OTEL_METRIC_EXPORT_INTERVAL', '60000', 100, 3600000)
                readers = []
                exporter = _exporter()
                if exporter is not None:
                    readers.append(PeriodicExportingMetricReader(exporter,
                        export_interval_millis=interval, export_timeout_millis=5000))
                self.provider = MeterProvider(metric_readers=readers,
                    resource=Resource({'service.name': service, 'service.instance.id': str(uuid4())}),
                    shutdown_on_exit=False)
                self.owned = True
            else:
                self.provider = _PROVIDER
            meter = self.provider.get_meter('akavion.sdk', '0.8.0')
            self.counters = {key: meter.create_counter('akavion.inference.' + key,
                unit='{request}' if key in ('requests', 'failed_requests') else '{token}') for key in _COUNTERS}
            self.runs = meter.create_counter('akavion.runs', unit='{run}')
            self.gpu_seconds = meter.create_counter('akavion.gpu.process.duration', unit='s',
                                                   description='Observed GPU process time lower bound')
        except Exception:
            self.errors += 1
            self.provider = None

    def usage(self, counters):
        from ._telemetry_config import usage_enabled
        if self.pid != os.getpid() or self.provider is None or not usage_enabled():
            return
        try:
            for key, value in counters.items():
                if key in self.counters:
                    self.counters[key].add(value, {'framework': self.framework})
        except Exception:
            self.errors += 1

    def event(self, kind, body, *, mono_ns=None):
        from ._telemetry_config import categories
        if self.pid != os.getpid() or self.provider is None or not {'accounting', 'lifecycle'} <= categories():
            return
        try:
            attributes = {'framework': self.framework}
            if kind == 'run_started':
                self.runs.add(1, dict(attributes, phase='started'))
            elif kind == 'run_ended':
                self.runs.add(1, dict(attributes, phase='ended'))
            elif kind == 'gpu_binding':
                self.gpus = len(body['gpus'])
            elif kind == 'process_interval':
                start = body['start_mono_ns']
                end = body['end_mono_ns'] if body['end_mono_ns'] is not None else mono_ns
                if type(start) is int and type(end) is int and end >= start:
                    prior = self.interval_end if self.interval_start == start else start
                    self.gpu_seconds.add(max(0, end - prior) / 1e9 * self.gpus, attributes)
                    self.interval_start, self.interval_end = start, max(prior, end)
        except Exception:
            self.errors += 1

    def close(self, deadline):
        if not self.owned or self.provider is None or self.pid != os.getpid():
            return
        provider, self.provider = self.provider, None
        def finish():
            try:
                provider.shutdown(timeout_millis=max(1, int((deadline - time.monotonic()) * 1000)))
            except Exception:
                self.errors += 1
        try:
            thread = threading.Thread(target=finish, name='akavion-otel-close', daemon=True)
            thread.start()
            thread.join(timeout=max(0, deadline - time.monotonic()))
        except RuntimeError:
            self.errors += 1
