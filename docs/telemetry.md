# Telemetry and privacy

OpenTelemetry is the primary metrics instrumentation system. The SDK owns an
isolated provider and does not replace the application's global provider.
Akavion dashboard consumption accounting additionally uses a durable local
outbox with authenticated, idempotent replay. Retrying that outbox does not emit
the same measurement into OpenTelemetry again.

Reporting is optional. Local optimized execution works without credentials,
telemetry configuration or network access. Logging in alone does not grant
consent. The SDK does not automatically instrument customer code, collect traces
or logs, or capture prompts, completions, token IDs, logits, tensors or weights.

## Dashboard connection

```sh
akavion auth login --gpu-accounting --usage
akavion auth status --verify
```

The two consent flags are independent. GPU accounting needs the minimum
`lifecycle,accounting` categories; aggregate token consumption also needs usage
consent. The CLI saves scoped credentials and consent in private local files.
Local logout removes saved credentials; pending accounting records are retained.

## Environment configuration

| Setting | Purpose |
| --- | --- |
| `AKAVION_TELEMETRY_ENABLED` | Global Akavion telemetry switch; explicit false disables collection and export |
| `AKAVION_TELEMETRY_CATEGORIES` | Explicit category consent; current accounting requires `lifecycle,accounting` |
| `AKAVION_USAGE_ENABLED` | Separate opt-in for aggregate inference counters |
| `AKAVION_ENDPOINT` | Dashboard API origin, separate from the OTLP collector |
| `AKAVION_ORG_ID` | Dashboard organization |
| `AKAVION_TOKEN_FILE` | Private dashboard credential file; never put the token itself in environment variables |
| `AKAVION_CONSENT_FILE` | Optional explicit lifecycle/accounting consent file |
| `AKAVION_USAGE_CONSENT_FILE` | Optional explicit inference-usage consent file |
| `OTEL_SDK_DISABLED` | Disables OpenTelemetry **and durable Akavion GPU/token accounting collection and replay** |
| `OTEL_SERVICE_NAME` | Explicit metrics service name |
| `OTEL_METRICS_EXPORTER` | Metrics exporter selection; `none` disables OTLP export |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | OTLP collector base endpoint |
| `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` | Metrics-specific endpoint |
| `OTEL_EXPORTER_OTLP_PROTOCOL` / `OTEL_EXPORTER_OTLP_METRICS_PROTOCOL` | OTLP transport configuration |
| `OTEL_EXPORTER_OTLP_HEADERS` / `OTEL_EXPORTER_OTLP_METRICS_HEADERS` | Explicit collector authentication headers, separate from dashboard credentials |
| `OTEL_EXPORTER_OTLP_TIMEOUT` / `OTEL_EXPORTER_OTLP_METRICS_TIMEOUT` | Collector request timeout in seconds, bounded to 0.05–5 |
| `OTEL_EXPORTER_OTLP_COMPRESSION` / `OTEL_EXPORTER_OTLP_METRICS_COMPRESSION` | Case-sensitive `none`, `gzip` or `deflate` |
| `OTEL_METRIC_EXPORT_INTERVAL` | Metrics collection/export interval in milliseconds, bounded to 100–3,600,000 |

Use `true` or `false` for boolean controls. Unset Akavion controls preserve existing
saved-profile/file consent. Environment-only opt-in is supported. If a consent
file is configured, environment settings can restrict it; they cannot restore
consent removed from or withdrawn through that file. Empty or malformed controls
fail closed rather than granting broader exports. Enabling the master switch
alone grants no categories.

The endpoint/organization/token-file connection variables replace the whole
saved connection when any one is present. They are never partially combined
with a saved credential. Configure all three together for advanced unattended
setup, or use browser login with the saved profile.

The current collector transport is OTLP HTTP/protobuf; gRPC is unsupported.
The service name is bounded to 80 ASCII characters. Install the optional exporter
with `python -m pip install 'akavion[otlp]'` once the package is published, or
install the pinned exporter in `requirements/telemetry.txt` for source development.

No collector endpoint is enabled implicitly. OTLP export requires explicit
configuration and consent. Dashboard tokens are never reused as collector
credentials. Keep collector header values out of source, issue reports and logs.

## Measured counters

Supported inference counters are `input_tokens`, `output_tokens`, `prefill_tokens`,
`cache_read_tokens`, `cache_write_tokens`, `reasoning_tokens`, `requests` and
`failed_requests`. A framework/engine reports only quantities it actually observes;
unknown values remain absent. Cache and reasoning counts are subsets of the
input/output counts and must not be added a second time.

GPU process-interval accounting is a lower bound on device usage, separate from
provider-allocated GPU-hours. Supported producers deduplicate workers and retain
the original accounting intervals. No model text or tensors enter telemetry.
The emitted metric names are `akavion.inference.<counter>`, `akavion.runs`
(with started/ended phases), and `akavion.gpu.process.duration` in seconds.
Owned providers use only the service name (default `akavion-sdk`) and a fresh
random UUID4 `service.instance.id`, so independent exporters do not overwrite
one another's cumulative streams. This identity contains no hostname, PID,
account, customer or run identifier. Instrument labels remain bounded to framework
and lifecycle phase; application-injected resources remain application-controlled.
The durable accounting identity and
exact backend totals retain their own event protocol.

## Retention and withdrawal

Consent is rechecked when recording and replaying. Disable controls prevent new
exports without deleting unsent records. Shared consent files support withdrawal
across workers; environment changes affect the process where they are made and
new workers, not an already running remote worker's environment snapshot.

Use `akavion flush --all` to replay retained dashboard accounting after restoring
valid credentials and consent. Replays keep the original destination and run/event
identities. Application telemetry configuration does not authorize any backend
migration, package publication or GPU resource creation.

## Application-owned providers

Applications can inject a provider with `akavion.telemetry.configure(meter_provider=provider)`
before creating a run. Akavion does not replace the global provider or shut down
an injected provider. Its consent gates stop new measurements; the application
controls exporting or retaining data it already received. Owned OTLP exporters
recheck consent at export time as well.

OTLP metrics are best-effort observability. Connectivity loss can lose collector
measurements; durable Akavion accounting remains available for authenticated
replay. Collector aggregates do not replace exact, deduplicated backend totals.

## Transport configuration scope

OTLP HTTP/protobuf is supported; other exporter types and gRPC are not configured
by this SDK. Request timeouts use the Python exporter's seconds convention and
are bounded to protect the training process. The exporter session ignores
`HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY` and `REQUESTS_CA_BUNDLE`; it does not inherit
ambient proxy or credential configuration. Configure collector authentication
explicitly, separately from dashboard credentials.

OTLP header values are not automatically copied into Ray job metadata. Configure
secrets in the worker process environment before local Ray starts, or supply an
application-owned provider. Explicit caller-supplied Ray environment settings
remain the caller's responsibility.

The pinned official exporter also interprets its certificate/client-certificate
and metric-temporality environment settings within the exporting process. They
do not grant consent. Owned providers disable trace exemplars, so measurements
do not capture the application's active trace or span IDs.
