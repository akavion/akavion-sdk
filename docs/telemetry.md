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
| `OTEL_SDK_DISABLED` | OpenTelemetry disable switch; also disables SDK collection/export |
| `OTEL_SERVICE_NAME` | Explicit metrics service name |
| `OTEL_METRICS_EXPORTER` | Metrics exporter selection; `none` disables OTLP export |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | OTLP collector base endpoint |
| `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` | Metrics-specific endpoint |
| `OTEL_EXPORTER_OTLP_PROTOCOL` / `OTEL_EXPORTER_OTLP_METRICS_PROTOCOL` | OTLP transport configuration |
| `OTEL_EXPORTER_OTLP_HEADERS` / `OTEL_EXPORTER_OTLP_METRICS_HEADERS` | Explicit collector authentication headers, separate from dashboard credentials |
| `OTEL_METRIC_EXPORT_INTERVAL` | Metrics collection/export interval |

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
OpenTelemetry metrics use bounded labels; the durable accounting identity and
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
