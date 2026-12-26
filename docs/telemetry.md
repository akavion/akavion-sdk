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
It does not revoke the issued dashboard credential. Revoke that credential in
dashboard settings when needed. Logout is not a universal telemetry-off switch:
an independently configured collector and environment consent can remain active.

## Turn telemetry on or off

Set these variables in the shell or job environment that launches training.
Fresh installations with no saved or explicit consent export no telemetry.
Previously saved consent remains active when environment controls are unset.

**Disable all new SDK telemetry recording and export:**

```sh
export AKAVION_TELEMETRY_ENABLED=false
```

Alternatively, `export OTEL_SDK_DISABLED=true` disables both OpenTelemetry and
durable Akavion accounting/replay in that process. Existing records are retained;
these switches do not delete data already sent or cancel an HTTP request that
has already started. Neither switch disables local optimization.
Local optimization can still write execution artifacts and a disabled-state
diagnostic (`telemetry-local.json`) in the selected run directory. These local
files are separate from metric/accounting records and are not exported.

**Enable dashboard GPU and aggregate inference reporting:**

```sh
export AKAVION_TELEMETRY_ENABLED=true
export OTEL_SDK_DISABLED=false
export AKAVION_TELEMETRY_CATEGORIES=lifecycle,accounting
export AKAVION_USAGE_ENABLED=true
akavion auth login --gpu-accounting --usage
```

The browser flow obtains the dashboard credential automatically. An explicitly
configured consent file still restricts these environment settings: update the
file or remove its explicit override deliberately if you intend to grant consent.

**Disable token counters while retaining consented GPU/lifecycle reporting:**

```sh
export AKAVION_USAGE_ENABLED=false
```

**Disable only the SDK-owned collector export:**

```sh
export OTEL_METRICS_EXPORTER=none
```

This last setting leaves consented dashboard accounting enabled. It does not
reconfigure an application-owned provider supplied through `telemetry.configure`.

For collector export, install the optional `otlp` extra and additionally set a
destination, for example:

```sh
export OTEL_METRICS_EXPORTER=otlp
export OTEL_EXPORTER_OTLP_METRICS_ENDPOINT=https://collector.example.com/v1/metrics
export OTEL_EXPORTER_OTLP_METRICS_PROTOCOL=http/protobuf
```

An Akavion account is unnecessary for a separately configured collector, but
explicit consent is still required. Credentials are needed for dashboard upload.

## Environment configuration

| Setting | Purpose |
| --- | --- |
| `AKAVION_TELEMETRY_ENABLED` | Global Akavion telemetry switch; explicit false disables collection and export |
| `AKAVION_TELEMETRY_CATEGORIES` | Explicit category consent; current accounting requires `lifecycle,accounting` |
| `AKAVION_USAGE_ENABLED` | Separate opt-in for aggregate inference counters |
| `AKAVION_USAGE_MODE` | Set `explicit` when an integration supplies its own measured deltas through `akavion.usage.record`; automatic engine observation is then disabled |
| `AKAVION_ENDPOINT` | Dashboard API origin, separate from the OTLP collector |
| `AKAVION_ORG_ID` | Dashboard organization |
| `AKAVION_TOKEN_FILE` | Private dashboard credential file; never put the token itself in environment variables |
| `AKAVION_CONSENT_FILE` | Optional explicit lifecycle/accounting consent file |
| `AKAVION_USAGE_CONSENT_FILE` | Optional explicit inference-usage consent file |
| `OTEL_SDK_DISABLED` | Disables OpenTelemetry **and durable Akavion GPU/token accounting collection and replay** |
| `OTEL_SERVICE_NAME` | Explicit metrics service name |
| `OTEL_METRICS_EXPORTER` | `otlp` or `none`; `none` disables SDK-owned OTLP export, not dashboard accounting |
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
alone grants no categories. An unset master switch permits explicit category
consent; setting it to `true` is only necessary to clear an earlier explicit
`false` override.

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
unknown values remain absent. Prefill and cache counts are subsets of input;
reasoning counts are a subset of output. Do not add these counts a second time.

These counters describe inference consumption, not repeated training visits to
the same tokens. The earlier verified engine observations supplied input,
output, prefill, cache-read and request counts. The other supported fields were
absent for those observations; a field's presence in the schema does not mean
every framework measures it.

For an explicit integration, call `akavion.usage.record` from the coordinator
thread that owns the decorated run, with an observation ID unique within that
run. The active run context does not automatically propagate into thread pools
or unrelated workers. Forward their measured deltas to that coordinator instead.
Set `AKAVION_USAGE_MODE=explicit` before starting the run to avoid combining
manual deltas with automatic engine observations. Report each measurement through
one path; do not also submit it through explicitly labelled usage-log deltas.
Reusing an observation ID with
the same counts is idempotent; it is not a way to revise an earlier observation.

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
The durable accounting identity and exact backend totals retain their own event
protocol. Its authenticated upload includes attribution and deduplication data
that the SDK-owned OTLP metrics do not carry:

| Destination | Collected fields |
| --- | --- |
| Both paths | Observed aggregate inference counts, run start/end observations and GPU process-time measurements |
| SDK-owned OTLP metrics | Framework label; start/end phase for run counts; instrumentation scope/version; service name and random service-instance ID |
| Dashboard registration/lifecycle | Run/emitter IDs, schema and SDK/adapter/runtime versions, framework, coverage/mode, world size, configured horizon/reporting interval, consent categories, timestamps/sequences, completed-step count and terminal status; allowlisted strategy/fallback/failure attribution where applicable |
| Dashboard GPU accounting | GPU model/count, rounded memory size in GiB, run-local keyed GPU identifiers and original process interval timestamps; the physical GPU UUID is used locally to derive the key and is not exported |
| Dashboard inference accounting | Event/run/emitter IDs, source framework, original observation timestamp, counters and the explicit usage-consent assertion |
| Dashboard delivery diagnostics | Published-through sequence, writer state, dropped-record counts, append failures, durability uncertainty and health-write failures used to detect incomplete delivery |

The organization is part of the authenticated dashboard destination. Prompts,
completions, token IDs, logits, tensors, weights, checkpoints and raw exception
text are never exported. The CLI flags and environment category selector shown
above enable GPU/lifecycle accounting and optional aggregate inference counts;
they cannot enable training scalars, progress or evaluation reporting.

Advanced hosted-strategy integrations can explicitly grant additional categories
(`planning`, `progress`, `metrics`, `evals`) through a handwritten
consent file. With the corresponding category and declared `metric_ids`/`eval_ids`
where required, that path can export allowlisted or declared scalar metrics,
progress counts such as samples/tokens and phase durations, and explicit
evaluation observations. These optional categories are not granted by browser
login or the environment-only setup above.
Heartbeat events belong to the `progress` category; `heartbeat` is not a valid
consent category.

## Retention and withdrawal

Consent is rechecked when recording and replaying. Disable controls prevent new
exports without deleting unsent records. Shared consent files support withdrawal
across workers; environment changes affect the process where they are made and
new workers, not an already running remote worker's environment snapshot.
Exporting a variable in another terminal therefore does not change an existing
training process. Configure it before launch, or use the shared consent files for
withdrawal while workers are running. A worker's explicit disable or narrower
categories cannot be broadened by the coordinator's environment merge.

Re-enabling categories after starting a run without telemetry does not install
observers retroactively. Begin a new run with the intended settings. Restoring
consent for an existing retained outbox permits authorized replay under its
original run identity.

Use `akavion flush --all` to replay retained dashboard accounting after restoring
valid credentials and consent. Replays keep the original destination and run/event
identities. Application telemetry configuration does not authorize any backend
migration, package publication or GPU resource creation.

Usage replay makes bounded passes: each pass has a five-second time limit, and
the multi-directory flush shares a maximum of 64 usage records across directories.
A large offline backlog may need repeated CLI invocations; the live background
uploader schedules another pass after progress. A transient server rejection
retains the record for retry and can delay later records in that run. Corrupt
records and permanent payload rejections are quarantined locally for diagnosis.

## Application-owned providers

Applications can inject a provider with `akavion.telemetry.configure(meter_provider=provider)`
before creating a run. Akavion does not replace the global provider or shut down
an injected provider. Its consent gates stop new measurements; the application
controls exporting or retaining data it already received. Owned OTLP exporters
recheck consent at export time as well.
An application-owned provider can add its own resources or trace exemplars
according to the application's configuration; Akavion does not rewrite them.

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
