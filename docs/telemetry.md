# Telemetry and privacy

## Defaults and destinations

Basic and coarse hardware analytics are **on by default during SDK runs**, even
without an Akavion account. Installing or importing the package does not send a
report. Local optimization works without signing in, network access or telemetry.
Anonymous analytics runs through the supported local adapter monitor. Hosted
selection and legacy profiling/generic entrypoints retain their account/category
requirements; they do not gain an unsigned event stream from this change.

Token consumption and request counts are **not anonymous telemetry**. They are
recorded only for an authenticated Akavion backend connection, using the durable
accounting path. They are excluded from SDK OpenTelemetry exports, including
exports to custom collectors and application-owned providers. No paid subscription
check is required; an authenticated dashboard connection is the gate.

| Path | Destination | Reliability and identity |
| --- | --- | --- |
| Default basic/hardware analytics | `https://app.akavion.com/api/v1/telemetry/metrics` | Best-effort OTLP/HTTP JSON; no account, organization or persistent machine identity |
| Custom OpenTelemetry collector | Your configured OTLP endpoint or application-owned provider | Your collector's export, access and retention policy; replaces the default analytics destination |
| Signed-in consumption accounting | Authenticated Akavion dashboard API | Durable local outbox, original event/run identities, acknowledged idempotent replay and exact backend totals |

Anonymous analytics never writes to a customer's run or usage records. It is
untrusted aggregate product data and cannot establish billable consumption.
An Akavion dashboard token is never reused as collector authentication.

The new default analytics endpoint requires its reviewed backend migration and
deployment before public release. Earlier release artifacts retain their original
telemetry behavior and source identities; this change does not inherit their GPU
qualification.

## What is collected

Default analytics uses an allowlist of basic SDK/framework information, run
lifecycle counts, coarse operating system/architecture, GPU family, power-of-two GPU-count/world-size buckets, memory
buckets and observed GPU process time. Hardware descriptors
are normalized before export rather than uploading arbitrary device-name strings.
The exact wire schema is shared with the backend's strict analytics intake.
That endpoint accepts Akavion's restricted OTLP/JSON profile, not arbitrary OTLP
exporters: unknown fields are deliberately rejected to enforce the privacy
allowlist rather than ignored as a general-purpose OTLP receiver would.

No prompts, completions, token IDs, logits, tensors, weights, checkpoints, dataset
paths, raw exceptions, hostnames, physical GPU UUIDs or cluster names are sent.
The default path has no persistent machine identifier. This is not a guarantee
of anonymity: the receiving infrastructure sees connection metadata, and unusual
hardware combinations can be identifying. No claims about universal community
acceptance follow from reducing report frequency.

The SDK does not automatically instrument customer application code or collect
traces or logs. An application-owned provider controls its own additional resources
and exporting; inspect your application configuration separately.

Signed-in accounting additionally includes authenticated organization/run/emitter
attribution, schema and SDK/framework/runtime versions, world size, mode/coverage,
consent/category state, timestamps/sequences and terminal status. GPU accounting
includes GPU model/count, rounded memory size, run-local keyed GPU identifiers and
original process intervals. Physical GPU UUIDs are used locally to derive keyed
identifiers and are not exported. Delivery diagnostics expose incomplete delivery
through bounded drop/error/durability counters, not raw exception messages.

Signed-in GPU process accounting preserves its original native intervals and
is a lower bound separate from cloud-allocated GPU-hours. Unsigned analytics
measures elapsed coordinator-run intervals over discovered GPUs at steps and
completion; it does not sample utilization, GPU activity or exact process
residency. Neither metric is a billable clock. Record provider-allocated GPU-hours
separately. GPU-family discovery is limited by the existing normalized device
vocabulary; unsupported families appear as `other`.

## Token accounting: signed-in users only

Connect this device through your browser:

```sh
akavion auth login
akavion auth status --verify
```

The browser flow obtains a scoped credential; no manual API key is required.
Default accounting settings apply unless you explicitly disable or restrict them.
Logging in with the global disable active saves disabled account preferences,
even if reporting flags are also supplied; removing the environment override later
does not silently restore those saved preferences.
Existing saved opt-outs and withdrawn consent files remain restrictive, even
when dashboard connection credentials are supplied through environment variables.
Profiles created by the previous opt-in CLI commonly saved false preferences;
those users remain opted out after upgrading. Logging in must not silently restore
a prior withdrawal. Explicitly re-enable reporting when that is your intent.

Supported counters are `input_tokens`, `output_tokens`, `prefill_tokens`,
`cache_read_tokens`, `cache_write_tokens`, `reasoning_tokens`, `requests` and
`failed_requests`. Only quantities actually observed by an integration are
recorded. Unknown values remain absent. Prefill/cache counts are subsets of input,
and reasoning counts are a subset of output; do not add them a second time.
These describe inference consumption, not repeated training visits to tokens.

For explicit integrations, set `AKAVION_USAGE_MODE=explicit` before launch and
call `akavion.usage.record` from the coordinator thread owning the decorated run.
Forward worker/thread measurements to that coordinator; its active context does
not automatically propagate to unrelated threads. Use one reporting path for each
measurement and a unique observation ID within the run. Reusing an ID with the
same payload is idempotent, not a way to revise an earlier observation.

## Easy opt-out and independent controls

Disable all new SDK telemetry/accounting recording and export before launch:

```sh
export AKAVION_TELEMETRY_ENABLED=false
```

`OTEL_SDK_DISABLED=true` is also a global disable, including durable accounting
replay. Neither switch disables local optimization. Existing records are retained;
these controls do not erase previously uploaded data or cancel an HTTP request
already in flight. Local execution artifacts and disabled-state diagnostics are
separate from exported telemetry.

Category controls are independent:

```sh
export AKAVION_TELEMETRY_BASIC_ENABLED=false
export AKAVION_TELEMETRY_HARDWARE_ENABLED=false
export AKAVION_USAGE_ENABLED=false
```

Disabling usage leaves basic/hardware analytics available. Disabling hardware
prevents hardware descriptors and GPU-duration measurements from entering
OpenTelemetry analytics. It does not disable signed-in dashboard GPU accounting;
use the dashboard category/consent controls for that, or the global switch for
all paths. Basic=false suppresses run lifecycle analytics; protocol service/SDK
version fields remain necessary for an enabled hardware report. An explicit category/consent
file can further restrict recording and replay; an environment setting cannot
restore a category withdrawn through such a file. Empty or malformed controls fail
closed rather than granting broader collection.

`OTEL_METRICS_EXPORTER=none` disables owned OpenTelemetry export while leaving
otherwise enabled authenticated accounting available. Akavion does not reconfigure
an application-owned provider, but its measurement gates still apply.

## Cadence and overhead

Default analytics batches measurements into a process-shared, bounded queue.
The target cadence is 15 minutes plus 0–10% jitter, with at most two POSTs per
pass and a single process-exit flush with a 1.5-second wait budget. There is no network request per training step or per token observation. Short runs
can therefore produce an exit report even if they do not reach the periodic
interval. Import and installation do not start reporting. Export failure is
isolated from training; analytics can be dropped rather than blocking execution.
The built-in sender clamps `OTEL_METRIC_EXPORT_INTERVAL` to 15–60 minutes; the
custom collector reader accepts 100–3,600,000 milliseconds. Export intervals do
not change durable dashboard recording frequency.

Authenticated accounting has a separate live uploader, backoff and replay budget.
Reducing analytics frequency must not delay durable token recording or weaken
accounting reliability. Retrying the accounting outbox does not increment analytics
again.

## Environment configuration

These are optional configuration names, not a list users must set manually.

| Setting | Purpose |
| --- | --- |
| `AKAVION_TELEMETRY_ENABLED` | Master collection/export switch; false disables all SDK telemetry/accounting |
| `AKAVION_TELEMETRY_BASIC_ENABLED` | Basic analytics switch; default on |
| `AKAVION_TELEMETRY_HARDWARE_ENABLED` | Hardware analytics switch; default on |
| `AKAVION_TELEMETRY_CATEGORIES` | Restrict lifecycle/accounting categories |
| `AKAVION_USAGE_ENABLED` | Signed-in token/request accounting preference; default on, requires authenticated connection |
| `AKAVION_USAGE_MODE` | `explicit` disables automatic engine observation for caller-supplied deltas |
| `AKAVION_ENDPOINT` | Dashboard API origin, distinct from collector configuration |
| `AKAVION_ORG_ID` | Dashboard organization |
| `AKAVION_TOKEN_FILE` | Private dashboard credential file, never the token value itself |
| `AKAVION_CONSENT_FILE` | Explicit lifecycle/accounting category restriction |
| `AKAVION_USAGE_CONSENT_FILE` | Explicit inference-accounting restriction |
| `OTEL_SDK_DISABLED` | Disables OpenTelemetry and durable SDK accounting/replay |
| `OTEL_SERVICE_NAME` | Custom collector service name |
| `OTEL_METRICS_EXPORTER` | `otlp` or `none`; custom export replaces the default destination |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Custom collector base URL |
| `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` | Custom collector metrics URL |
| `OTEL_EXPORTER_OTLP_PROTOCOL` / `OTEL_EXPORTER_OTLP_METRICS_PROTOCOL` | Custom transport selection |
| `OTEL_EXPORTER_OTLP_HEADERS` / `OTEL_EXPORTER_OTLP_METRICS_HEADERS` | Explicit custom collector authentication, never dashboard credentials |
| `OTEL_EXPORTER_OTLP_TIMEOUT` / `OTEL_EXPORTER_OTLP_METRICS_TIMEOUT` | Request timeout in seconds, bounded to 0.05–5 |
| `OTEL_EXPORTER_OTLP_COMPRESSION` / `OTEL_EXPORTER_OTLP_METRICS_COMPRESSION` | Custom collector compression selection |
| `OTEL_METRIC_EXPORT_INTERVAL` | Collector export interval in milliseconds |

Use `true` or `false` for boolean settings. Configure settings in the environment
launching the training process and remote workers. Setting a variable in another
terminal does not modify an already running process. Shared consent files allow
withdrawal across workers; worker restrictions cannot be broadened by coordinator
settings. Start a new run when enabling an observer that was disabled at startup.

Any dashboard endpoint/organization/token-file environment override replaces the
entire saved connection. Specify all three together; partial credentials never
combine with a saved profile. Collector headers are not automatically copied into
Ray job metadata. Configure collector secrets in worker environments deliberately.

## Inspect the effective policy locally

```sh
akavion telemetry status
akavion telemetry preview
```

Both commands are local and send nothing. The commands report the configured default/custom collector, application-owned
provider or disabled destination, with the corresponding interval. They redact
invalid credential-bearing collector URLs. A newly launched CLI has no access to
another process's in-memory queue; its preview may be empty. The preview includes
the destination and permitted built-in resource fields, not a fabricated workload
report or introspection of an application-owned provider.

## Custom collectors and providers

An explicitly configured collector replaces default Akavion analytics; there is
no silent second copy. Existing `OTEL_EXPORTER_OTLP_*` settings inherited from
other tooling also select that custom destination; inspect the launch environment
if you expect Akavion's default endpoint. The optional `akavion[otlp]` extra supports the pinned
HTTP/protobuf exporter. The default HTTP/JSON analytics path does not require that
extra. Custom HTTP/protobuf metrics retain bounded framework/lifecycle labels and
GPU process time; coarse hardware resource dimensions are part of the built-in
JSON analytics path. gRPC is not supported by the SDK-owned exporter.

Configure an existing application provider before creating a run:

```python
from akavion import telemetry
telemetry.configure(meter_provider=my_provider)
```

Akavion does not replace the application's global provider or shut down an injected
provider. The application controls resources, exemplars, exporting and data it has
already received. Owned exporters recheck category controls before export and do
not inherit ambient proxy or authentication settings.

## Retention, withdrawal and replay

Default analytics is best effort, bounded and separate from durable accounting.
The intake stores daily aggregates, with no per-device or per-report archive.
It removes aggregates older than 30 receipt days when intake transactions run;
this is opportunistic cleanup, not a guaranteed deletion deadline when ingestion
is idle. A scheduled retention job is not part of this implementation.
The application database does not store client IPs. Hosting infrastructure access
logs can still contain source/proxy IPs and request metadata under their own
retention settings; this policy does not claim those logs are absent.
Unsigned runs may still write `telemetry-local.json` into an existing execution
directory to hand completed-step metadata back to the driver. This is a local
execution summary, not a durable accounting outbox or token record; a missing
execution directory is not created for analytics.
A lost analytics report cannot be reconstructed into an exact usage bill.

Signed-in token and GPU records retain their original destination, timestamps and
run/event identities through connectivity loss and replay. Disable controls prevent
new collection/export without deleting unsent records. `akavion logout` removes
saved credentials, not retained accounting records or a previously issued server
credential; revoke the credential in dashboard settings when appropriate. Logout
also does not disable account-free basic/hardware telemetry.

After restoring valid credentials and enabled categories, replay retained records:

```sh
akavion flush --all
```

Usage replay makes bounded passes with a five-second window and up to 64 records
shared across directories. Large offline backlogs may need repeated CLI calls;
the live uploader schedules another pass after progress. Corrupt records and
permanent payload rejections are quarantined; transient failures are retained.

Additional hosted-strategy categories (`planning`, `progress`, `metrics`, `evals`)
remain explicit advanced grants through consent files and declared IDs where
required. Default analytics and browser login do not grant training-scalar,
progress or evaluation collection.
