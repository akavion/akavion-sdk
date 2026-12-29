# Changelog

## Unreleased

- Qualify the exact release wheel on single-H100 TRL/veRL and two-H100 veRL scenarios,
  including account-free execution, opt-out, durable accounting and guarded
  refusal of unsupported distributed optimization. See the [validation record](docs/validation.md)
  for the pinned recipes and limits.

- Fail closed on empty consent paths and preserve local completion summaries.
- Report effective exporter configuration and synchronize hardware snapshots.

- Keep portable credential/opt-out tests independent of POSIX training-inbox
  imports on Windows; synchronize final hardware export regression checks.

- Enable infrequent basic and coarse hardware analytics by default, independent
  of sign-in, with granular controls and an easy global opt-out.
- Restrict token/request reporting to authenticated, durable dashboard accounting;
  exclude inference counters from OpenTelemetry analytics.
- Add bounded account-free OTLP/HTTP JSON analytics ingestion separately from
  authenticated consumption records; the reviewed schema-15 backend is deployed.
- Preserve prior explicit telemetry opt-outs and custom collector ownership.

- Prepare exact portable/native artifact manifests and offline release validation.
- Bind public README/license metadata and restored tool dependency locks to release inputs.
- Preserve compatible OpenTelemetry families in existing training environments,
  with bounded requests and header/redirect controls at the public HTTP boundary.
- Record exact-artifact installation and framework validation scopes, including
  the Python 3.11–3.14 Linux/macOS/Windows account matrix.
- Document measured counters, coordinator-thread explicit reporting and bounded
  offline usage replay alongside the telemetry enable/disable controls.

- Extract the customer SDK into the standalone `akavion/akavion-sdk` repository.
- Run local optimized strategies without platform sign-in or access verification.
- Default `@akavion.optimize` and `@akavion.optimize()` to all four exact schedule
  toggles while retaining explicit strategy selection and compatibility guards.
- Preserve browser device sign-in, explicit category restrictions and durable replay.
- Use OpenTelemetry as the primary metrics system, with isolated or application-owned
  providers and optional OTLP HTTP/protobuf export.
- Add environment-based consent, standard OTel configuration, private worker
  propagation and process-safe metric export.
- Add source-only platform CI, dependency hashes and public repository boundaries.

New source and artifacts do not inherit historical wheel/GPU qualification.
PyPI publication has not yet occurred.
