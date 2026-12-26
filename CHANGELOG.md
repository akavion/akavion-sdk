# Changelog

## Unreleased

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
- Preserve browser device sign-in, explicit telemetry consent and durable replay.
- Use OpenTelemetry as the primary metrics system, with isolated or application-owned
  providers and optional OTLP HTTP/protobuf export.
- Add environment-based consent, standard OTel configuration, private worker
  propagation and process-safe metric export.
- Add source-only platform CI, dependency hashes and public repository boundaries.

New source and artifacts do not inherit historical wheel/GPU qualification.
PyPI publication has not yet occurred.
