# Validation scope

## Default-on hardware telemetry change (December 27, 2026)

This change is separate from the historical candidate below. Basic and coarse
hardware analytics default on for supported local adapters; unsigned execution
uses an in-memory path with no durable accounting or token inbox. Token/request
counts are confined to authenticated backend accounting and excluded from OTLP.

The final macOS / CPython 3.12.15 canonical suite passed 186 tests (one native
extension skip) and four repository checks. Coverage includes the real finalization
sequence retaining hardware after unbinding, signed-out owner/veRL gates with no
spool creation, private credential validation, saved opt-outs, fork isolation,
queued withdrawal, custom collector ownership and real OTLP/HTTP transport checks.
A fresh portable installation with only base dependencies passed `pip check`,
local status/preview commands and global-off checks. The actual SDK JSON payload
was decoded with the official OTLP protobuf schema and ingested by the backend's
isolated PostgreSQL contract test. Independent Opus 5.5 High review and a focused
recheck closed both SDK P1 findings; backend review found no production P0/P1.

Neon High release review follow-ups passed 195 portable/source tests (one native
extension skip) and four repository checks locally. They cover explicit empty
consent-file overrides, local unsigned completion summaries, effective collector
routing, out-of-order aggregate timestamps and synchronized hardware snapshots.
Native accounting fixtures now explicitly configure private credentials for
signed-in cases and distinguish unsigned/default-off paths. The full native
accounting suite still requires a compatible installed extension and remains
unqualified on this host.

The focused Neon High recheck closed all three P1 findings. Its remaining
non-blocking observations were corrected: CLI routing and the owned exporter share
pure configuration validation, rebinds replace prior hardware metadata, and local
summaries refuse symlinked directories. The final local suite passed 198 tests
(one native-extension skip) and four repository checks. The new head must retain
its own cross-platform CI result; the earlier 12-check pass belongs to `1950c9b`.

The new policy has not been GPU-qualified as a new native artifact. The source-only
native telemetry suite could not run successfully without the native extension;
that failed attempt is not a qualification pass. The historical GPU results and
wheel hashes below retain their original source identities and telemetry policy.
The updated three-OS/four-Python CI matrix must pass for the new PR before release.

Backend PR 27 includes manual schema 15 and remains undeployed. Its ordinary Rust
workspace and final scoped PostgreSQL tests passed, but its required full backend
CI gate is blocked by an unavailable hash-matching pinned planner binary. Do not
publish a package relying on the default endpoint before the reviewed rollout.

Review follow-ups deliberately retain fresh local credential/consent reads rather
than cache withdrawal indefinitely. Revoked-but-locally-present credentials can
retain bound spools for later authorized replay; server authorization is checked
on upload. Unsupported normalized GPU families remain `other`, preserving the
existing native protocol vocabulary. Analytics is untrusted best-effort data with
bounded buffers; it is not exact accounting or unique-user measurement.

## Prepared 0.8.0 candidate

The portable and native wheels below were built from clean SDK commit
[`3bc7478`](https://github.com/akavion/akavion-sdk/commit/3bc747811449d2a962579d67017fb4fc0398ceaf).
They are prepared artifacts with the scoped qualification below, not a published
package or a general framework/GPU compatibility claim.

| Artifact | SHA-256 |
| --- | --- |
| `akavion-0.8.0-py3-none-any.whl` | `a08844a18862ae637cf526df1895bdf4a4b180e2d3ba3c40fb7265d229d390cf` |
| `akavion-0.8.0-cp312-cp312-manylinux_2_39_x86_64.whl` | `76bd9ab8b658c9ce79bc8425007d743fe51a42e3990ab8d363fc0618b2b65b83` |

GPU framework runs used `Qwen/Qwen3-4B` revision
`1cfa9a7208912126459214e8b04321603b3df60c`, Ubuntu 24.04, glibc 2.39,
CPython 3.12.15, Torch 2.11.0 and H100 80GB devices. TRL used commit
`def29c3fac07df25698a7b4aed8b1dcaf85457ce`, Transformers 4.56.2 and
vLLM 0.23.0; veRL used its pinned 0.9.1 source set, Transformers 5.9.0 and
vLLM 0.24.0. The separate numerical fixture has its narrower synthetic scope
described below.

| Check | Result and scope |
| --- | --- |
| Complete artifact pair | Passed the offline verifier: matching clean source, committed Git input hashes, metadata, entry points, licenses, RECORD, native ABI tags and compiled bridges |
| Portable source checks | 151 tests and four repository-boundary checks passed on macOS / CPython 3.12.15 |
| Exact portable installation | Fresh offline `[otlp]` installation and `pip check` passed; credential-file rotation/logout exercised actual POSIX custody with authentication mocked; installed metric/disable controls and invalid-consent rejection passed |
| Hosted installation matrix | All 12 Linux/macOS/Windows jobs passed on Python 3.11–3.14 at `bddc495`, including Windows credential/DPAPI and OpenTelemetry checks; these jobs exercise the portable package, not native training |
| Browser device connection | The installed candidate completed browser approval and verified the saved credential against the production API for the internal test organization; no manual API-key setup was used |
| Linux native build | Pinned Linux x86_64 / CPython 3.12.15 build and six veRL native/source-contract CTests passed |
| Installed OpenTelemetry | All 17 tests passed without skips on Ubuntu 24.04 in fresh 1.46.2 and retained 1.42.1 environments, including the actual native/Python consent differential |
| Transport compatibility | Earlier 16-test transport runs passed on existing 1.42.1, 1.45.2 and 1.46.2 families; source-only native-parser skips were explicit |
| Existing ML dependencies | Normal SDK/base and `[otlp]` installs preserve the existing 1.42.1 family; four inherited non-OTel conflicts remain in the unsupported CPU ML overlay and are not presented as a clean supported training environment |
| GPU framework environments | Normal exact-wheel `[otlp]` installs and `pip check` passed in independent TRL/veRL copies, preserving their 1.45.2/1.42.1 OTel families; only the approved veRL-copy NumPy 2.3.5 fix was applied, and upstream controls contained no SDK modules |
| Installed contracts | Native package 10/10, local telemetry 10/10, SkyRL 19/19, Miles 18/18, Slime 18/18 and source-shaped veRL hooks 28/28 passed; these adapter fixtures are not real GPU framework training |
| SkyRL projection | Seven tests passed; two real Megatron-environment cases were skipped because that pinned environment was unavailable |
| Real CPU framework execution | Pinned TRL completed two Baseline updates and two startup-verification updates without an account; default all-four refused before any optimizer update on the unsupported CPU/no-serving configuration |
| Real single-H100 controls and Baseline | Pinned TRL/vLLM and veRL/Ray/FSDP/vLLM each completed two upstream and two Baseline updates; consented SDK runs passed closed GPU accounting, exact backend token/presence counts and counter-only OTLP comparisons |
| Synthetic-objective TRL all-four execution | Default selection, default-off without sign-in, and explicit four-toggle selection each passed two real updates with nonzero gradients, changed trainable weights, packing/witness counters and the changed-sync path; the telemetry-on cases passed exact backend and OTLP comparisons, and the default-off case recorded zero SDK/OTLP transport attempts |
| Separate synthetic FSDP numerical fixture | Six real FSDP1 assembled-forward updates passed the declared finite gradient/parameter bounds with mixed, nonzero and all-zero advantages and frozen-weight checks; this is not full Ray/all-four numerical equivalence |
| Isolated changed-LoRA synchronization | Actual optimizer work changed every adapted resident tensor; initial, changed and stationary states matched independent PEFT merges exactly at resident precision, with the source base and unadapted resident weights preserved and closed backend GPU accounting |
| veRL conservative initial synchronization | Separate read-only verification confirmed the original dummy-load run's required initial broadcast and two stationary skips, worker/source identity, and exact backend/OTLP totals; the original initial-elision coverage failure remains recorded |
| veRL OpenTelemetry veto | A fresh scenario-labelled dummy-load run completed two all-four updates without an account under `OTEL_SDK_DISABLED=true`; original no-transport, empty-outbox and collector checks passed with zero attempts |
| Real two-H100 Baseline | Two-rank veRL/FSDP completed two updates with exact backend inference counters, counter-only OTLP comparison and one coordinator accounting for both bound GPUs without duplicate intervals |
| Real two-H100 optimized refusal | The all-four two-rank FSDP case refused with `verl_packing_capability`; independent per-rank optimizer journals required zero attempted/completed updates, and failed-run lifecycle, closed GPU accounting, usage and OTLP checks passed |
| Durable inference replay | Actual loopback HTTP, lost acknowledgement, outage, consent withdrawal and subprocess restart preserved event bytes/identity and deduplicated totals; synthetic counters, not production consumption or GPU outage qualification |
| Installed-code audit | Native wheel contains 15 readable Python files, 51 native extensions and 12 license/notice files; all native extensions passed the ELF/platform policy; no private research/planner payloads were shipped |
| Evidence retention and cleanup | Both GPU archives and their file inventories were verified off-VM; all test VMs and four temporary persistent disks were deleted, with original environments preserved |

The standalone native package and framework checks use the exact wheel above.
Later test-only fixes through
[`cc0247b`](https://github.com/akavion/akavion-sdk/commit/cc0247b78797a06e55a8c589d5207915f782a285)
correct obsolete disabled-reporting expectations; they change no wheel inputs.
Disabled telemetry can retain a local disabled-state diagnostic without creating
an authenticated registration or accounting spool.

The hosted matrix receipt is
[Actions run 51981179798](https://github.com/akavion/akavion-sdk/actions/runs/51981179798).
Its later documentation/test commit changes no candidate wheel inputs.

PyPI publisher configuration/ownership confirmation and publication approval
remain maintainer steps. Earlier two-toggle GPU results do not qualify this
all-four artifact. The two-GPU optimized FSDP case is an expected refusal, not
optimized execution support; no general multi-GPU optimization claim is made.
SDK source is public and compiled delivery does not prevent inspection or
decompilation.

The synthetic TRL fixture deliberately supplies a position-based test reward
before trainer construction. It exercises nonzero gradients without changing the
SDK or the original math-reward corpus. It provides execution and changed-sync
path evidence, not learning-quality, resident-weight equality, numerical
equivalence or performance evidence. The original math-reward TRL run completed
two stationary-weight updates and its stronger changed-sync coverage gate remains
recorded as unexercised. Similarly, the original veRL dummy-load recipe requires
an initial weight broadcast; its optional initial-elision coverage predicate is
not applicable. Original qualification failures are retained separately from
scenario-specific evidence.

Closed GPU-accounting checks use the backend's exact conservative duration:
the smaller of the UTC and monotonic spans, multiplied by bound GPUs. The two
clock readings can differ by nanoseconds. Qualification retains the earlier
monotonic-only QA failures and verifies the actual backend clamp, continuous
GPU bindings and complete acknowledged wire coverage without a missing-time
tolerance.

## Initial extraction checks

The following records describe the earlier source-extraction checks; they do
not replace the exact-artifact checks above.

The standalone source tree was checked on macOS arm64 with CPython 3.12.15 and
the pinned LLVM 21.1.8/CMake/Conan toolchain. Results are scoped to the tested
source and environment, not arbitrary frameworks or GPUs.

| Check | Result and scope |
| --- | --- |
| Public C++ build | 166 build steps completed; 65/65 protocol/runtime/boundary CTests passed |
| Formatting and analysis | Pinned formatting passed; targeted static analysis passed for affected native test sources |
| Portable SDK suite | 142 tests passed, including a fresh offline account-wheel installation with declared dependencies |
| Repository boundary | Four tests passed, including absence of private research modules in source and distribution manifests |
| OpenTelemetry | Real metric readers and actual HTTP/protobuf exports tested; gzip, fork isolation, consent, headers, exemplars and final-export timing covered |
| Dependencies | Pinned telemetry environment passed `pip check`; downloaded wheel hashes matched the recorded public-release hashes |
| Documentation | Local Markdown links resolve |

The OpenTelemetry/configuration suite runs 15 tests; the native-versus-stdlib
consent-parser corpus is explicitly skipped when the native Python extension is
unavailable. Independent review found and resolved extraction and exporter
blockers before source publication.

## Explicit limits

- Native Python/framework execution requires an installed compatible native SDK.
  A source-only macOS run of those contracts fails with `cpp_native_required`;
  it is not reported as a successful framework qualification.
- The tested Mac sanitizer runtime hung on an instrumented empty main. Full SDK
  ASan/UBSan testing is recorded as unsupported/skipped, without changing compilers.
- The hosted matrix is configured for Python 3.11–3.14 on Linux/macOS and Windows
  account/DPAPI plus OTel checks. Workflow definitions are not receipts; consult
  the actual Actions run for each commit.
- No new GPU run, performance result or learning outcome was produced by the
  extraction or OTel work. Earlier binaries and GPU results keep their original
  identities. The all-four default still requires every compatibility guard.
- GPU qualification and package publication remain separate release steps.
  No package is published automatically by this repository's CI.
