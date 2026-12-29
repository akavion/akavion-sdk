# Validation scope

## Current release candidate (December 28, 2026)

The current artifact pair was built from clean SDK commit
[`9370142`](https://github.com/akavion/akavion-sdk/commit/9370142206f218495ff27d447f62c0abbe0a0392).
The complete offline verifier checked both wheels against that commit's actual
Git blobs, metadata, licenses, RECORD and native receipts. A later documentation
commit does not change those recorded artifact identities.

| Artifact | SHA-256 |
| --- | --- |
| `akavion-0.8.0-py3-none-any.whl` | `8693194a97f08d27c749b0d82f5b50bcd7be4a248fcbc03f4c72e18f4ca339bc` |
| `akavion-0.8.0-cp312-cp312-manylinux_2_39_x86_64.whl` | `be84e0567bb141259828f3d0aacafb3a31e5e70be098edd489b8c96fe4d5bac0` |

| Check | Result and scope |
| --- | --- |
| Portable/source suite | 198-test suite passed with one explicit native-extension skip, plus four repository checks on macOS / CPython 3.12.15 |
| Hosted account-package matrix | All 12 checks passed at `9370142`: Linux, macOS and Windows on Python 3.11–3.14; this does not establish native training support on those platforms |
| Exact portable installation | Fresh base-only install and `pip check` passed, including default routing, opt-out and invalid-configuration checks |
| Upload-pair wheel selection | Real offline pip selected the native wheel for compatible Linux/CPython 3.12 tags and the portable wheel for older glibc, Linux/Python 3.11, macOS arm64 and Windows target tags; these selection checks do not run the target operating systems |
| Native build | Exact clean Linux build, compiled bridges, six veRL CTests and package/ELF policies passed |
| Installed native contracts | Offline Ubuntu 24 / glibc 2.39 / Linux x86_64 / CPython 3.12.15 install and `pip check` passed; 211 installed tests passed and two optional real SkyRL/Megatron tests were skipped |
| Native build boundaries | Canonical installed `test:native` and 43 dependency/configuration boundary cases passed |
| Installed-code audit | All 51 shipped ELF extensions passed the ABI audit; the installed payload reconciled with wheel hashes: 16 readable Python files and 51 extensions, without private planner or research payloads |
| Live authenticated accounting | The exact installed wheel recorded one synthetic observation containing all eight counters, retained original bytes/identity/time through a simulated pre-send interruption, uploaded it to the real backend, then replayed after a deliberately discarded acknowledgement; the backend returned `duplicate`, retained `event_count=1` and exact totals/presence counts; the run completed with no pending records |
| Live unsigned sender and opt-out | The unchanged built-in sender made one credential-free POST through `app.akavion.com` and received HTTP 200; its payload contained run counts and service/SDK/OS/architecture fields, without token or identity fields; global OFF produced zero network attempts |
| Backend deployment | The matching production schema-15 API is live; the exact image passed pinned-planner/Linux CI, image auditing and production-mode PostgreSQL 17 TLS/readiness/shutdown checks; its deployment baselines acknowledge the verified manual rollout |
| Live API and persistence | 24 candidate and 24 public app-proxy checks passed, covering accounting deduplication/isolation and restricted anonymous intake/privacy refusals; all original 41 table counts survived migration, all 42 tables have forced RLS, and the pre/post backups restored into isolated PostgreSQL 17 |
| Current GPU environment installation | Normal exact-wheel installs and `pip check` passed in independent pinned TRL/veRL environment copies, retaining their OpenTelemetry 1.45.2/1.42.1 families; only the approved veRL-copy NumPy 2.3.5 fix was applied |
| Single-H100 TRL Baseline and all-four | Both completed two updates with exact authenticated backend token totals and healthy closed GPU accounting; the synthetic-objective all-four case also required nonzero gradients, changed trainable weights and packing/synchronization evidence |
| Unsigned single-H100 TRL and veRL | Each completed two all-four updates without credentials, backend registration or token-usage outboxes; actual unsigned sender witnesses contained only run-count/GPU-duration metrics and the permitted coarse hardware fields |
| Full opt-out on H100 | The all-four TRL case completed two updates with changed trainable weights under `AKAVION_TELEMETRY_ENABLED=false`, with zero observed SDK transport attempts and zero OTLP requests |
| Single-H100 veRL conservative synchronization | Two all-four updates passed with one required initial broadcast and two stationary skips, exact authenticated backend token totals and healthy closed GPU accounting; initial-broadcast elision was not exercised |
| Two-H100 veRL Baseline | Two real distributed updates passed; one coordinator accounted for both bound GPUs without duplicate intervals, with exact backend inference totals and healthy closed GPU accounting |
| Two-H100 optimized refusal | The all-four path refused with `verl_packing_capability`; independent journals on both ranks recorded zero attempted/completed optimizer updates, and the failed run closed with healthy GPU accounting and zero usage events |
| Evidence retention and cleanup | Both GPU archives passed off-VM whole-file/per-member hash and credential checks, including closed accounting outboxes; fresh provider inventory confirmed both test VMs and all four temporary disks deleted, with original machine/disk/image identities and attachments preserved |

The live accounting fixture uses synthetic aggregate counters, not actual model
inference or GPU work. The unsigned CPU fixture establishes the actual sender and
privacy boundary; it does not qualify GPU discovery or distributed accounting.
The earlier source-only macOS native-suite failure remains an unsupported-host
attempt, rather than being relabelled as a native pass.

The current GPU recipes use `Qwen/Qwen3-4B` revision
`1cfa9a7208912126459214e8b04321603b3df60c`, Ubuntu 24.04, glibc 2.39,
CPython 3.12.15, H100 80GB GPUs and NVIDIA driver 580.178.04. TRL uses commit
`def29c3fac07df25698a7b4aed8b1dcaf85457ce`, Torch 2.11.0, Transformers 4.56.2
and vLLM 0.23.0; veRL uses its pinned 0.9.1 source set, Transformers 5.9.0 and
vLLM 0.24.0. Each successful training case runs two updates. The position-based
TRL reward is a synthetic execution fixture, not evidence of learning quality,
speedup or general numerical equivalence.

Input/output tokens and request counts in these GPU checks come from actual
vLLM results. Cache-read tokens are included when the engine reports
`num_cached_tokens`; prefill tokens are then derived as input minus cache-read
tokens. Cache-write, reasoning and failed-request counts are absent when the
framework does not report them. The earlier all-eight-counter CPU fixture is
separate synthetic API/replay coverage. Signed GPU runs were independently
re-read from production after completion, with exact totals and per-counter
presence counts. Anonymous/custom OTLP exports contain no token counters.

The Linux build host correctly refused installation of the newer
`manylinux_2_39` wheel on its older glibc. Installed checks used the compatible
Ubuntu 24 runtime without bypassing wheel tags. Initial test-fixture failures
(missing pinned Bun in the Rust-only builder, a test CA used as a server leaf,
isolated Python module loading and an HTTPS observer) were retained and corrected;
no SDK source, TLS verification or dependency pin was weakened to pass them.

The current wheel passed all eight single-/two-H100 scenarios above. Two-GPU
all-four execution remains unsupported: its expected refusal is a safety check,
not optimized distributed execution support. Historical numerical, performance
and synchronization fixtures below retain their original artifact identities;
they are not new results for this wheel.

**Remaining publication gates:** confirm PyPI project control/trusted publishing
and approve the exact upload hashes separately. No package, release tag or release
assets have been published by this validation. See
[the release procedure](releasing.md).

## Historical 0.8.0 candidate (3bc7478)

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
