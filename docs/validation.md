# Validation scope

## Prepared 0.8.0 candidate

The portable and native wheels below were built from clean SDK commit
[`3bc7478`](https://github.com/akavion/akavion-sdk/commit/3bc747811449d2a962579d67017fb4fc0398ceaf).
They are prepared artifacts, not a published package or a GPU-qualified release.

| Artifact | SHA-256 |
| --- | --- |
| `akavion-0.8.0-py3-none-any.whl` | `a08844a18862ae637cf526df1895bdf4a4b180e2d3ba3c40fb7265d229d390cf` |
| `akavion-0.8.0-cp312-cp312-manylinux_2_39_x86_64.whl` | `76bd9ab8b658c9ce79bc8425007d743fe51a42e3990ab8d363fc0618b2b65b83` |

| Check | Result and scope |
| --- | --- |
| Complete artifact pair | Passed the offline verifier: matching clean source, committed Git input hashes, metadata, entry points, licenses, RECORD, native ABI tags and compiled bridges |
| Portable source checks | 151 tests and four repository-boundary checks passed on macOS / CPython 3.12.15 |
| Exact portable installation | Fresh offline `[otlp]` installation and `pip check` passed; credential-file rotation/logout exercised actual POSIX custody with authentication mocked; installed metric/disable controls and invalid-consent rejection passed |
| Linux native build | Pinned Linux x86_64 / CPython 3.12.15 build and six veRL native/source-contract CTests passed |
| Installed OpenTelemetry | All 17 tests passed without skips on Ubuntu 24.04 in fresh 1.46.2 and retained 1.42.1 environments, including the actual native/Python consent differential |
| Transport compatibility | Earlier 16-test transport runs passed on existing 1.42.1, 1.45.2 and 1.46.2 families; source-only native-parser skips were explicit |
| Existing ML dependencies | Normal SDK/base and `[otlp]` installs preserve the existing 1.42.1 family; four inherited non-OTel conflicts remain in the unsupported CPU ML overlay and are not presented as a clean supported training environment |
| Installed contracts | Native package 10/10, local telemetry 10/10, SkyRL 19/19, Miles 18/18, Slime 18/18 and source-shaped veRL hooks 28/28 passed; these adapter fixtures are not real GPU framework training |
| SkyRL projection | Seven tests passed; two real Megatron-environment cases were skipped because that pinned environment was unavailable |
| Real CPU framework execution | Pinned TRL completed two Baseline updates and two startup-verification updates without an account; default all-four refused before any optimizer update on the unsupported CPU/no-serving configuration |
| Durable inference replay | Actual loopback HTTP, lost acknowledgement, outage, consent withdrawal and subprocess restart preserved event bytes/identity and deduplicated totals; synthetic counters, not production consumption or GPU outage qualification |
| Installed-code audit | Native wheel contains 15 readable Python files, 51 native extensions and 12 license/notice files; all native extensions passed the ELF/platform policy; no private research/planner payloads were shipped |

The standalone native package and framework checks use the exact wheel above.
Later test-only fixes through
[`cc0247b`](https://github.com/akavion/akavion-sdk/commit/cc0247b78797a06e55a8c589d5207915f782a285)
correct obsolete disabled-reporting expectations; they change no wheel inputs.
Disabled telemetry can retain a local disabled-state diagnostic without creating
an authenticated registration or accounting spool.

Fresh single-/two-H100 qualification, the current candidate's hosted platform
matrix, complete browser device approval, PyPI ownership and publication approval
remain release gates. Earlier two-toggle GPU results do not qualify this
all-four artifact. The proposed two-GPU optimized FSDP case must refuse; no
general multi-GPU optimization claim is made. SDK source is public and compiled
delivery does not prevent inspection or decompilation.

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
