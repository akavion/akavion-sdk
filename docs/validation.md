# Validation scope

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
- Package publication and exact native-wheel/GPU qualification remain separate
  release steps. No package is published automatically by this repository's CI.
