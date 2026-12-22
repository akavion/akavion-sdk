# Development and builds

## Repository boundary

This repository contains the customer SDK: Python entry points and framework
bridges, public C++ protocol/runtime/bindings, and their synthetic tests.
Hosted backend/planning services, research harnesses, experiments, production
receipts and credentials are maintained separately. No access to the compiler
repository is required to check out or build this source tree.

## Portable checks

Inspect `mise.toml` before trusting this checkout. `mise tasks` lists the supported
commands. The development tools retain their recorded pins, including Python
3.12.15, CMake 3.31.12, Ninja 1.13.2, Conan 2.35.0 and Clang 21.1.8.

```sh
# Install the approved, pinned telemetry development dependencies first.
python -m pip install --require-hashes -r requirements/telemetry-hashed.txt
python -m pip download --require-hashes --only-binary=:all: --dest build/otel-wheels -r requirements/telemetry-hashed.txt
mise run test
mise run build -- --universal --out build/portable
```

OpenTelemetry API and SDK are runtime dependencies; the HTTP/protobuf exporter
is optional. Use `requirements-telemetry.lock` for hash-checked base dependencies
and `requirements/telemetry-hashed.txt` for the complete pinned test/exporter environment
with hashes for published wheels across platforms.
Build receipts and downloaded test wheels under `build/` are not source payloads.

The compatibility runner also accepts an existing Python interpreter:

```sh
python scripts/cpp_package/portable_test.py --python /path/to/python
```

Install the resulting wheel into a fresh virtual environment, then run
`python -m pip check`, `akavion --help` and `akavion auth status`.
Use the declared runtime dependencies; disabling dependency resolution is useful
only when the exact dependencies are already installed and checked.

Release builds require reviewed, committed package/build inputs. After committing:

```sh
mise run build -- --universal --release --out build/portable-release
```

Direct `pip install .` source builds are not supported: there is no new PEP517
backend. The wheel builder uses the existing CMake toolchain and Python's standard
library. Do not substitute an implicit build backend or change compiler pins.

## Native checks

```sh
mise run deps
mise run check
mise run fmt:check
mise run lint
mise run sanitize
```

Native dependencies are locked. The build validates the complete Conan graph
before consumption and refuses unknown binary identities. A missing audited
binary is a prerequisite problem, not permission to select another version.
Some recorded target profiles may require separately audited native artifacts.

Native training wheels target the recorded Linux x86_64/CPython 3.12 environment.
Use the builder's `--help` for required paths; veRL support takes `--verl-source`
pointing to the separately maintained, pinned upstream checkout. It does not
vendor or require a checkout of the compiler project. Public native assembly
also needs the approved Cython 3.3.2 build-only environment. Existing native
stripping, ABI, payload and license audits remain part of wheel assembly.

Mise native tasks use MBX with CPU1/1GiB reservations and one compiler job.
Preserve these budgets, target-local outputs and compiler/toolchain pins. Do not
run competing builds, erase shared caches or upload private artifacts.

## Testing scope

Portable tests cover account setup, credentials, usage validation/replay and
selection contracts. Native tests exercise C++ protocol/runtime behavior and
installed payload contracts. Neither class establishes GPU performance or learning
outcomes. A new wheel needs checks against its own identity. GPU runs require an
explicit budget and must preserve their accounting and outboxes before cleanup.

## Cross-compilation

Native cross-compilation needs a separately reviewed target sysroot containing
matching standard-library headers, startup objects and libraries, plus the pinned
compiler and target dependency graph. A host Clang executable alone does not
establish Linux compatibility. This repository does not download or invent a
sysroot; use a reviewed native Linux build environment when those prerequisites
are unavailable.

Native-only framework contract scripts expect an installed native SDK wheel.
Running every script through unrestricted test discovery on a source-only
checkout can fail with `cpp_native_required`; use the canonical portable task for
source-only checks and `test:native -- --python /installed/native/python` for
installed execution contracts. Synthetic adapter fixtures are not GPU training.

The hosted portable matrix tests Python 3.11–3.14 on Linux and macOS. Windows
runs fresh account-wheel installation with actual DPAPI credential handling and
OpenTelemetry/consent checks; the POSIX-only durable training-spool case is
explicitly skipped there. Windows native training is unsupported. Workflow
configuration alone is not a passing test receipt.
