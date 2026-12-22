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
3.12.15, CMake3.31.12, Ninja1.13.2, Conan2.35.0 and Clang21.1.8.

```sh
mise run test
mise run build -- --universal --out build/portable
```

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

Native training wheels target the recorded Linux x86_64/CPython3.12 environment.
Use the builder's `--help` for required paths; veRL support takes `--verl-source`
pointing to the separately maintained, pinned upstream checkout. It does not
vendor or require a checkout of the compiler project. Public native assembly
also needs the approved Cython3.3.2 build-only environment. Existing native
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
