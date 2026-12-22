# Preparing a release

The public package is named `akavion`; the source repository is
`akavion/akavion-sdk`. Source publication does not publish a package. This
procedure uses the existing CMake wheel builder and never uploads automatically.

## Freeze the candidate

1. Review the complete SDK-only diff and dependency/license changes. Commit all
   package/build inputs, including README, LICENSE and NOTICE. Record the full
   source commit and use that exact commit for every release artifact.
2. Run the portable/platform matrix and OpenTelemetry/account tests. Native
   execution and framework checks require the supported Linux/native environment.
   Keep all current dependency and toolchain pins.
3. Build portable and public native wheels from the same clean commit:

   ```sh
   mise run build -- --universal --release --out build/release-portable
   mise run build -- --public-native --release \
     --conan /path/to/reviewed/conan \
     --cython-python /path/to/approved-cython/bin/python \
     --core-deps /path/to/audited/core/generators \
     --verl-deps /path/to/audited/verl/generators \
     --verl-source /path/to/pinned/upstream/verl \
     --out build/release-native
   ```

   Run the native command on the pinned Linux x86_64 / CPython 3.12 toolchain.
   Explicit paths select already reviewed dependencies; they do not authorize
   installing or substituting another dependency version.

The public artifact pair is `akavion-0.8.0-py3-none-any.whl` and
`akavion-0.8.0-cp312-cp312-manylinux_2_39_x86_64.whl`. Pip chooses the compatible
native wheel on that platform/ABI; other supported interpreters receive the
portable account package. The latter does not execute training. No `+cpp` local
version or `linux_x86_64` experimental wheel belongs in a public upload.

## Verify the upload set

```sh
mise run release:verify -- \
  --commit <full-source-commit> \
  --wheel build/release-portable/akavion-0.8.0-py3-none-any.whl \
  --wheel build/release-native/akavion-0.8.0-cp312-cp312-manylinux_2_39_x86_64.whl \
  --out build/release-artifacts.json
```

The offline verifier checks wheel names/tags, exact matching source commits,
clean-source receipts, RECORD hashes and membership, licenses, README metadata,
public dependencies and native byte/bridge receipts. Its manifest records exact
artifact filenames, hashes and sizes. A duplicate, missing, development or
mixed-source artifact is refused. `--portable-only` is a diagnostic mode and
explicitly produces an incomplete artifact set.

Run verification from the Git repository with the recorded source commit's
objects available. Every receipt input hash is checked against that commit's
blob; a receipt's own claim of a commit is insufficient. Release builds must use
those exact source bytes, including line endings. A later documentation commit
does not require rebuilding unchanged release inputs, provided the verifier can
still read the recorded commit's objects.

The manifest is an integrity check, not runtime or GPU qualification. Install the
exact wheels into fresh environments; run `pip check`, CLI/authentication,
installed native contracts and supported framework recipes. Check default and
explicit strategies, failure/refusal behavior, telemetry off/on, withdrawal,
worker deduplication and durable replay. Qualify the exact native wheel on the
advertised GPU recipes; older artifact results cannot be relabelled. Supported
scope must reflect actual successful checks, including any unsupported topology.
GPU resources require a separate explicit budget. Preserve receipts and outboxes.

## Source distributions

This release uploads wheels only. Source is available in the public repository.
There is no approved PEP 517 backend, and direct `pip install .` is unsupported;
do not upload an sdist that implicitly invokes setuptools or claims a working
source-install path. Contributors can build wheels with the documented CMake
commands. Adding a source-install backend is a separately reviewed change.

## Final publication gate

- The manifest's complete artifact pair, current platform CI and exact-wheel
  framework/GPU qualification are all green for the recorded source.
- The README/release notes accurately describe platform, dependency and default
  strategy restrictions. No universal compatibility or performance claim is made.
- The maintainer has confirmed control of the PyPI `akavion` project or has
  configured its first trusted publisher. A read-only PyPI JSON endpoint returned
  404 during preparation; that is not a reservation or proof that the name can be
  registered. Verify access using the actual maintainer account before publishing.
- Publishing authentication is supplied through the hosting service's secure
  mechanism. Never put tokens in source, shell arguments, environment examples,
  build logs or release manifests. TestPyPI and PyPI are separate accounts/indexes;
  a TestPyPI check does not establish production project ownership.
- The owner has approved publication of these exact hashes. Release tags,
  GitHub Release assets and PyPI uploads are final separate actions. Use only an
  already approved publishing client or trusted-publishing workflow; this
  repository's CI does not upload packages.

After publication, verify clean online installs of the base package and `[otlp]`
extra from PyPI, browser sign-in and the intended platform's selected wheel.
Keep package artifacts immutable and retain the manifest and qualification
receipts. Reinstall explicitly when replacing an already installed same-version
private/control wheel; pip does not replace a satisfied identical version.
