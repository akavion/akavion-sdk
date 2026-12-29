# Compatibility and execution guards

## Installation versus training

| Package path | Scope |
| --- | --- |
| Portable Python wheel | CLI, credentials and dashboard connection on supported Python/OS combinations |
| Native Linux wheel | C++ runtime and framework bridges for the wheel's exact platform/ABI |
| Framework installation | Separately installed, pinned training/serving dependencies |

Python metadata currently permits 3.11–3.14. A portable wheel tag does not prove
runtime compatibility on every platform or provide native training support.
The prepared native wheel targets Linux x86_64, glibc 2.39 or newer, and CPython
3.12; its qualification uses CPython 3.12.15. Other compatible interpreters and
platforms receive the portable account package. Linux/macOS/Windows account
installation checks passed across Python 3.11–3.14; these do not establish native
training support on those combinations.

## Default strategy

Both decorator forms request the same four-toggle schedule:

```python
@akavion.optimize
# or: @akavion.optimize()
```

- Rescore fusion
- Zero-advantage row packing
- Witness elision
- Fast weight sync

These are existing guarded execution mechanisms. All requested preconditions
must hold. The SDK refuses unsupported configurations; it does not silently turn
off an optimization, change the objective or label a fallback optimized.

For the current TRL composed path, requirements include `dr_grpo`, zero KL
coefficient, colocated vLLM with the admitted importance-sampling correction,
and aligned generation/gradient-accumulation geometry greater than one. Fast
weight sync adds serving/model/precision restrictions. A typical upstream TRL
configuration with `use_vllm=False` does not meet the all-four requirements.
These examples are not an exhaustive admission checklist: runtime guards remain
authoritative for the pinned adapter and configuration.

Choose a narrower explicit strategy when needed:

```python
@akavion.optimize(strategy="local/baseline@1", adapter="trl")
def baseline():
    ...

@akavion.optimize(strategy={
    "schema": "akavion.strategy-config.v4",
    "optimizations": {
        "rescore_fusion": True,
        "zero_advantage_row_packing": True,
        "witness_elision": False,
        "fast_weight_sync": False,
    },
}, adapter="trl")
def selected_schedule():
    ...
```

The named `local/composed-exact@1` selector also selects rescore fusion plus row
packing. Explicit hosted selectors retain their platform authorization and
resolution behavior. Local execution needs no sign-in, even if a configured
credential is rejected or the backend is unavailable.

## Frameworks and topology

The source includes TRL, veRL, SkyRL, Miles and Slime integrations. Each has its
own source/version, model, objective, batch, precision and topology guards.
Integration code is not universal qualification of that framework.

The [validation record](validation.md) binds current installation and GPU
execution evidence to exact artifact hashes and recipes. It distinguishes real
framework runs, synthetic-objective execution, isolated synchronization and
numerical fixtures. Historical binaries do not qualify later source. Unsupported
FSDP packing must refuse, and no general distributed optimization claim follows.

Keep code, model structure, trainable membership and objective/batching settings
fixed for a run. Create a new trainer/run after changing them. Normal optimizer,
weight and scheduler updates remain part of the customer's training algorithm.

## Telemetry dependency compatibility

The base API/SDK and optional HTTP exporter permit OpenTelemetry 1.42.1 through
1.46.2. This preserves the existing telemetry families in the pinned training
stacks instead of forcing an upgrade. Development and clean-install qualification
keep the exact 1.46.2 dependency hashes in `requirements/telemetry-hashed.txt`.
The real HTTP/protobuf, consent, header, redirect and shutdown tests were run on
1.42.1, 1.45.2 and 1.46.2; each intermediate patch release was not separately
qualified.
The SDK uses the public Requests transport boundary for header precedence,
redirect rejection and a 65,536-byte limit on the wire body after compression.
The SDK-owned provider emits a fixed set of counters with bounded labels.

Keep the telemetry family already pinned by your application. If adding the
`otlp` extra to an environment that pins only the API/SDK, include that SDK pin
in the installation command so pip selects a matching exporter, for example:

```sh
python -m pip install 'akavion[otlp]' 'opentelemetry-sdk==1.42.1'
python -m pip check
```

Installation cannot resolve every pre-existing package lock. Akavion does not
change framework, compiler or application-exporter pins to accommodate conflicts;
use a separate environment when the required versions do not overlap.
