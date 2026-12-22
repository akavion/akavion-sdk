# Compatibility and execution guards

## Installation versus training

| Package path | Scope |
| --- | --- |
| Portable Python wheel | CLI, credentials and dashboard connection on supported Python/OS combinations |
| Native Linux wheel | C++ runtime and framework bridges for the wheel's exact platform/ABI |
| Framework installation | Separately installed, pinned training/serving dependencies |

Python metadata currently permits 3.11–3.14. A portable wheel tag does not prove
runtime compatibility on every platform or provide native training support.
The extracted repository and its new artifacts need their own qualification;
historical single-H100 and Windows results do not transfer automatically.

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

Earlier single-H100 TRL/veRL checks, on their original binaries, establish only
their recorded recipes. Two-H100 checks established Baseline/control operation
and unsupported-packing refusal; the full optimized two-GPU matrix did not pass.
No general distributed optimization claim follows. The four-toggle default has
not been newly GPU-qualified by the repository extraction.

Keep code, model structure, trainable membership and objective/batching settings
fixed for a run. Create a new trainer/run after changing them. Normal optimizer,
weight and scheduler updates remain part of the customer's training algorithm.

## Telemetry dependency compatibility

The base package pins OpenTelemetry API and SDK to version 1.46.2. This is a
compatibility contract for the reviewed exporter transport behavior; an
environment locked to another OpenTelemetry version may need a separate virtual
environment. Installation is not conflict-free for every pre-existing package
lock. The optional HTTP exporter is pinned to the same release. Akavion does
not upgrade framework or compiler pins to accommodate a telemetry conflict.
