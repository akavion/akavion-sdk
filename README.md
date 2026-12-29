# Akavion SDK

**Optimize RL post-training with your existing training loop.**

Akavion provides Python framework integrations and a C++ execution runtime for
RL post-training. Keep your training function, choose an execution strategy, and
run locally. An Akavion account is optional for local optimization.

```python
import akavion

@akavion.optimize()
def train():
    # Construct your supported trainer and run your existing training loop.
    ...
```

The default requests four exact schedule optimizations: **rescore fusion**,
**zero-advantage row packing**, **witness elision**, and **fast weight sync**.
The runtime checks each transformation's preconditions. Incompatible workloads
refuse rather than silently changing the algorithm or dropping toggles.

## Installation

Install a published release with pip. To build a wheel from source, follow the
[development guide](https://github.com/akavion/akavion-sdk/blob/main/docs/development.md):

```sh
python -m pip install akavion
```

The portable package provides account management and dashboard connectivity.
Optimized training requires a compatible native wheel and a supported framework
installation; the portable package alone cannot run training. Installing Akavion
does not install or replace Torch, CUDA, or your training framework.

## Quickstart

Use a supported framework configuration, then decorate its entry point:

```python
import akavion

@akavion.optimize(adapter="trl")
def train():
    from trl import GRPOTrainer
    trainer = GRPOTrainer(...)  # Your model, data, and compatible configuration.
    trainer.train()
```

All-four execution has stricter requirements than upstream framework defaults.
For example, a TRL configuration with `use_vllm=False` does not admit fast weight
sync. See [supported configurations](https://github.com/akavion/akavion-sdk/blob/main/docs/compatibility.md) before running.

Explicit strategy selection remains available for targeted execution:

```python
@akavion.optimize(strategy="local/baseline@1", adapter="trl")
def baseline():
    ...

@akavion.optimize(strategy="local/composed-exact@1", adapter="trl")
def rescore_and_pack():
    ...
```

You can also supply an explicit four-toggle configuration dictionary or file.
Local strategies work without signing in. Hosted selection requires platform
access to resolve and authorize the requested strategy.

## Connect to the dashboard

```sh
akavion auth login
akavion auth status --verify
```

Your browser opens the dashboard. Sign in, compare the confirmation code, choose
an organization, and approve the device. The CLI saves a scoped credential;
there is no API key to create or copy. Use `--no-browser` on a remote machine.

**Basic and hardware telemetry are enabled by default while supported SDK runs
execute, including without sign-in.** Reports use infrequent, bounded
OpenTelemetry exports. They contain allowlisted platform/framework and coarse GPU
configuration information, lifecycle counts and GPU process time. No install or
import-time reporting, workload content, or persistent machine identifier is sent.

Disable all telemetry and accounting before launching a run with:

```sh
export AKAVION_TELEMETRY_ENABLED=false
```

**Token consumption and request counts are sent only to the authenticated
Akavion backend for signed-in users**, using durable local records and
idempotent replay. They are excluded from OpenTelemetry analytics. Usage and
hardware controls are independent; previous explicit opt-outs remain effective.
A customer-configured collector replaces the default analytics destination.
See [telemetry and privacy](https://github.com/akavion/akavion-sdk/blob/main/docs/telemetry.md)
for the payload, destinations, cadence and category controls.

## Project status

Execution support is qualified for specific artifacts, framework versions and
recipes. Consult the [validation record](https://github.com/akavion/akavion-sdk/blob/main/docs/validation.md)
for the current evidence and limits. Historical binaries and GPU results retain
their original identities; source changes do not inherit their qualification.

Integrations exist for TRL, veRL, SkyRL, Miles, and Slime. Support is specific to
framework versions, objectives, models, and topology; presence of an adapter does
not establish support for every configuration. No general multi-GPU optimization
or performance guarantee is claimed.

## Documentation and community

- [Examples](https://github.com/akavion/akavion-sdk/blob/main/examples/README.md)
- [Development and builds](https://github.com/akavion/akavion-sdk/blob/main/docs/development.md)
- [Compatibility and execution guards](https://github.com/akavion/akavion-sdk/blob/main/docs/compatibility.md)
- [Validation and limits](https://github.com/akavion/akavion-sdk/blob/main/docs/validation.md)
- [Telemetry and privacy](https://github.com/akavion/akavion-sdk/blob/main/docs/telemetry.md)
- [Contributing](https://github.com/akavion/akavion-sdk/blob/main/CONTRIBUTING.md)
- [Security policy](https://github.com/akavion/akavion-sdk/blob/main/SECURITY.md)
- [Code of conduct](https://github.com/akavion/akavion-sdk/blob/main/CODE_OF_CONDUCT.md)
- [Changelog](https://github.com/akavion/akavion-sdk/blob/main/CHANGELOG.md)

## License

Akavion-owned SDK source is licensed under [Apache-2.0](https://github.com/akavion/akavion-sdk/blob/main/LICENSE).
Third-party components retain their respective licenses; see [NOTICE](https://github.com/akavion/akavion-sdk/blob/main/NOTICE).
