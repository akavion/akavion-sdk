# Examples

## Explicit strategy configuration

`all-exact.json` requests the same four toggles as the default decorator. Use a
configuration file when you need an explicit, versioned selection for targeted
execution:

```python
from pathlib import Path
import akavion

@akavion.optimize(strategy=Path("examples/all-exact.json"), adapter="trl")
def train():
    # Your existing, supported trainer construction and training loop.
    ...
```

This needs a compatible native SDK and framework environment. It is a selection
example, not a complete GPU training recipe or evidence that arbitrary settings
are supported. Native compatibility and numerical guards still apply.

## OpenTelemetry configuration

See `.env.example` at the repository root for separate consent and destination
settings, and `docs/telemetry.md` for the supported standard variables. The SDK
does not load dotenv files automatically. Configure variables explicitly in the
process that owns training and before starting local distributed workers.

An application can supply its existing provider without replacing the process's
global provider:

```python
from akavion import telemetry

telemetry.configure(meter_provider=my_application_meter_provider)
```

Configure this before starting a run. The application owns that provider's
export, retention and shutdown behavior. Akavion applies its telemetry category controls before recording measurements;
basic and hardware categories default on, while token/request accounting requires
an authenticated Akavion backend connection and is not emitted through OpenTelemetry. Collector credentials are separate from the
saved dashboard credential.
