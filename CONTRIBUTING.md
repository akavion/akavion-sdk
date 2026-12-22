# Contributing

Thanks for helping improve Akavion. For a bug report, include the SDK version,
Python/platform and framework versions, the selected strategy, and a minimal
synthetic reproduction. Remove credentials, model/customer content and private
run data before sharing anything. Report security issues privately as described
in SECURITY.md.

Discuss substantial API, dependency or compatibility changes before implementing
them. Keep changes focused and add tests for changed behavior. Follow the pinned
build tools and commands in docs/development.md. Do not replace framework or
compiler pins merely to make a check pass.

Preserve the customer's objective and algorithm settings. Optimizations require
explicit preconditions and honest refusal for unsupported configurations. Tests
must distinguish finite numerical checks from performance or learning outcomes.
Never describe a fallback as optimized.

Run affected checks and describe their actual platform and limits in your pull
request. GPU testing is separate from ordinary CPU tests and requires an explicit
resource budget. Contributor environments and test data must be synthetic or
appropriately licensed. Never upload production receipts or secrets.

Use short, descriptive commit messages explaining the change. Submit focused
pull requests with the problem, resulting behavior, validation and limitations.
