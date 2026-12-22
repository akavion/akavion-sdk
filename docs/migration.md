# Migration and evidence scope

This standalone repository contains Akavion's customer SDK, extracted from
source revision `0627ab9c` of the original project. It starts a fresh Git history.
The public tree includes Python SDK/framework bridges, public C++ protocol and
runtime code, pinned build inputs and synthetic SDK tests.

Private planners/search/cost models, hosted services, research harnesses,
experiments, internal qualification records, credentials and binary artifacts
are excluded. Synthetic protocol fixtures required by public unit tests live in
`cpp/tests/fixtures/`; they are not customer records or experiment receipts.

Local authentication requirements and the four-toggle default were changed before
extraction. The new OpenTelemetry integration belongs to this repository and does
not change the currently deployed dashboard/backend protocol. Durable accounting
remains an authenticated Akavion export path; OTLP collectors are separately
configured by the application.

The old repository remains intact while migration is reviewed, including research,
experiments and historical evidence. Removing duplicate source there is a separate
migration change; existing experiment pins and active benchmark environments are
not rewritten by this extraction. The earlier SDK release pull request remains
unmerged.

A source extraction or new default is not a new performance result. Historical
wheels, GPU runs and numerical fixtures retain their original identities. Test
results for this repository must identify the source/artifact and actual scope.
No PyPI package publication occurs automatically when source is pushed here.
