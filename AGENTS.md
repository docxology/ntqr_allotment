# AGENTS.md — ntqr_allotment (root)

Layout: `src/ntqr_allotment/` (all logic), `scripts/` (thin I/O orchestrators), `tests/`, `docs/manuscript/` (source markdown), `output/` (generated: data, figures, pdf, slides, web, manuscript), `docs/` (including the claim audit), `vendor/` (vendored ntqr wheel). `docs/AGENTS.md` exists — see it for docs-tree rules.
Invariants: thin-orchestrator layout — business logic lives only in `src/ntqr_allotment/`; scripts do I/O and call into src. `vendor/ntqr-0.9-py2.py3-none-any.whl` is the pinned dependency; upgrade only with explicit user authorization. Manuscript numbers are token-injected from `output/manuscript_variables.json` at render time — never hand-edit hydrated numbers in `docs/manuscript/` prose.
Verify: `uv run pytest` (tests). Generate variables via `scripts/z_generate_manuscript_variables.py`; analysis entry points are `scripts/run_*.py`.
See the [repository standard](docs/repository-standard.md) for local requirements
and the [shared template policy](https://github.com/docxology/template/blob/main/AGENTS.md)
for conventions across template projects.

Keep development versions aligned with the [release guide](docs/guides/versioning-and-releases.md).
Never commit secrets, force-push, move published tags, bypass failing checks or hand-edit generated artifacts.
Keep release records separate from development exports.
