# Verification — ntqr_allotment

```bash
uv sync --locked --extra dev
uv run --no-sync python scripts/check_research.py
uv run --no-sync pytest
```

The [tests workflow](../.github/workflows/tests.yml) defines the locked sync,
`check_research.py` and pytest steps for Python 3.12 and 3.13.

Tests cover sortition/fairness, bloc confound and independence sweeps, NTQR solver/agreement/theory, determinism, figure export/runtime, manuscript variables, and evidence checks. Retained evidence and reproduction instructions are in `docs/reproduction.md`; manuscript metadata is in `docs/manuscript/config.yaml` with `references.bib`.
