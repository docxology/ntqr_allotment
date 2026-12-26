# Verification — ntqr_allotment

```bash
uv sync --locked --extra dev
uv run --no-sync python scripts/check_research.py
uv run --no-sync pytest
```

`.github/workflows/ci.yml` runs `check_research.py` and pytest after locked sync. Tests cover sortition/fairness, bloc confound and independence sweeps, NTQR solver/agreement/theory, determinism, figure export/runtime, manuscript variables, and evidence checks. Retained evidence and reproduction instructions are in `docs/reproduction.md`; manuscript metadata is in `docs/manuscript/config.yaml` with `references.bib`.
