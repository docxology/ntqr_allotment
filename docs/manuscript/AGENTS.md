# Manuscript maintenance

- Canonical sections: [abstract](00_abstract.md), [introduction](01_introduction.md),
  [methods](02_methods.md), [results](03_results.md), [discussion](04_discussion.md),
  and [references](99_references.md).
- Rendering inputs: [configuration](config.yaml), [preamble](preamble.md),
  [bibliography](references.bib), and [figure registry](figure_registry.json).
- Directory guides: [manuscript index](README.md),
  [manuscript status](MANUSCRIPT_STATUS.md), and this maintenance guide
  ([AGENTS.md](AGENTS.md)). Follow the [repository policy](../../AGENTS.md)
  and [documentation policy](../AGENTS.md).

Edit the numbered sources here. Keep computed claims as `{{TOKEN}}`
placeholders. Hydration reads the retained study records and writes the
variable map to `output/manuscript_variables.json` and the derived
Markdown to `output/manuscript/`.

From the study root, after [setting up the locked environment](../reproduction.md),
check the retained inputs and generated manuscript files:

```sh
uv run --no-sync python scripts/z_generate_manuscript_variables.py --check
```

For PDF, HTML, and EPUB verification, use the
[pinned Template render](../reproduction.md#pinned-manuscript-render) in a
disposable checkout. That route uses the retained inputs and runs Template
Stage 03 and Stage 04.
