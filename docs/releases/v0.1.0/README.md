# Publication and checkout history

The [v0.1.0 source](https://github.com/docxology/ntqr_allotment/tree/9bdbdff9c9efadd60af00753dda75ef128f9dedb) was published on 2026-06-30. Its [paper configuration](tagged-config.yaml) records the 2026-06-25 manuscript date, [concept DOI](https://doi.org/10.5281/zenodo.21083779) and [version DOI](https://doi.org/10.5281/zenodo.21083780). See the [publication record](../../PUBLICATION_PACKAGE.md) for artifact provenance. The tag did not include a root citation or CodeMeta file.

The [December standard adoption](../v0.1.0.md) retained the earlier version number. These files preserve the last checkout before calendar versioning at [commit `3c1305fb10`](https://github.com/docxology/ntqr_allotment/tree/3c1305fb109b4573b8df284ba6a2c2fee55b5ba0).

- [Citation](pre-calver/CITATION.cff) and [CodeMeta](pre-calver/codemeta.json). The old CodeMeta license and creation date conflict with the MIT license and the June publication. Use the active metadata for development.
- [Paper configuration](pre-calver/config.yaml), the [hydrated configuration](pre-calver/hydrated-config.yaml) with its generator header, and its [render manifest](pre-calver/render_manifest.json). Manifest paths are relative to that checkout.

[Source paths and SHA-256 digests](sources.json) distinguish both records. Verify with `uv run --no-sync pytest tests/test_development_version.py`. For an independent check, compare `git show v0.1.0:manuscript/config.yaml` against the tagged copy and `git show 3c1305fb109b4573b8df284ba6a2c2fee55b5ba0:CITATION.cff` against the pre-CalVer citation.
