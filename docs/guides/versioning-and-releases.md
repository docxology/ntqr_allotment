# Versioning and releases

Use CalVer `YYYY.MM.DD[.N]` for development, with a numeric revision for same-day editions.
The planned edition is `2026.12.30`. Keep the package, project metadata, citation, CodeMeta,
paper configuration, and first planned changelog heading aligned. On publication, replace
that heading with the actual release date and set the citation release date.

The [v0.1.0 records](../releases/v0.1.0/README.md) preserve the June publication and later
checkout separately. Keep both Zenodo identifiers with that publication. The development
paper date identifies this edition. It does not announce a release.
Use the [retained-input procedure](../reproduction.md) in a disposable checkout for
development readers. The tracked PDF, HTML, EPUB and figure assets remain historical.

Before release: regenerate derived docs, run tests, add release notes under
`docs/releases/`, and tag only with maintainer authorization. Never move or
delete tags or minted DOIs.
