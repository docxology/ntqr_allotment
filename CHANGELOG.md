# Changelog

All notable changes to `ntqr_allotment` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). New development uses calendar versions.

## [Unreleased]

### Fixed

- Make fresh independence-sweep CSVs reproducible across Python processes (#49).
- Update the locked AnyIO dependency from 4.14.0 to 4.14.2 to address two security advisories (#47).
- Corrected the verification workflow link and the root guide’s references to local and shared policy.

## [2026.12.30] (planned)

### Changed

- Align the software and development manuscript versions. Preserve the
  [v0.1.0 publication and pre-CalVer checkout](docs/releases/v0.1.0/README.md).
- Correct the active CodeMeta license to MIT and remove the inaccurate creation date.
- Check the archived identifiers and regenerated configuration alongside the development version.

## [0.1.0] - 2026-12-26

### Added

- Docxology public-repository standard surfaces: `docs/`, `docs/manuscript/`,
  `docs/api/`, `docs/guides/`, verification notes, citation metadata, tests/CI
  baseline, and version alignment.
