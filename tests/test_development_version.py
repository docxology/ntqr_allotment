"""Keep the planned software edition separate from the published study."""

from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import tomllib

import yaml

from ntqr_allotment import __version__
from ntqr_allotment.config import DEFAULT_CONFIG

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/releases/v0.1.0"
CONCEPT = "10.5281/zenodo.21083779"
RECORD = "10.5281/zenodo.21083780"


def _yaml(file: Path) -> dict:
    return yaml.safe_load(file.read_text(encoding="utf-8"))


def _json(file: Path) -> dict:
    return json.loads(file.read_bytes())


def _toml(name: str) -> dict:
    return tomllib.loads((ROOT / name).read_text(encoding="utf-8"))


def test_development_metadata_agrees_without_claiming_release() -> None:
    version = _toml("pyproject.toml")["project"]["version"]
    assert re.fullmatch(r"[0-9]{4}\.[0-9]{2}\.[0-9]{2}(?:\.[1-9][0-9]*)?", version)
    edition = date(*map(int, version.split(".")[:3]))
    assert version == __version__
    local = [p for p in _toml("uv.lock")["package"] if p["name"] == "ntqr-allotment"]
    assert [p["version"] for p in local] == [".".join(str(int(v)) for v in version.split("."))]
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.findall(r"^## \[\d.*$", changelog, re.MULTILINE)[0] == f"## [{version}] (planned)"
    citation = _yaml(ROOT / "CITATION.cff")
    codemeta = _json(ROOT / "codemeta.json")
    assert citation["version"] == codemeta["version"] == version
    assert not {"date-released", "doi", "identifiers"} & citation.keys()
    assert not {"dateCreated", "datePublished", "doi"} & codemeta.keys()
    assert citation["license"] == _toml("pyproject.toml")["project"]["license"] == "MIT"
    assert "MIT License" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert codemeta["license"] == "https://spdx.org/licenses/MIT"
    assert codemeta["codeRepository"] == citation["repository-code"]
    assert [(x["version"], x["doi"]) for x in citation["references"]] == [("0.1.0", RECORD)]
    for cfg in (_yaml(ROOT / "docs/manuscript/config.yaml"), yaml.safe_load(DEFAULT_CONFIG)):
        assert cfg["paper"]["version"] == version
        assert cfg["paper"]["date"] == edition.isoformat()
        publication = cfg["publication"]
        assert publication["release_status"] == "unreleased"
        assert publication["intended_version"] == version
        assert publication["last_published_version"] == "0.1.0"
        assert not {"doi", "version_doi", "version_record", "date_released"} & publication.keys()


def test_release_config_and_pre_calver_metadata_remain_reproducible() -> None:
    history = _json(ARCHIVE / "sources.json")
    assert history["tag_commit"] == "9bdbdff9c9efadd60af00753dda75ef128f9dedb"
    tagged = ARCHIVE / "tagged-config.yaml"
    assert sha256(tagged.read_bytes()).hexdigest() == history["tagged_sha256"]
    previous = ARCHIVE / "pre-calver"
    assert set(history["pre_calver_files"]) == {
        "CITATION.cff",
        "codemeta.json",
        "config.yaml",
        "hydrated-config.yaml",
        "render_manifest.json",
    }
    for name, source in history["pre_calver_files"].items():
        assert sha256((previous / name).read_bytes()).hexdigest() == source["sha256"]
    for cfg in (_yaml(tagged), _yaml(previous / "config.yaml")):
        assert cfg["paper"]["version"] == "0.1.0"
        assert cfg["paper"]["date"] == "2026-06-25"
        assert cfg["publication"]["doi"] == CONCEPT
        assert cfg["publication"]["version_doi"] == RECORD
        assert cfg["publication"]["version_record"] == "https://zenodo.org/records/21083780"
    assert _yaml(previous / "CITATION.cff")["version"] == "0.1.0"
    assert _json(previous / "codemeta.json")["version"] == "0.1.0"
    before = _json(previous / "render_manifest.json")["files"]
    assert (
        before["output/manuscript/config.yaml"]
        == sha256((previous / "hydrated-config.yaml").read_bytes()).hexdigest()
    )
    assert (
        previous / "hydrated-config.yaml"
    ).read_bytes() == b"# Generated manuscript ordering\n" + (previous / "config.yaml").read_bytes()


def test_generated_configuration_matches_the_development_source() -> None:
    source = (ROOT / "docs/manuscript/config.yaml").read_bytes()
    hydrated = b"# Generated manuscript ordering\n" + source
    assert hydrated == (ROOT / "output/manuscript/config.yaml").read_bytes()
    current = _json(ROOT / "output/data/render_manifest.json")["files"]
    assert current["output/manuscript/config.yaml"] == sha256(hydrated).hexdigest()
