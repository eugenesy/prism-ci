"""Generic repository metadata and packaging hygiene checks."""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".cff", ".json", ".txt"}
FORBIDDEN_SUFFIXES = {".npz", ".npy", ".pkl", ".wav", ".mp4", ".mov", ".mkv"}


def _iter_repo_files() -> list[Path]:
    files = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(REPO_ROOT).parts
        if any(part.startswith(".") and part not in (".github", ".gitignore", ".zenodo.json") for part in rel_parts):
            continue
        if "__pycache__" in rel_parts or any(part.endswith(".egg-info") for part in rel_parts):
            continue
        files.append(p)
    return sorted(files)


def test_citation_and_zenodo_sync() -> None:
    cff = yaml.safe_load((REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    zen = json.loads((REPO_ROOT / ".zenodo.json").read_text(encoding="utf-8"))

    assert "version" not in zen, "Omit 'version' from .zenodo.json so Zenodo reads the Git tag."
    assert "grants" not in zen, "Omit 'grants' from .zenodo.json (non-OpenAIRE IDs rejected)."
    assert len(cff["authors"]) == 15
    assert len(zen["creators"]) == 15
    assert cff["repository-code"] == cff["url"] == "https://github.com/eugenesy/prism-ci"
    assert cff["license"] == zen["license"] == "MIT"

    cff_names = [f"{a['family-names']}, {a['given-names']}" for a in cff["authors"]]
    zen_names = [c["name"] for c in zen["creators"]]
    assert cff_names == zen_names

    if "preferred-citation" in cff:
        pref_names = [f"{a['family-names']}, {a['given-names']}" for a in cff["preferred-citation"]["authors"]]
        assert pref_names == cff_names


def test_release_assets_present() -> None:
    arch = REPO_ROOT / "assets" / "architecture.png"
    supp = REPO_ROOT / "docs" / "Supplement_PRISM_CI_extended.pdf"
    assert arch.is_file() and arch.stat().st_size > 10_000
    assert supp.is_file() and supp.stat().st_size > 10_000


def test_no_binary_data_or_workstation_paths() -> None:
    path_pat = re.compile(r"(/home/|/Users/|/data\d+/)")
    mail_pat = re.compile(r"[\w.+-]+@gmail\.com", re.IGNORECASE)
    stub_pat = re.compile(r"\b(TODO|FIXME|XXX)\b")

    for p in _iter_repo_files():
        assert p.suffix.lower() not in FORBIDDEN_SUFFIXES, f"Forbidden binary artifact: {p.relative_to(REPO_ROOT)}"
        if p.name == "test_hygiene.py":
            continue
        if p.suffix.lower() in TEXT_SUFFIXES or p.name in ("LICENSE", ".gitignore"):
            text = p.read_text(encoding="utf-8")
            rel = p.relative_to(REPO_ROOT)
            assert not path_pat.search(text), f"Workstation path found in {rel}"
            assert not mail_pat.search(text), f"Personal email address found in {rel}"
            assert not stub_pat.search(text), f"Unresolved stub marker found in {rel}"
