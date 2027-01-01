"""Utilitas validasi struktur proyek, notebook, checksum, dan keamanan berkas."""

import hashlib
import json
import re
from pathlib import Path

from src.data import DATASETS
from src.utils.paths import NOTEBOOKS_DIR, PROJECT_ROOT

SENSITIVE_PATTERNS = {
    "oauth_code": re.compile(r"4/0[A-Za-z0-9_\-]{20,}"),
    "authorization_url": re.compile(r"accounts\.google\.com/o/oauth2/auth|request_id=|oauth2redirect"),
    "token_saved_message": re.compile(r"Successfully saved authorization token", re.IGNORECASE),
    "hardcoded_project_id": re.compile(r"\b29809100671\b"),
    "private_key": re.compile(r"-----BEGIN (RSA |EC )?PRIVATE KEY-----"),
}
STALE_ROOT_CSV = re.compile(
    r"(?:(?:to_csv|read_csv)\(\s*|folder\s*=\s*)(?:['\"])(?:hasil_gee/)?(?:data_sawah_lombok|titik_sawah_mentah|s1_vh_vv_lombok_tengah|fitur_bulanan_2021_2025_revisi|fitur_musiman_titik_2021_2025|hasil_gee)[\w\-/]*\.csv"
)


def file_sha256(path: Path) -> str:
    """Hitung SHA256 dari sebuah berkas."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_csv_checksums(before: dict[str, str]) -> dict:
    """Bandingkan checksum CSV kanonik di data/ dengan baseline sebelum pemindahan."""
    data_dir = PROJECT_ROOT / "data"
    current = {
        str(p.relative_to(PROJECT_ROOT)): file_sha256(p)
        for p in sorted(data_dir.rglob("*.csv"))
    }
    return {
        "before": len(before),
        "after": len(current),
        "multiset_identical": sorted(before.values()) == sorted(current.values()),
        "current": current,
    }


def validate_notebooks(directory: Path = NOTEBOOKS_DIR) -> dict:
    """Periksa JSON notebook, sel kosong, dan referensi path root yang usang."""
    results = []
    for path in sorted(directory.glob("*.ipynb")):
        nb = json.loads(path.read_text(encoding="utf-8"))
        sources = [
            "".join(cell.get("source", []))
            for cell in nb.get("cells", [])
            if cell.get("cell_type") == "code"
        ]
        stale = [line for src in sources for line in src.splitlines() if STALE_ROOT_CSV.search(line)]
        results.append(
            {
                "file": path.name,
                "nbformat": nb.get("nbformat"),
                "n_cells": len(nb.get("cells", [])),
                "n_code_cells": len(sources),
                "n_empty_code_cells": sum(1 for s in sources if not s.strip()),
                "stale_path_lines": stale,
            }
        )
    return {"n_notebooks": len(results), "notebooks": results}


def scan_sensitive_info(root: Path = PROJECT_ROOT) -> list[dict]:
    """Pindai berkas teks proyek terhadap pola kredensial yang diketahui."""
    allowed = {".py", ".md", ".txt", ".json", ".ipynb", ".env", ".example"}
    hits = []
    scanner_path = Path(__file__).resolve()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or ".git" in path.parts or path.suffix not in allowed:
            continue
        if path.resolve() == scanner_path:
            continue
        if path.name == ".env":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for name, pattern in SENSITIVE_PATTERNS.items():
            matches = pattern.findall(text)
            if matches:
                hits.append(
                    {
                        "file": str(path.relative_to(root)),
                        "pattern": name,
                        "count": len(matches),
                    }
                )
    return hits


def audit_project(root: Path = PROJECT_ROOT) -> dict:
    """Ringkas status dataset, notebook, direktori, dan temuan sensitif."""
    directories = [
        "data/raw",
        "data/interim",
        "data/interim/hasil_gee",
        "data/processed",
        "notebooks",
        "src/data",
        "src/preprocessing",
        "src/features",
        "src/labeling",
        "src/utils",
        "outputs/figures",
        "outputs/tables",
        "outputs/maps",
        "docs",
    ]
    return {
        "project_root": str(root),
        "datasets_expected": len(DATASETS),
        "datasets_present": sum(1 for p in DATASETS.values() if p.is_file()),
        "directories_present": {d: (root / d).is_dir() for d in directories},
        "notebooks": validate_notebooks(root / "notebooks"),
        "sensitive_hits": scan_sensitive_info(root),
    }
