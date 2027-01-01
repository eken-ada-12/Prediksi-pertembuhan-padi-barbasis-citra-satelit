"""Path kanonik proyek Prediksi Pertumbuhan Padi di Lombok Tengah.

Modul ini menyediakan lokasi absolut berbasis lokasi berkas agar notebook dan
modul lain tidak bergantung pada direktori kerja atau path komputer tertentu.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
GEE_RESULTS_DIR = INTERIM_DIR / "hasil_gee"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SRC_DIR = PROJECT_ROOT / "src"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MAPS_DIR = OUTPUTS_DIR / "maps"
DOCS_DIR = PROJECT_ROOT / "docs"

ALL_DIRECTORIES = (
    DATA_DIR,
    RAW_DIR,
    INTERIM_DIR,
    PROCESSED_DIR,
    GEE_RESULTS_DIR,
    NOTEBOOKS_DIR,
    SRC_DIR,
    OUTPUTS_DIR,
    TABLES_DIR,
    FIGURES_DIR,
    MAPS_DIR,
    DOCS_DIR,
)


def ensure_directories() -> None:
    """Buat seluruh direktori standar proyek bila belum ada."""
    for directory in ALL_DIRECTORIES:
        directory.mkdir(parents=True, exist_ok=True)
