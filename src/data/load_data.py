"""Pemuat dataset kanonik proyek berdasarkan kunci dari src.data.DATASETS."""

from pathlib import Path

import pandas as pd

from src.data import DATASETS


def dataset_path(key: str) -> Path:
    """Kembalikan path absolut untuk kunci dataset yang dikenal."""
    if key not in DATASETS:
        raise KeyError(f"Dataset '{key}' tidak dikenal. Tersedia: {sorted(DATASETS)}")
    return DATASETS[key]


def load_dataset(key: str, **kwargs) -> pd.DataFrame:
    """Baca dataset kanonik sebagai DataFrame."""
    return pd.read_csv(dataset_path(key), **kwargs)


def available_datasets() -> dict[str, Path]:
    """Kembalikan pemetaan kunci dataset yang berkasnya tersedia."""
    return {key: path for key, path in DATASETS.items() if path.is_file()}


def missing_datasets() -> dict[str, Path]:
    """Kembalikan pemetaan kunci dataset yang berkasnya belum tersedia."""
    return {key: path for key, path in DATASETS.items() if not path.is_file()}
