"""Carga y validación del dataset de actas.

Valida el esquema antes de analizar para fallar con un mensaje claro
(y no con un KeyError en mitad del pipeline).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config as C


class DatasetError(ValueError):
    """El dataset no cumple el esquema esperado."""


def validate(df: pd.DataFrame, require_labels: bool = False) -> pd.DataFrame:
    required = list(C.REQUIRED_COLS) + (list(C.LABEL_COLS) if require_labels else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DatasetError(f"Faltan columnas obligatorias: {missing}")
    if df.empty:
        raise DatasetError("El dataset está vacío")
    if df["mesa_id"].duplicated().any():
        dup = df.loc[df["mesa_id"].duplicated(), "mesa_id"].head(3).tolist()
        raise DatasetError(f"Hay mesa_id duplicados, por ejemplo: {dup}")

    numeric = ["inscritos", *C.COUNT_COLS, "total_votos"]
    bad = [c for c in numeric if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise DatasetError(f"Columnas que deberían ser numéricas: {bad}")
    if df[numeric].isna().any().any():
        cols = df[numeric].columns[df[numeric].isna().any()].tolist()
        raise DatasetError(f"Valores faltantes en: {cols}")
    if (df[numeric] < 0).any().any():
        raise DatasetError("Hay conteos de votos o inscritos negativos")
    if (df["inscritos"] == 0).any():
        raise DatasetError("Hay mesas con 0 inscritos (no se puede calcular la participación)")
    return df


def load_dataset(path: Path | str, require_labels: bool = False) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DatasetError(
            f"No existe {path}. Genérelo con: python -m electoral_anomalies.generate_data"
        )
    return validate(pd.read_csv(path), require_labels=require_labels)


def split_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa las actas (entrada de los detectores) de las etiquetas (solo para evaluar)."""
    labels = df[[c for c in C.LABEL_COLS if c in df.columns]].copy()
    return df.drop(columns=labels.columns), labels
