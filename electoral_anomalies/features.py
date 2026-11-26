"""Ingeniería de variables por mesa.

La idea clave: una mesa no es sospechosa por sus valores absolutos sino
por cuánto se aparta de su CONTEXTO (las demás mesas de su municipio).
Por eso se calculan z-scores robustos (mediana y MAD) por municipio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def robust_z(x: pd.Series, group: pd.Series) -> pd.Series:
    """z-score robusto dentro de cada grupo: (x - mediana) / (1.4826 * MAD)."""
    med = x.groupby(group).transform("median")
    mad = (x - med).abs().groupby(group).transform("median") * 1.4826
    # piso para evitar divisiones por ~0 en grupos muy homogéneos
    mad = mad.clip(lower=max(float(mad[mad > 0].median()) * 0.25, 1e-3))
    return (x - med) / mad


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["suma_componentes"] = out[C.COUNT_COLS].sum(axis=1)
    out["diferencia_acta"] = out["total_votos"] - out["suma_componentes"]
    out["participacion"] = out["total_votos"] / out["inscritos"]

    base = out["suma_componentes"].clip(lower=1)
    for c in C.CANDIDATES:
        out[f"share_{c}"] = out[c] / base
    share_cols = [f"share_{c}" for c in C.CANDIDATES]
    out["share_max"] = out[share_cols].max(axis=1)
    out["pct_blanco"] = out["votos_blanco"] / base
    out["pct_nulos"] = out["votos_nulos"] / base

    out["n_redondos"] = sum((out[c] % 10 == 0).astype(int) for c in C.CANDIDATES)

    muni = out["municipio"]
    out["z_participacion"] = robust_z(out["participacion"], muni)
    for c in C.CANDIDATES:
        out[f"z_share_{c}"] = robust_z(out[f"share_{c}"], muni)
    out["z_pct_nulos"] = robust_z(out["pct_nulos"], muni)

    zc = [f"z_share_{c}" for c in C.CANDIDATES]
    # cuánto se separa la mesa de su municipio en el reparto de votos:
    # una transferencia sube a un candidato y baja a otro a la vez
    out["z_spread"] = out[zc].max(axis=1) - out[zc].min(axis=1)
    out["z_max_abs"] = out[zc].abs().max(axis=1)
    return out


# Conjuntos de variables candidatos para el Isolation Forest. Se comparan
# SOLO sobre el dataset de desarrollo (seleccion_modelo.py); el elegido se
# congela en config.IF_FEATURE_SET. No incluyen las reglas aritméticas
# (diferencia_acta), que son deterministas y pertenecen a la Técnica 1.
ZC = [f"z_share_{c}" for c in C.CANDIDATES]
FEATURE_SETS = {
    # punto de partida: valores absolutos + desviaciones por candidato
    "inicial": ["participacion", "z_participacion", "share_max", *ZC, "pct_blanco", "pct_nulos", "n_redondos"],
    # igual pero sin el apoyo absoluto al ganador (no castigar bastiones)
    "sin_absolutos": ["participacion", "z_participacion", *ZC, "pct_blanco", "pct_nulos", "n_redondos"],
    # resumen contextual: desviaciones frente al municipio condensadas
    "contextual": ["participacion", "z_participacion", "z_spread", "z_max_abs", "n_redondos", "z_pct_nulos"],
    # versión mínima
    "minimo": ["participacion", "z_participacion", "z_spread", "n_redondos"],
    "minimo_nulos": ["participacion", "z_participacion", "z_spread", "n_redondos", "pct_nulos"],
}

IF_FEATURES = FEATURE_SETS[C.IF_FEATURE_SET]
