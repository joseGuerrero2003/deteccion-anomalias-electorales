"""Técnica 2: Isolation Forest (detección no supervisada).

Isolation Forest aísla observaciones con particiones aleatorias: los
puntos raros quedan aislados en pocos cortes (ramas cortas). No usa las
etiquetas: aprende qué es "normal" de la propia distribución de mesas.
Las etiquetas solo se usan después, para evaluar.
"""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from . import config as C
from .features import IF_FEATURES


def fit_isolation_forest(feat: pd.DataFrame, contamination: float = C.IF_CONTAMINATION,
                         seed: int = C.SEED_MODEL, features: list[str] | None = None) -> pd.DataFrame:
    """Ajusta y puntúa en el mismo conjunto de mesas (uso típico en auditoría).

    Es no supervisado: `feat` no contiene etiquetas y el modelo no las ve.
    """
    cols = features or IF_FEATURES
    X = RobustScaler().fit_transform(feat[cols].values)
    model = IsolationForest(
        n_estimators=C.IF_N_ESTIMATORS,
        contamination=contamination,
        random_state=seed,
    )
    model.fit(X)
    out = pd.DataFrame(index=feat.index)
    # score_samples: más bajo = más anómalo. Se invierte para que mayor = más raro.
    out["puntaje_if"] = -model.score_samples(X)
    out["alerta_if"] = (model.predict(X) == -1).astype(int)
    out.attrs["umbral_if"] = float(-model.offset_)
    return out
