"""Evaluación de los detectores contra el ground truth simulado."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config as C
from .generate_data import BASTIONES

DETECTORS = {
    "alerta_reglas": "Técnica 1: Reglas",
    "alerta_if": "Técnica 2: Isolation Forest",
    "alerta_final": "Combinado (Reglas OR IF)",
}


def binary_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        "tasa_falsos_positivos": round(fp / (fp + tn), 4) if fp + tn else 0.0,
        "alertas": tp + fp,
    }


def evaluate(res: pd.DataFrame) -> dict:
    y = res["anomalia"]
    out: dict = {"global": {}, "recall_por_tipo": {}, "isolation_forest": {}}
    for col, name in DETECTORS.items():
        out["global"][name] = binary_metrics(y, res[col])
    for col, name in DETECTORS.items():
        out["recall_por_tipo"][name] = (
            res[res["anomalia"] == 1].groupby("tipo_anomalia")[col].mean().round(4).to_dict()
        )
    out["isolation_forest"] = {
        "roc_auc": round(float(roc_auc_score(y, res["puntaje_if"])), 4),
        "average_precision": round(float(average_precision_score(y, res["puntaje_if"])), 4),
    }
    # falsos positivos en bastiones legítimos (mesas normales con apoyo local muy alto)
    bast = res[res["municipio"].isin(BASTIONES) & (res["anomalia"] == 0)]
    out["bastiones_legitimos"] = {
        "mesas": int(len(bast)),
        "falsos_positivos_reglas": int(bast["alerta_reglas"].sum()),
        "falsos_positivos_if": int(bast["alerta_if"].sum()),
    }
    out["dataset"] = {
        "mesas": int(len(res)),
        "municipios": int(res["municipio"].nunique()),
        "anomalas": int(y.sum()),
        "tasa_anomalia": round(float(y.mean()), 4),
        "por_tipo": res["tipo_anomalia"].value_counts().to_dict(),
    }
    return out


def last_digit_test(res: pd.DataFrame, mask: pd.Series) -> dict:
    """Prueba chi² de uniformidad del último dígito en conteos de candidatos >= 10."""
    vals = res.loc[mask, C.CANDIDATES].values.ravel()
    vals = vals[vals >= 10]
    obs = np.bincount(vals % 10, minlength=10)
    chi2, p = stats.chisquare(obs)
    # tamaño del efecto (V de Cramér): con n grande hasta desviaciones mínimas dan p muy bajo
    v = float(np.sqrt(chi2 / (len(vals) * 9)))
    return {"n": int(len(vals)), "chi2": round(float(chi2), 2), "p_valor": float(p),
            "v_cramer": round(v, 4), "frecuencias": obs.tolist()}


def municipal_ranking(res: pd.DataFrame) -> pd.DataFrame:
    """Agrega alertas por municipio y prueba si la tasa es mayor a la nacional (binomial)."""
    p0 = res["alerta_final"].mean()
    g = res.groupby(["departamento", "municipio"]).agg(
        mesas=("mesa_id", "count"),
        alertas=("alerta_final", "sum"),
        prioridad_alta=("prioridad", lambda s: int((s == "ALTA").sum())),
        anomalias_reales=("anomalia", "sum"),
    ).reset_index()
    g["tasa_alertas"] = (g["alertas"] / g["mesas"]).round(4)
    g["p_valor_binomial"] = [
        stats.binomtest(int(a), int(n), p0, alternative="greater").pvalue
        for a, n in zip(g["alertas"], g["mesas"])
    ]
    # corrección de Bonferroni por múltiples comparaciones
    g["significativo"] = g["p_valor_binomial"] < 0.05 / len(g)
    return g.sort_values(["significativo", "tasa_alertas"], ascending=False).reset_index(drop=True)
