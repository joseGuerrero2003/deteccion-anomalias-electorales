"""Selección de la configuración del Isolation Forest usando SOLO el dataset de desarrollo.

Criterio definido de antemano: maximizar el F1 del Isolation Forest por sí
solo; en caso de empate, el conjunto con menos variables. El ganador se
congela en config.py (IF_FEATURE_SET, IF_CONTAMINATION) y el dataset de
evaluación no participa en ningún momento.

Uso:
    python -m electoral_anomalies.seleccion_modelo
"""
from __future__ import annotations

import json

from . import config as C
from .data_io import load_dataset, split_labels
from .evaluate import binary_metrics
from .features import FEATURE_SETS, build_features
from .isolation import fit_isolation_forest

CONTAMINATIONS = [0.04, 0.05, 0.06]


def run_selection(verbose: bool = True) -> dict:
    df = load_dataset(C.DEV_PATH, require_labels=True)
    actas, labels = split_labels(df)
    feat = build_features(actas)

    rows = []
    for name, cols in FEATURE_SETS.items():
        for cont in CONTAMINATIONS:
            iso = fit_isolation_forest(feat, contamination=cont, features=cols)
            m = binary_metrics(labels["anomalia"], iso["alerta_if"])
            rows.append({"conjunto": name, "n_variables": len(cols), "contaminacion": cont,
                         "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                         "TP": m["TP"], "FP": m["FP"]})
    rows.sort(key=lambda r: (-r["f1"], r["n_variables"]))
    best = rows[0]
    out = {
        "dataset": C.DEV_PATH.name,
        "semilla": C.SEED_DEV,
        "criterio": "max F1 del Isolation Forest; desempate: menos variables",
        "ganador": {"conjunto": best["conjunto"], "contaminacion": best["contaminacion"]},
        "config_congelada": {"conjunto": C.IF_FEATURE_SET, "contaminacion": C.IF_CONTAMINATION},
        "resultados": rows,
    }
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    C.SELECTION_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    if verbose:
        print(f"Selección sobre {C.DEV_PATH.name} (semilla {C.SEED_DEV}) - criterio: {out['criterio']}")
        print(f"{'conjunto':<15}{'vars':>5}{'cont.':>7}{'prec.':>8}{'recall':>8}{'F1':>7}{'TP':>5}{'FP':>5}")
        for r in rows:
            print(f"{r['conjunto']:<15}{r['n_variables']:>5}{r['contaminacion']:>7.2f}{r['precision']:>8.3f}"
                  f"{r['recall']:>8.3f}{r['f1']:>7.3f}{r['TP']:>5}{r['FP']:>5}")
        ok = out["ganador"] == out["config_congelada"]
        print(f"\nGanador: {out['ganador']} | Congelado en config.py: {out['config_congelada']} -> "
              f"{'COINCIDEN' if ok else 'NO COINCIDEN: actualice config.py'}")
    return out


if __name__ == "__main__":
    run_selection()
