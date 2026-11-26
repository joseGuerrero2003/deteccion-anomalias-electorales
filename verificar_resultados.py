"""Verificación independiente de los resultados publicados.

Recalcula las métricas principales usando SOLO pandas sobre los archivos
de salida (alertas_mesas.csv, ranking_municipios.csv) y los datos crudos
(mesas_evaluacion.csv), sin reutilizar el código de evaluación del
paquete, y las compara con outputs/metricas.json.

Uso:  python verificar_resultados.py      (después de ejecutar el pipeline)
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
raw = pd.read_csv(ROOT / "data" / "mesas_evaluacion.csv")
alerts = pd.read_csv(ROOT / "outputs" / "alertas_mesas.csv")
ranking = pd.read_csv(ROOT / "outputs" / "ranking_municipios.csv")
m = json.loads((ROOT / "outputs" / "metricas.json").read_text(encoding="utf-8"))

checks = []


def check(name, expected, got, tol=1e-3):
    ok = abs(float(expected) - float(got)) <= tol
    checks.append(ok)
    print(f"  [{'OK' if ok else 'FALLA'}] {name}: metricas.json={expected} | recalculado={got}")


truth = raw.set_index("mesa_id")["anomalia"]
n_pos, n_neg = int(truth.sum()), int((truth == 0).sum())
print(f"Dataset: {len(raw)} mesas, {n_pos} anómalas")
check("mesas", m["dataset"]["mesas"], len(raw), 0)
check("anómalas", m["dataset"]["anomalas"], n_pos, 0)

# 1) Recalcular reglas R1 y R2 directamente desde las actas crudas
counts = ["cand_aurora", "cand_boreal", "cand_cenit", "cand_delta", "votos_blanco", "votos_nulos", "no_marcados"]
r1 = set(raw.loc[raw.total_votos > raw.inscritos, "mesa_id"])
r2 = set(raw.loc[raw.total_votos != raw[counts].sum(axis=1), "mesa_id"])
flag_r1 = set(alerts.loc[alerts.reglas_activadas.fillna("").str.contains("R1"), "mesa_id"])
flag_r2 = set(alerts.loc[alerts.reglas_activadas.fillna("").str.contains("R2"), "mesa_id"])
check("R1 recalculada == R1 reportada", 1, int(r1 == flag_r1), 0)
check("R2 recalculada == R2 reportada", 1, int(r2 == flag_r2), 0)

# 2) Precisión / recall / F1 de cada técnica a partir del CSV de alertas
for col, name in [("alerta_reglas", "Técnica 1: Reglas"), ("alerta_if", "Técnica 2: Isolation Forest"),
                  (None, "Combinado (Reglas OR IF)")]:
    flagged = set(alerts["mesa_id"]) if col is None else set(alerts.loc[alerts[col] == 1, "mesa_id"])
    tp = int(truth.loc[list(flagged)].sum())
    fp = len(flagged) - tp
    prec, rec = tp / len(flagged), tp / n_pos
    f1 = 2 * prec * rec / (prec + rec)
    g = m["global"][name]
    print(f" {name}")
    check("  TP", g["TP"], tp, 0)
    check("  FP", g["FP"], fp, 0)
    check("  precisión", g["precision"], round(prec, 4))
    check("  recall", g["recall"], round(rec, 4))
    check("  F1", g["f1"], round(f1, 4))
    check("  tasa FP", g["tasa_falsos_positivos"], round(fp / n_neg, 4))

# 3) Recall por tipo (combinado)
print(" Recall por tipo (combinado)")
flagged = set(alerts["mesa_id"])
for t, v in m["recall_por_tipo"]["Combinado (Reglas OR IF)"].items():
    ids = raw.loc[raw.tipo_anomalia == t, "mesa_id"]
    check(f"  {t}", v, round(ids.isin(flagged).mean(), 4))

# 4) Precisión de prioridad ALTA
alta = alerts[alerts.prioridad == "ALTA"]
check("precisión prioridad ALTA", m["precision_prioridad_alta"], round(truth.loc[alta.mesa_id].mean(), 4))

# 5) Ranking municipal: alertas por municipio
print(" Ranking municipal")
cnt = alerts.groupby("municipio").size()
diff = sum(int(cnt.get(r.municipio, 0) != r.alertas) for r in ranking.itertuples())
check("municipios con conteo de alertas discrepante", 0, diff, 0)
check("municipios significativos", len(m["municipios_significativos"]), int(ranking.significativo.sum()), 0)

ok = all(checks)
print(f"\nRESULTADO: {sum(checks)}/{len(checks)} verificaciones correctas -> {'VALIDADO' if ok else 'HAY DISCREPANCIAS'}")
sys.exit(0 if ok else 1)
