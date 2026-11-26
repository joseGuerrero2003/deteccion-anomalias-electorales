"""Pipeline completo: datos -> features -> 2 técnicas -> evaluación -> figuras.

Uso:
    python -m electoral_anomalies.pipeline            # usa data/mesas_simuladas.csv
    python -m electoral_anomalies.pipeline --regenerar  # vuelve a simular el dataset
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from . import config as C
from .evaluate import DETECTORS, evaluate, last_digit_test, municipal_ranking
from .features import build_features
from .generate_data import generate
from .isolation import fit_isolation_forest
from .rules import apply_rules
from .visualize import TYPE_LABEL, make_all


def priority(row: pd.Series) -> str:
    """ALTA: regla grave (R1/R2) o ambas técnicas coinciden. MEDIA: una sola técnica."""
    if row["puntaje_reglas"] >= 3 or (row["alerta_reglas"] and row["alerta_if"]):
        return "ALTA"
    if row["alerta_final"]:
        return "MEDIA"
    return "-"


def run(regenerar: bool = False, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    if regenerar or not C.DATASET_PATH.exists():
        C.DATA_DIR.mkdir(parents=True, exist_ok=True)
        generate().to_csv(C.DATASET_PATH, index=False)
    df = pd.read_csv(C.DATASET_PATH)

    feat = build_features(df)
    rules = apply_rules(feat)
    iso = fit_isolation_forest(feat)
    res = pd.concat([feat, rules, iso], axis=1)
    res["alerta_final"] = (res["alerta_reglas"] | res["alerta_if"]).astype(int)
    res["prioridad"] = res.apply(priority, axis=1)

    metrics = evaluate(res)
    metrics["isolation_forest"]["umbral"] = round(iso.attrs["umbral_if"], 4)
    metrics["prueba_ultimo_digito"] = {
        "normales": last_digit_test(res, res.tipo_anomalia == "normal"),
        "cifras_fabricadas": last_digit_test(res, res.tipo_anomalia == "cifras_fabricadas"),
    }
    metrics["prioridad"] = res.loc[res.alerta_final == 1, "prioridad"].value_counts().to_dict()
    metrics["precision_prioridad_alta"] = round(
        float(res.loc[res.prioridad == "ALTA", "anomalia"].mean()), 4)

    ranking = municipal_ranking(res)
    metrics["municipios_significativos"] = ranking.loc[ranking.significativo, "municipio"].tolist()

    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = (["mesa_id", "departamento", "municipio", "puesto", "mesa", "inscritos", "total_votos",
             "participacion", "share_cand_aurora", "reglas_activadas", "puntaje_reglas",
             "puntaje_if", "alerta_reglas", "alerta_if", "prioridad", "tipo_anomalia"])
    # la etiqueta real solo existe porque los datos son simulados: se usa para evaluar, no para detectar
    (res.loc[res.alerta_final == 1, cols]
        .sort_values(["prioridad", "puntaje_reglas", "puntaje_if"], ascending=[True, False, False])
        .rename(columns={"tipo_anomalia": "etiqueta_real_simulada"})
        .round(4).to_csv(C.ALERTS_PATH, index=False))
    ranking.to_csv(C.MUNICIPAL_PATH, index=False, float_format="%.4g")
    with open(C.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    figs = make_all(res, iso.attrs["umbral_if"])

    if verbose:
        _print_report(metrics, ranking, figs)
    return res, metrics


def _print_report(m: dict, ranking: pd.DataFrame, figs: list[str]) -> None:
    d = m["dataset"]
    line = "=" * 72
    print(line)
    print(" DETECCIÓN DE ANOMALÍAS ELECTORALES — DATOS 100% SIMULADOS")
    print(line)
    print(f" Mesas: {d['mesas']:,} | Municipios: {d['municipios']} | "
          f"Anomalías inyectadas: {d['anomalas']} ({d['tasa_anomalia']:.1%})")
    print("-" * 72)
    print(f" {'Técnica':<30}{'Alertas':>8}{'Precisión':>11}{'Recall':>9}{'F1':>8}{'FPR':>7}")
    for name, g in m["global"].items():
        print(f" {name:<30}{g['alertas']:>8}{g['precision']:>11.1%}{g['recall']:>9.1%}"
              f"{g['f1']:>8.2f}{g['tasa_falsos_positivos']:>7.1%}")
    print("-" * 72)
    print(" Recall por tipo de anomalía:")
    names = list(m["recall_por_tipo"])
    print(f"   {'Tipo':<26}" + "".join(f"{s:>14}" for s in ["Reglas", "IF", "Combinado"]))
    for t in TYPE_LABEL:
        print(f"   {TYPE_LABEL[t]:<26}" + "".join(f"{m['recall_por_tipo'][n].get(t, 0):>14.0%}" for n in names))
    print("-" * 72)
    print(f" Isolation Forest  ROC-AUC={m['isolation_forest']['roc_auc']:.3f}  "
          f"AP={m['isolation_forest']['average_precision']:.3f}")
    print(f" Prioridad ALTA: {m['prioridad'].get('ALTA', 0)} mesas "
          f"(precisión {m['precision_prioridad_alta']:.1%}) | MEDIA: {m['prioridad'].get('MEDIA', 0)}")
    b = m["bastiones_legitimos"]
    print(f" Bastiones legítimos ({b['mesas']} mesas): FP reglas={b['falsos_positivos_reglas']}, "
          f"FP IF={b['falsos_positivos_if']}")
    print(" Municipios con tasa de alertas significativamente alta (binomial + Bonferroni):")
    for _, r in ranking[ranking.significativo].iterrows():
        print(f"   - {r.municipio} ({r.departamento}): {r.alertas}/{r.mesas} mesas "
              f"({r.tasa_alertas:.0%}), p={r.p_valor_binomial:.1e}")
    print("-" * 72)
    print(f" Salidas: {C.ALERTS_PATH.name}, {C.MUNICIPAL_PATH.name}, {C.METRICS_PATH.name}")
    print(f" Figuras: {len(figs)} en outputs/figures/")
    print(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regenerar", action="store_true", help="volver a simular el dataset")
    args = ap.parse_args()
    run(regenerar=args.regenerar)


if __name__ == "__main__":
    main()
