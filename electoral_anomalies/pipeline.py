"""Pipeline completo: datos -> detección (sin etiquetas) -> evaluación -> figuras.

Protocolo (ver config.py):
  1. Las actas se cargan y validan.
  2. Las etiquetas simuladas se SEPARAN antes de detectar: los detectores
     nunca las reciben (ver `detect`).
  3. Las etiquetas solo se usan después para calcular métricas.
  4. Los resultados se reportan sobre el dataset de EVALUACIÓN, que no se
     usó para ajustar nada; la robustez se mide en 10 semillas adicionales.

Uso:
    python -m electoral_anomalies.pipeline                  # evaluación + robustez
    python -m electoral_anomalies.pipeline --regenerar      # re-simula los datasets
    python -m electoral_anomalies.pipeline --sin-robustez   # más rápido (demo)
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from . import config as C
from .data_io import DatasetError, load_dataset, split_labels
from .evaluate import DETECTORS, evaluate, last_digit_test, municipal_ranking
from .features import IF_FEATURES, build_features
from .generate_data import BASTIONES, HOTSPOTS, generate, write_datasets
from .isolation import fit_isolation_forest
from .rules import RULES, apply_rules
from .visualize import TYPE_LABEL, make_all


def priority(row: pd.Series) -> str:
    """ALTA: regla grave (R1/R2) o ambas técnicas coinciden. MEDIA: una sola técnica."""
    if row["puntaje_reglas"] >= 3 or (row["alerta_reglas"] and row["alerta_if"]):
        return "ALTA"
    if row["alerta_final"]:
        return "MEDIA"
    return "-"


def detect(actas: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Aplica las dos técnicas. Recibe SOLO actas: rechaza datos con etiquetas."""
    leaked = [c for c in C.LABEL_COLS if c in actas.columns]
    if leaked:
        raise ValueError(f"detect() no debe recibir etiquetas: {leaked}")
    feat = build_features(actas)
    rules = apply_rules(feat)
    iso = fit_isolation_forest(feat)
    res = pd.concat([feat, rules, iso], axis=1)
    res["alerta_final"] = (res["alerta_reglas"] | res["alerta_if"]).astype(int)
    res["prioridad"] = res.apply(priority, axis=1)
    return res, iso.attrs["umbral_if"]


def detect_and_label(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    actas, labels = split_labels(df)
    res, umbral = detect(actas)
    return pd.concat([res, labels], axis=1), umbral


def _municipal_hits(ranking: pd.DataFrame) -> dict:
    sig = set(ranking.loc[ranking.significativo, "municipio"])
    return {"focos_detectados": len(sig & set(HOTSPOTS)), "focos_totales": len(HOTSPOTS),
            "municipios_falsos": len(sig - set(HOTSPOTS))}


def _details(res: pd.DataFrame, ranking: pd.DataFrame) -> dict:
    """Cifras descriptivas que cita el informe (todas calculadas, ninguna escrita a mano)."""
    normal = res[res.anomalia == 0]
    dep_med = res.groupby("departamento")["participacion"].median()
    tr = res[res.tipo_anomalia == "transferencia_votos"]
    bast = normal["municipio"].isin(BASTIONES)
    rule_fp = normal.loc[normal.alerta_reglas == 1, list(RULES)].sum()
    pos = {m: int(i) + 1 for i, m in enumerate(ranking["municipio"])}
    return {
        "participacion_normal": {
            "mediana": round(float(normal.participacion.median()), 4),
            "p99": round(float(normal.participacion.quantile(0.99)), 4),
            "max": round(float(normal.participacion.max()), 4),
        },
        "mediana_participacion_departamental": {"min": round(float(dep_med.min()), 4),
                                                "max": round(float(dep_med.max()), 4)},
        "transferencias_z_spread_mediana": {
            "detectadas": round(float(tr.loc[tr.alerta_final == 1, "z_spread"].median()), 2),
            "no_detectadas": round(float(tr.loc[tr.alerta_final == 0, "z_spread"].median()), 2),
        },
        "tasa_alerta_if_normales": {
            "bastiones": round(float(normal.loc[bast, "alerta_if"].mean()), 4),
            "resto": round(float(normal.loc[~bast, "alerta_if"].mean()), 4),
        },
        "falsos_positivos_reglas_por_regla": {k: int(v) for k, v in rule_fp.items() if v > 0},
        "posicion_ranking_bastiones": {m: pos.get(m) for m in BASTIONES},
        "tasa_alertas_nacional": round(float(res.alerta_final.mean()), 4),
    }


def robustness(seeds: list[int], verbose: bool = True) -> dict:
    """Repite detección + evaluación con configuración congelada en datasets nuevos."""
    per_seed = []
    for s in seeds:
        res, _ = detect_and_label(generate(s))
        m = evaluate(res)
        rk = municipal_ranking(res)
        row = {"semilla": s}
        for col, name in DETECTORS.items():
            g = m["global"][name]
            for k in ["precision", "recall", "f1"]:
                row[f"{col}_{k}"] = g[k]
        for t, v in m["recall_por_tipo"]["Combinado (Reglas OR IF)"].items():
            row[f"recall_combinado_{t}"] = v
        row["precision_prioridad_alta"] = float(res.loc[res.prioridad == "ALTA", "anomalia"].mean())
        row.update(_municipal_hits(rk))
        per_seed.append(row)
        if verbose:
            print(f"   semilla {s}: F1 combinado={row['alerta_final_f1']:.3f}", flush=True)
    df = pd.DataFrame(per_seed)
    summary = {c: {"media": round(float(df[c].mean()), 4), "desv": round(float(df[c].std(ddof=1)), 4),
                   "min": round(float(df[c].min()), 4), "max": round(float(df[c].max()), 4)}
               for c in df.columns if c != "semilla"}
    return {"semillas": seeds, "resumen": summary, "por_semilla": per_seed}


def run(regenerar: bool = False, robustez: bool = True, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    if regenerar or not (C.DEV_PATH.exists() and C.TEST_PATH.exists()):
        write_datasets()
    df = load_dataset(C.TEST_PATH, require_labels=True)
    res, umbral = detect_and_label(df)

    metrics = {"protocolo": {
        "dataset_evaluacion": C.TEST_PATH.name, "semilla_evaluacion": C.SEED_TEST,
        "dataset_desarrollo": C.DEV_PATH.name, "semilla_desarrollo": C.SEED_DEV,
        "if_conjunto": C.IF_FEATURE_SET, "if_variables": IF_FEATURES,
        "if_contaminacion": C.IF_CONTAMINATION,
    }}
    metrics.update(evaluate(res))
    metrics["isolation_forest"]["umbral"] = round(umbral, 4)
    metrics["prueba_ultimo_digito"] = {
        "normales": last_digit_test(res, res.tipo_anomalia == "normal"),
        "cifras_fabricadas": last_digit_test(res, res.tipo_anomalia == "cifras_fabricadas"),
    }
    metrics["prioridad"] = res.loc[res.alerta_final == 1, "prioridad"].value_counts().to_dict()
    metrics["precision_prioridad_alta"] = round(
        float(res.loc[res.prioridad == "ALTA", "anomalia"].mean()), 4)

    ranking = municipal_ranking(res)
    metrics["municipios_significativos"] = ranking.loc[ranking.significativo, "municipio"].tolist()
    metrics["municipios_focos"] = _municipal_hits(ranking)
    metrics["detalles"] = _details(res, ranking)

    if robustez:
        if verbose:
            print(f"Robustez: evaluando {len(C.SEEDS_ROBUSTEZ)} datasets adicionales...")
        metrics["robustez"] = robustness(C.SEEDS_ROBUSTEZ, verbose=verbose)
    elif C.METRICS_PATH.exists():
        # conserva la robustez calculada previamente para no perderla en una corrida rápida
        prev = json.loads(C.METRICS_PATH.read_text(encoding="utf-8"))
        if "robustez" in prev:
            metrics["robustez"] = prev["robustez"]

    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["mesa_id", "departamento", "municipio", "puesto", "mesa", "inscritos", "total_votos",
            "participacion", "share_cand_aurora", "reglas_activadas", "puntaje_reglas",
            "puntaje_if", "alerta_reglas", "alerta_if", "prioridad", "tipo_anomalia"]
    # la etiqueta real solo existe porque los datos son simulados: se adjunta para auditar el resultado
    (res.loc[res.alerta_final == 1, cols]
        .sort_values(["prioridad", "puntaje_reglas", "puntaje_if"], ascending=[True, False, False])
        .rename(columns={"tipo_anomalia": "etiqueta_real_simulada"})
        .round(4).to_csv(C.ALERTS_PATH, index=False))
    ranking.to_csv(C.MUNICIPAL_PATH, index=False, float_format="%.4g")
    C.METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    figs = make_all(res, umbral)
    if verbose:
        _print_report(metrics, ranking, figs)
    return res, metrics


def _print_report(m: dict, ranking: pd.DataFrame, figs: list[str]) -> None:
    d, p = m["dataset"], m["protocolo"]
    line = "=" * 74
    print(line)
    print(" DETECCIÓN DE ANOMALÍAS ELECTORALES — DATOS 100% SIMULADOS")
    print(line)
    print(f" Dataset de evaluación: {p['dataset_evaluacion']} (semilla {p['semilla_evaluacion']}, "
          f"no usado para ajustar)")
    print(f" Mesas: {d['mesas']:,} | Municipios: {d['municipios']} | "
          f"Anomalías inyectadas: {d['anomalas']} ({d['tasa_anomalia']:.1%})")
    print(f" Isolation Forest: variables={p['if_variables']}, contaminación={p['if_contaminacion']}")
    print("-" * 74)
    print(f" {'Técnica':<30}{'Alertas':>8}{'Precisión':>11}{'Recall':>9}{'F1':>8}{'FPR':>7}")
    for name, g in m["global"].items():
        print(f" {name:<30}{g['alertas']:>8}{g['precision']:>11.1%}{g['recall']:>9.1%}"
              f"{g['f1']:>8.2f}{g['tasa_falsos_positivos']:>7.1%}")
    print("-" * 74)
    print(" Recall por tipo de anomalía:")
    names = list(m["recall_por_tipo"])
    print(f"   {'Tipo':<26}" + "".join(f"{s:>14}" for s in ["Reglas", "IF", "Combinado"]))
    for t in TYPE_LABEL:
        print(f"   {TYPE_LABEL[t]:<26}" + "".join(f"{m['recall_por_tipo'][n].get(t, 0):>14.0%}" for n in names))
    print("-" * 74)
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
    if "robustez" in m:
        s = m["robustez"]["resumen"]
        print("-" * 74)
        print(f" Robustez en {len(m['robustez']['semillas'])} datasets adicionales (media ± desv.):")
        for col, name in DETECTORS.items():
            print(f"   {name:<30} P={s[col + '_precision']['media']:.1%}±{s[col + '_precision']['desv']:.1%}"
                  f"  R={s[col + '_recall']['media']:.1%}±{s[col + '_recall']['desv']:.1%}"
                  f"  F1={s[col + '_f1']['media']:.3f}±{s[col + '_f1']['desv']:.3f}")
    print("-" * 74)
    print(f" Salidas: {C.ALERTS_PATH.name}, {C.MUNICIPAL_PATH.name}, {C.METRICS_PATH.name}")
    print(f" Figuras: {len(figs)} en outputs/figures/")
    print(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regenerar", action="store_true", help="volver a simular los datasets")
    ap.add_argument("--sin-robustez", action="store_true", help="omitir las 10 semillas extra (más rápido)")
    args = ap.parse_args()
    try:
        run(regenerar=args.regenerar, robustez=not args.sin_robustez)
    except DatasetError as e:
        print(f"ERROR en el dataset: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
