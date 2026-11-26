"""Técnica 1: motor de reglas de integridad.

Reglas simples, auditables y explicables. Cada regla responde a una
pregunta que un auditor electoral haría sobre un acta:

R1  ¿Hay más votos que inscritos?                       (sobrevotación)
R2  ¿El total coincide con la suma de sus componentes?  (consistencia aritmética)
R3  ¿La participación supera el umbral razonable?        (relleno de urnas)
R4  ¿Un candidato concentra casi todos los votos?        (concentración extrema)
R5  ¿Los conteos parecen redondeados a mano?             (cifras fabricadas)
"""
from __future__ import annotations

import pandas as pd

from . import config as C

RULES = {
    "R1_sobrevotacion": "total_votos > inscritos",
    "R2_acta_inconsistente": "total_votos != suma de componentes",
    "R3_participacion_alta": f"participación > {C.RULE_TURNOUT_MAX:.0%}",
    "R4_concentracion_extrema": f"un candidato > {C.RULE_SHARE_MAX:.0%} de los votos",
    "R5_cifras_redondas": f">= {C.RULE_ROUND_MIN} de 4 conteos de candidatos terminan en 0",
}

# Severidad para priorizar la revisión humana
SEVERITY = {
    "R1_sobrevotacion": 3,
    "R2_acta_inconsistente": 3,
    "R3_participacion_alta": 2,
    "R4_concentracion_extrema": 1,
    "R5_cifras_redondas": 2,
}


def apply_rules(feat: pd.DataFrame) -> pd.DataFrame:
    r = pd.DataFrame(index=feat.index)
    r["R1_sobrevotacion"] = feat["total_votos"] > feat["inscritos"]
    r["R2_acta_inconsistente"] = feat["diferencia_acta"] != 0
    r["R3_participacion_alta"] = (feat["participacion"] > C.RULE_TURNOUT_MAX) & ~r["R1_sobrevotacion"]
    r["R4_concentracion_extrema"] = feat["share_max"] > C.RULE_SHARE_MAX
    r["R5_cifras_redondas"] = feat["n_redondos"] >= C.RULE_ROUND_MIN

    r = r.astype(int)
    r["reglas_activadas"] = r[list(RULES)].apply(
        lambda row: ";".join(k for k in RULES if row[k]), axis=1
    )
    r["puntaje_reglas"] = sum(r[k] * w for k, w in SEVERITY.items())
    r["alerta_reglas"] = (r["puntaje_reglas"] > 0).astype(int)
    return r
