"""Generador del dataset electoral SIMULADO.

Construye un país ficticio ("República de Valdoria") con departamentos,
municipios, puestos y mesas de votación. Cada mesa tiene un acta con
votos por candidato, blancos, nulos y no marcados. Sobre un ~5 % de las
mesas se inyectan cinco tipos de anomalía con etiqueta conocida
(ground truth), lo que permite evaluar los detectores con métricas
objetivas.

También se incluyen dos municipios "bastión" donde un candidato tiene
apoyo legítimamente muy alto. Son mesas NORMALES que sirven para medir
falsos positivos: un buen detector no debería confundir popularidad
local con fraude.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

DEPARTAMENTOS = {
    "Altamar": ["Puerto Brisa", "Coralia", "Salinas Viejas", "Arrecife", "Bahía Clara", "Faro Alto", "Marejada"],
    "Serranía": ["Cumbre Azul", "Piedra Larga", "Monteoscuro", "Neblina", "Riscos", "Altoplano", "Pico Frío", "Valle Hondo"],
    "Llanura Sur": ["Sabanilla", "Pastizal", "Río Lento", "Garzal", "Horizonte", "Esteros", "Palmar"],
    "Selva Norte": ["Ceibal", "Bejucal", "Aguas Negras", "Tucán", "Manglar Alto", "Orquídea"],
    "Capital": ["Valdoria Centro", "Valdoria Norte", "Valdoria Sur", "Valdoria Oriente", "Valdoria Occidente"],
    "Meseta": ["Trigal", "Molinos", "Las Eras", "Cebadal", "Viento Seco", "Rastrojo", "Paramillo"],
    "Ríos Unidos": ["Confluencia", "Dos Aguas", "Barca Vieja", "Remanso", "Puente Alto", "Ribera", "Isla Verde"],
    "Frontera": ["Paso Real", "Aduana", "Linderos", "Mojón", "Garita"],
}

# Preferencia regional (pesos Dirichlet) por candidato: aurora, boreal, cenit, delta
REGIONAL_PREF = {
    "Altamar": [38, 30, 22, 10],
    "Serranía": [28, 40, 22, 10],
    "Llanura Sur": [42, 24, 24, 10],
    "Selva Norte": [30, 26, 34, 10],
    "Capital": [33, 33, 22, 12],
    "Meseta": [26, 36, 28, 10],
    "Ríos Unidos": [35, 28, 27, 10],
    "Frontera": [36, 30, 24, 10],
}

# Bastiones legítimos: (municipio, candidato, share objetivo)
BASTIONES = {"Ceibal": ("cand_cenit", 0.80), "Cumbre Azul": ("cand_boreal", 0.78)}

# Municipios donde se concentra parte de las anomalías (los fraudes suelen agruparse)
HOTSPOTS = ["Aguas Negras", "Garita", "Esteros", "Neblina"]

ANOMALY_COUNTS = {
    "sobrevotacion": 30,
    "relleno_urnas": 60,
    "acta_inconsistente": 40,
    "transferencia_votos": 60,
    "cifras_fabricadas": 40,
}


def _base_tables(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for dep, munis in DEPARTAMENTOS.items():
        for muni in munis:
            urban = dep == "Capital"
            n_puestos = rng.integers(12, 20) if urban else rng.integers(4, 10)
            turnout_mu = rng.uniform(0.50, 0.66) if not urban else rng.uniform(0.56, 0.68)
            if muni in BASTIONES:
                turnout_mu = 0.72
            pref = rng.dirichlet(np.array(REGIONAL_PREF[dep]) * 4)
            if muni in BASTIONES:
                cand, share = BASTIONES[muni]
                k = C.CANDIDATES.index(cand)
                rest = np.delete(pref, k)
                rest = rest / rest.sum() * (1 - share)
                pref = np.insert(rest, k, share)
            for p in range(1, n_puestos + 1):
                n_mesas = rng.integers(10, 22) if urban else rng.integers(5, 15)
                # cada puesto tiene una leve variación local
                pref_p = rng.dirichlet(pref * 120)
                for m in range(1, n_mesas + 1):
                    inscritos = int(rng.integers(180, 351))
                    turnout = float(np.clip(rng.normal(turnout_mu, 0.06), 0.25, 0.88))
                    votantes = rng.binomial(inscritos, turnout)
                    p_blanco, p_nulo, p_nm = rng.uniform(0.02, 0.04), rng.uniform(0.01, 0.03), rng.uniform(0.003, 0.012)
                    p_valid = 1 - p_blanco - p_nulo - p_nm
                    probs = np.concatenate([pref_p * p_valid, [p_blanco, p_nulo, p_nm]])
                    counts = rng.multinomial(votantes, probs / probs.sum())
                    row = {
                        "departamento": dep,
                        "municipio": muni,
                        "puesto": f"{muni[:3].upper()}-P{p:02d}",
                        "mesa": m,
                        "inscritos": inscritos,
                    }
                    row.update(dict(zip(C.COUNT_COLS, counts.tolist())))
                    rows.append(row)
    df = pd.DataFrame(rows)
    df.insert(0, "mesa_id", [f"M{i:05d}" for i in range(1, len(df) + 1)])
    df["total_votos"] = df[C.COUNT_COLS].sum(axis=1)
    df["anomalia"] = 0
    df["tipo_anomalia"] = "normal"
    return df


def _pick(df: pd.DataFrame, n: int, rng: np.random.Generator, taken: set) -> list[int]:
    """Selecciona mesas: 40 % en municipios 'hotspot', 60 % al azar."""
    free = df.index.difference(list(taken))
    free = free[~df.loc[free, "municipio"].isin(BASTIONES)]
    hot = free[df.loc[free, "municipio"].isin(HOTSPOTS)]
    n_hot = min(int(n * 0.4), len(hot))
    chosen = list(rng.choice(hot, n_hot, replace=False))
    rest = free.difference(chosen)
    chosen += list(rng.choice(rest, n - n_hot, replace=False))
    taken.update(chosen)
    return chosen


# En todos los fraudes simulados se favorece a la candidata ficticia "Aurora".
FAVORED = "cand_aurora"


def _inject(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    taken: set = set()

    for idx in _pick(df, ANOMALY_COUNTS["sobrevotacion"], rng, taken):
        extra = int(df.at[idx, "inscritos"] * rng.uniform(1.03, 1.25)) - df.at[idx, "total_votos"]
        df.at[idx, FAVORED] += max(extra, 5)
        df.at[idx, "total_votos"] = df.loc[idx, C.COUNT_COLS].sum()
        df.at[idx, "tipo_anomalia"] = "sobrevotacion"

    for idx in _pick(df, ANOMALY_COUNTS["relleno_urnas"], rng, taken):
        target = int(df.at[idx, "inscritos"] * rng.uniform(0.91, 0.99))
        extra = max(target - df.at[idx, "total_votos"], 10)
        df.at[idx, FAVORED] += extra
        df.at[idx, "total_votos"] = df.loc[idx, C.COUNT_COLS].sum()
        df.at[idx, "tipo_anomalia"] = "relleno_urnas"

    for idx in _pick(df, ANOMALY_COUNTS["acta_inconsistente"], rng, taken):
        # el total reportado se altera (error/manipulación en la transcripción)
        delta = int(rng.choice([-1, 1]) * rng.integers(8, 40))
        df.at[idx, "total_votos"] = max(df.at[idx, "total_votos"] + delta, 0)
        df.at[idx, "tipo_anomalia"] = "acta_inconsistente"

    for idx in _pick(df, ANOMALY_COUNTS["transferencia_votos"], rng, taken):
        # se toma el rival más fuerte de Aurora y se le pasan votos
        rivals = [c for c in C.CANDIDATES if c != "cand_aurora"]
        rival = max(rivals, key=lambda c: df.at[idx, c])
        moved = int(df.at[idx, rival] * rng.uniform(0.40, 0.75))
        df.at[idx, rival] -= moved
        df.at[idx, "cand_aurora"] += moved
        df.at[idx, "tipo_anomalia"] = "transferencia_votos"

    for idx in _pick(df, ANOMALY_COUNTS["cifras_fabricadas"], rng, taken):
        # acta "inventada": se redondean los conteos de candidatos a múltiplos de 10
        for c in C.CANDIDATES:
            v = df.at[idx, c]
            df.at[idx, c] = int(max(10, round(v / 10) * 10))
        df.at[idx, "total_votos"] = df.loc[idx, C.COUNT_COLS].sum()
        df.at[idx, "tipo_anomalia"] = "cifras_fabricadas"

    df.loc[df["tipo_anomalia"] != "normal", "anomalia"] = 1
    return df


def generate(seed: int = C.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = _base_tables(rng)
    df = _inject(df, rng)
    return df


def write_datasets() -> None:
    """Genera el dataset de desarrollo y el de evaluación (semillas distintas)."""
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, seed, path in [("desarrollo", C.SEED_DEV, C.DEV_PATH),
                             ("evaluación", C.SEED_TEST, C.TEST_PATH)]:
        df = generate(seed)
        df.to_csv(path, index=False)
        print(f"Dataset de {name} (semilla {seed}): {path.name} - {len(df)} mesas, "
              f"{df['anomalia'].sum()} anómalas ({df['anomalia'].mean():.1%})")


def main() -> None:
    write_datasets()


if __name__ == "__main__":
    main()
