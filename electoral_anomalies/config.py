"""Configuración central del proyecto.

Todos los datos son SIMULADOS. Los nombres de regiones, municipios y
candidatos son ficticios y no representan ningún proceso electoral real.
"""
from pathlib import Path

SEED = 2026

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"

DATASET_PATH = DATA_DIR / "mesas_simuladas.csv"
ALERTS_PATH = OUTPUT_DIR / "alertas_mesas.csv"
MUNICIPAL_PATH = OUTPUT_DIR / "ranking_municipios.csv"
METRICS_PATH = OUTPUT_DIR / "metricas.json"

# Candidatos ficticios
CANDIDATES = ["cand_aurora", "cand_boreal", "cand_cenit", "cand_delta"]
CANDIDATE_LABELS = {
    "cand_aurora": "Aurora (Mov. Azul)",
    "cand_boreal": "Boreal (Partido Verde)",
    "cand_cenit": "Cénit (Alianza Roja)",
    "cand_delta": "Delta (Independiente)",
}
OTHER_VOTES = ["votos_blanco", "votos_nulos", "no_marcados"]
COUNT_COLS = CANDIDATES + OTHER_VOTES

# Tipos de anomalía inyectados (ground truth)
ANOMALY_TYPES = {
    "sobrevotacion": "Más votos que ciudadanos inscritos en la mesa",
    "relleno_urnas": "Participación inflada (>90%) con votos extra para un candidato",
    "acta_inconsistente": "El total del acta no coincide con la suma de sus componentes",
    "transferencia_votos": "Votos movidos de un candidato a otro sin cambiar el total",
    "cifras_fabricadas": "Conteos inventados/redondeados (múltiplos de 10)",
}

# Umbrales de las reglas (Técnica 1)
RULE_TURNOUT_MAX = 0.90       # participación sospechosa
RULE_SHARE_MAX = 0.85         # concentración sospechosa en un candidato
RULE_ROUND_MIN = 3            # nº mínimo de conteos de candidatos (de 4) terminados en 0

# Isolation Forest (Técnica 2)
IF_CONTAMINATION = 0.05
IF_N_ESTIMATORS = 300
