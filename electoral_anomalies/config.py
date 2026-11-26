"""Configuración central del proyecto.

Todos los datos son SIMULADOS. Los nombres de regiones, municipios y
candidatos son ficticios y no representan ningún proceso electoral real.
"""
from pathlib import Path

# Protocolo experimental (evita filtración de información):
#   - DESARROLLO: único dataset donde se permitió mirar etiquetas para ajustar
#     el modelo (selección de variables y contaminación del Isolation Forest).
#   - EVALUACIÓN: dataset independiente (otra semilla), usado una sola vez con
#     la configuración ya congelada. Es el que se reporta en el informe.
#   - ROBUSTEZ: 10 datasets adicionales para medir la variabilidad de las métricas.
SEED_DEV = 2026
SEED_TEST = 8128
SEEDS_ROBUSTEZ = list(range(501, 511))
SEED_MODEL = 0          # semilla interna del Isolation Forest
SEED = SEED_DEV         # semilla por defecto del generador

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"

DEV_PATH = DATA_DIR / "mesas_desarrollo.csv"
TEST_PATH = DATA_DIR / "mesas_evaluacion.csv"
DATASET_PATH = TEST_PATH  # dataset sobre el que se reportan resultados
SELECTION_PATH = OUTPUT_DIR / "seleccion_modelo.json"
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

# Columnas que solo existen porque los datos son simulados (ground truth).
# Los detectores NUNCA las reciben: se separan antes de detectar.
LABEL_COLS = ["anomalia", "tipo_anomalia"]
REQUIRED_COLS = ["mesa_id", "departamento", "municipio", "puesto", "mesa", "inscritos",
                 *COUNT_COLS, "total_votos"]

# Umbrales de las reglas (Técnica 1). Fijados a priori por razonamiento de
# dominio (no ajustados con etiquetas): participación >90 % es muy rara en mesas
# reales; P(>=3 de 4 conteos terminen en 0 | dígitos aleatorios) ≈ 0,4 %.
RULE_TURNOUT_MAX = 0.90       # participación sospechosa
RULE_SHARE_MAX = 0.85         # concentración sospechosa en un candidato
RULE_ROUND_MIN = 3            # nº mínimo de conteos de candidatos (de 4) terminados en 0

# Isolation Forest (Técnica 2). Valores CONGELADOS tras la selección hecha
# exclusivamente sobre el dataset de desarrollo (ver seleccion_modelo.py).
IF_FEATURE_SET = "minimo"
IF_CONTAMINATION = 0.04
IF_N_ESTIMATORS = 300
