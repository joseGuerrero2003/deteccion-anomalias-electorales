"""Pruebas del protocolo experimental: ausencia de filtración de etiquetas
y separación entre datos de desarrollo y de evaluación."""
import json

import numpy as np
import pandas as pd
import pytest

from electoral_anomalies import config as C
from electoral_anomalies.data_io import DatasetError, load_dataset, split_labels, validate
from electoral_anomalies.generate_data import generate
from electoral_anomalies.pipeline import detect, detect_and_label

ALERT_COLS = ["alerta_reglas", "alerta_if", "alerta_final", "puntaje_reglas", "puntaje_if", "prioridad"]


@pytest.fixture(scope="module")
def df_eval():
    return generate(C.SEED_TEST)


def test_detect_rechaza_datos_con_etiquetas(df_eval):
    with pytest.raises(ValueError, match="etiquetas"):
        detect(df_eval)


def test_barajar_etiquetas_no_cambia_ninguna_alerta(df_eval):
    """Si los detectores usaran las etiquetas, barajarlas cambiaría las alertas."""
    shuffled = df_eval.copy()
    perm = np.random.default_rng(0).permutation(len(shuffled))
    shuffled[C.LABEL_COLS] = shuffled[C.LABEL_COLS].values[perm]
    a, _ = detect_and_label(df_eval)
    b, _ = detect_and_label(shuffled)
    pd.testing.assert_frame_equal(a[ALERT_COLS], b[ALERT_COLS])
    assert not (a["tipo_anomalia"] == b["tipo_anomalia"]).all()


def test_desarrollo_y_evaluacion_son_datasets_distintos():
    assert C.SEED_DEV != C.SEED_TEST
    assert C.SEED_DEV not in C.SEEDS_ROBUSTEZ and C.SEED_TEST not in C.SEEDS_ROBUSTEZ
    dev, ev = generate(C.SEED_DEV), generate(C.SEED_TEST)
    # las anomalías caen en posiciones y valores distintos
    cols = ["municipio", "inscritos", "total_votos"]
    common = dev[cols].merge(ev[cols], how="inner")
    assert len(common) < 0.02 * len(ev)


def test_config_congelada_coincide_con_seleccion_en_desarrollo():
    """La configuración del IF debe ser la ganadora en DESARROLLO (no en evaluación)."""
    from electoral_anomalies.seleccion_modelo import run_selection
    out = run_selection(verbose=False)
    assert out["dataset"] == C.DEV_PATH.name
    assert out["ganador"] == {"conjunto": C.IF_FEATURE_SET, "contaminacion": C.IF_CONTAMINATION}


# ---------------------------------------------------------------- validación de entrada
def _ok():
    return split_labels(generate(C.SEED_TEST).head(50))[0]


def test_validacion_acepta_dataset_correcto():
    validate(_ok())


@pytest.mark.parametrize("mutacion, mensaje", [
    (lambda d: d.drop(columns=["inscritos"]), "Faltan columnas"),
    (lambda d: d.assign(cand_aurora=-1), "negativos"),
    (lambda d: d.assign(inscritos=0), "0 inscritos"),
    (lambda d: d.assign(mesa_id="M1"), "duplicados"),
    (lambda d: d.assign(total_votos=np.nan), "faltantes"),
    (lambda d: d.assign(votos_nulos="x"), "numéricas"),
    (lambda d: d.iloc[0:0], "vacío"),
])
def test_validacion_rechaza_datos_invalidos(mutacion, mensaje):
    with pytest.raises(DatasetError, match=mensaje):
        validate(mutacion(_ok()))


def test_archivo_inexistente_da_mensaje_claro(tmp_path):
    with pytest.raises(DatasetError, match="generate_data"):
        load_dataset(tmp_path / "no_existe.csv")
