import pandas as pd
import pytest

from electoral_anomalies import config as C
from electoral_anomalies.features import build_features, robust_z
from electoral_anomalies.generate_data import generate
from electoral_anomalies.rules import apply_rules


def _mesa(**kw):
    base = dict(mesa_id="T1", departamento="X", municipio="M", puesto="P", mesa=1, inscritos=300,
                cand_aurora=61, cand_boreal=52, cand_cenit=43, cand_delta=24,
                votos_blanco=5, votos_nulos=3, no_marcados=2)
    base.update(kw)
    if "total_votos" not in kw:
        base["total_votos"] = sum(base[c] for c in C.COUNT_COLS)
    return base


def _rules_for(row):
    df = pd.DataFrame([_mesa(), _mesa(mesa_id="T2"), row])
    return apply_rules(build_features(df)).iloc[-1]


def test_mesa_normal_sin_alertas():
    assert _rules_for(_mesa(mesa_id="T3"))["alerta_reglas"] == 0


def test_r1_sobrevotacion():
    r = _rules_for(_mesa(mesa_id="T3", cand_aurora=300))
    assert r["R1_sobrevotacion"] == 1 and r["R3_participacion_alta"] == 0


def test_r2_acta_inconsistente():
    r = _rules_for(_mesa(mesa_id="T3", total_votos=150))
    assert r["R2_acta_inconsistente"] == 1


def test_r3_participacion_alta():
    r = _rules_for(_mesa(mesa_id="T3", cand_aurora=161))  # 290/300 = 96.7 %
    assert r["R3_participacion_alta"] == 1 and r["R1_sobrevotacion"] == 0


def test_r5_cifras_redondas():
    r = _rules_for(_mesa(mesa_id="T3", cand_aurora=70, cand_boreal=50, cand_cenit=40, cand_delta=23))
    assert r["R5_cifras_redondas"] == 1


def test_robust_z_centrado():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0])
    z = robust_z(x, pd.Series(["a"] * 5))
    assert z.iloc[2] == pytest.approx(0.0)
    assert z.iloc[4] > 10


def test_generador_reproducible_y_etiquetado():
    a, b = generate(seed=7), generate(seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert set(a["tipo_anomalia"]) == {"normal", *C.ANOMALY_TYPES}
    assert (a["anomalia"] == (a["tipo_anomalia"] != "normal")).all()


# ---------------------------------------------------------------- métricas
from electoral_anomalies.evaluate import binary_metrics


def test_binary_metrics_valores_conocidos():
    y = pd.Series([1, 1, 1, 0, 0, 0, 0, 0])
    p = pd.Series([1, 1, 0, 1, 0, 0, 0, 0])
    m = binary_metrics(y, p)
    assert (m["TP"], m["FP"], m["FN"], m["TN"]) == (2, 1, 1, 4)
    assert m["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["tasa_falsos_positivos"] == pytest.approx(0.2)


def test_binary_metrics_sin_alertas_no_divide_por_cero():
    m = binary_metrics(pd.Series([1, 0]), pd.Series([0, 0]))
    assert m["precision"] == 0.0 and m["f1"] == 0.0
