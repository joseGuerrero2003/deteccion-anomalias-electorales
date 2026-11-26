"""Las 5 visualizaciones del proyecto (PNG, 200 dpi)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .evaluate import DETECTORS

# Paleta categórica validada (orden fijo), grises para "normal"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NORMAL = "#b8b8b8"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

TYPE_ORDER = ["sobrevotacion", "relleno_urnas", "acta_inconsistente", "transferencia_votos", "cifras_fabricadas"]
TYPE_LABEL = {
    "sobrevotacion": "Sobrevotación",
    "relleno_urnas": "Relleno de urnas",
    "acta_inconsistente": "Acta inconsistente",
    "transferencia_votos": "Transferencia de votos",
    "cifras_fabricadas": "Cifras fabricadas",
}
TYPE_COLOR = dict(zip(TYPE_ORDER, SERIES))
TYPE_MARKER = dict(zip(TYPE_ORDER, ["^", "o", "s", "D", "P"]))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#cccccc",
    "axes.labelcolor": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXT,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def _save(fig, name: str) -> str:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = C.FIG_DIR / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return str(path)


def fig1_participacion(res: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(0.25, 1.26, 0.02)
    ax.hist(res.loc[res.anomalia == 0, "participacion"], bins=bins, color=NORMAL,
            edgecolor="white", linewidth=1, label="Mesas normales")
    ax.hist(res.loc[res.anomalia == 1, "participacion"], bins=bins, color=SERIES[0],
            edgecolor="white", linewidth=1, label="Mesas con anomalía inyectada")
    ymax = ax.get_ylim()[1]
    for x, lab, yf in [(C.RULE_TURNOUT_MAX, "Umbral R3\n(90%)", 0.55), (1.0, "100%: sobrevotación\n(R1)", 0.35)]:
        ax.axvline(x, color=TEXT, linestyle="--", linewidth=1)
        ax.text(x + 0.006, ymax * yf, lab, fontsize=8.5, color=TEXT)
    ax.set_xlabel("Participación (votos / inscritos)")
    ax.set_ylabel("Número de mesas")
    ax.set_title("1. Distribución de la participación por mesa")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(loc="upper left")
    return _save(fig, "fig1_participacion.png")


def fig2_huella(res: pd.DataFrame) -> str:
    """'Huella electoral' (Klimek et al., 2012): participación vs. apoyo al ganador."""
    fig, ax = plt.subplots(figsize=(8, 5.4))
    n = res[res.anomalia == 0]
    ax.scatter(n["participacion"], n["share_cand_aurora"], s=9, color=NORMAL, alpha=0.6,
               linewidths=0, label="Normal")
    for t in TYPE_ORDER:
        d = res[res.tipo_anomalia == t]
        ax.scatter(d["participacion"], d["share_cand_aurora"], s=34, color=TYPE_COLOR[t],
                   marker=TYPE_MARKER[t], edgecolors="white", linewidths=0.8, label=TYPE_LABEL[t])
    ax.set_xlabel("Participación")
    ax.set_ylabel("Proporción de votos para Aurora")
    ax.set_title("2. Huella electoral: participación vs. apoyo al candidato favorecido")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.annotate("Bastiones legítimos de otros\ncandidatos (mesas normales)",
                xy=(0.77, 0.08), xytext=(0.86, 0.25), fontsize=8.5, color=TEXT,
                arrowprops=dict(arrowstyle="->", color=TEXT2))
    ax.legend(loc="upper left", fontsize=8.5, ncol=2, markerscale=1.1)
    return _save(fig, "fig2_huella_electoral.png")


def fig3_digitos(res: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    digits = np.arange(10)
    w = 0.38
    for i, (mask, lab, col) in enumerate([
        (res.tipo_anomalia == "normal", "Mesas normales", NORMAL),
        (res.tipo_anomalia == "cifras_fabricadas", "Actas con cifras fabricadas", SERIES[4]),
    ]):
        vals = res.loc[mask, C.CANDIDATES].values.ravel()
        vals = vals[vals >= 10]
        freq = np.bincount(vals % 10, minlength=10) / len(vals)
        ax.bar(digits + (i - 0.5) * w, freq, width=w - 0.03, color=col, label=lab)
    ax.axhline(0.1, color=TEXT, linestyle="--", linewidth=1)
    ax.text(9.6, 0.115, "Esperado si es aleatorio (10%)", ha="right", fontsize=8.5, color=TEXT)
    ax.set_xticks(digits)
    ax.set_xlabel("Último dígito del conteo de votos por candidato")
    ax.set_ylabel("Frecuencia relativa")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("3. Prueba del último dígito: las cifras inventadas terminan en 0")
    ax.legend(loc="upper center")
    return _save(fig, "fig3_ultimo_digito.png")


def fig4_puntaje_if(res: pd.DataFrame, umbral: float) -> str:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.linspace(res["puntaje_if"].min(), res["puntaje_if"].max(), 60)
    ax.hist(res.loc[res.anomalia == 0, "puntaje_if"], bins=bins, color=NORMAL,
            edgecolor="white", linewidth=1, label="Mesas normales")
    ax.hist(res.loc[res.anomalia == 1, "puntaje_if"], bins=bins, color=SERIES[0],
            edgecolor="white", linewidth=1, label="Mesas con anomalía")
    ax.axvline(umbral, color=TEXT, linestyle="--", linewidth=1)
    ax.text(umbral + 0.004, 0.62, f"Umbral de alerta\n({C.IF_CONTAMINATION:.0%} más atípico)", fontsize=8.5,
            transform=ax.get_xaxis_transform())
    ax.set_yscale("log")
    ax.set_xlabel("Puntaje de anomalía Isolation Forest (mayor = más atípico)")
    ax.set_ylabel("Número de mesas (escala log)")
    ax.set_title("4. Separación de clases según el Isolation Forest")
    ax.legend(loc="upper right")
    return _save(fig, "fig4_puntaje_isolation_forest.png")


def fig5_deteccion(res: pd.DataFrame) -> str:
    an = res[res.anomalia == 1]
    mat = np.array([[an.loc[an.tipo_anomalia == t, col].mean() for col in DETECTORS] for t in TYPE_ORDER])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(DETECTORS)), list(DETECTORS.values()), fontsize=9)
    ax.set_yticks(range(len(TYPE_ORDER)), [TYPE_LABEL[t] for t in TYPE_ORDER])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(DETECTORS), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(TYPE_ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="minor", length=0)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=11,
                    color="white" if v > 0.55 else TEXT, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    cb.outline.set_visible(False)
    ax.set_title("5. Recall por tipo de anomalía y técnica")
    return _save(fig, "fig5_recall_por_tipo.png")


def make_all(res: pd.DataFrame, umbral_if: float) -> list[str]:
    return [
        fig1_participacion(res),
        fig2_huella(res),
        fig3_digitos(res),
        fig4_puntaje_if(res, umbral_if),
        fig5_deteccion(res),
    ]
