# 🗳️ Detección de anomalías en un proceso electoral simulado

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Isolation%20Forest-orange)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/tests-7%20passing-brightgreen)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

Proyecto final de **Ciberseguridad** (Universidad Icesi, 2026-2). El sistema detecta actas de escrutinio manipuladas
en una elección **100 % simulada** combinando un **motor de reglas de integridad** con un modelo **Isolation Forest**
no supervisado, y prioriza qué mesas y municipios debería revisar primero un auditor.

> ⚠️ **Consideración ética:** todos los datos, regiones, municipios y candidatos son ficticios ("República de Valdoria").
> El proyecto no analiza ni hace afirmaciones sobre ningún proceso electoral real. Una alerta es una señal para
> revisión humana, **nunca una prueba de fraude**.

---

## 📊 Resultados

Dataset: **4.321 mesas** en 52 municipios. Se inyectaron **230 actas manipuladas (5,3 %)** de cinco tipos.

| Técnica | Alertas | Precisión | Recall | F1 |
|---|---:|---:|---:|---:|
| 1. Reglas de integridad | 186 | **91,9 %** | 74,4 % | **0,82** |
| 2. Isolation Forest | 216 | 71,3 % | 67,0 % | 0,69 |
| Combinado (Reglas ∨ IF) | 262 | 72,9 % | **83,0 %** | 0,78 |

- 🎯 Las **177 mesas de prioridad ALTA** son anomalías reales en el **96,6 %** de los casos.
- 🗺️ La agregación por municipio (prueba binomial + Bonferroni) identifica **exactamente los 4 focos** de manipulación simulados.
- 🔍 Las técnicas son **complementarias**: las reglas detectan el 100 % de las actas inconsistentes (el IF solo el 8 %), y el IF detecta transferencias de votos que no violan ninguna regla.
- ⚠️ Punto débil: las **transferencias moderadas de votos** (recall del 35 %).

<p align="center">
  <img src="outputs/figures/fig2_huella_electoral.png" width="49%">
  <img src="outputs/figures/fig5_recall_por_tipo.png" width="49%">
</p>

## 🧪 Anomalías simuladas

| Tipo | Qué se simula | Mesas |
|---|---|---:|
| Sobrevotación | Más votos que inscritos | 30 |
| Relleno de urnas | Participación inflada a 91–99 % a favor de un candidato | 60 |
| Acta inconsistente | El total no coincide con la suma de sus componentes | 40 |
| Transferencia de votos | Votos movidos de un rival a otro candidato sin alterar el total | 60 |
| Cifras fabricadas | Conteos redondeados a múltiplos de 10 | 40 |

También hay dos **bastiones legítimos** (apoyo local de ~80 %) para medir falsos positivos.

## ⚙️ Cómo funciona

```
Dataset simulado ──► Features por mesa ──┬──► Técnica 1: Reglas (R1–R5) ──┐
 (generate_data)      (z-scores robustos  │                                ├──► Prioridad ──► Ranking municipal
                       por municipio)     └──► Técnica 2: Isolation Forest ┘    ALTA/MEDIA     (binomial + Bonferroni)
                                                                                     │
                                                                          Evaluación vs. etiqueta real
```

**Técnica 1: reglas** (explicables y auditables)
`R1` sobrevotación · `R2` total ≠ suma de componentes · `R3` participación > 90 % · `R4` un candidato > 85 % · `R5` ≥ 3 de 4 conteos terminan en 0

**Técnica 2: Isolation Forest.** Recibe variables *contextualizadas*: cada mesa se compara con su municipio mediante
z-scores robustos (mediana/MAD), en lugar de usar valores absolutos que castigarían a los bastiones legítimos.

## 🚀 Uso

```bash
git clone https://github.com/joseGuerrero2003/deteccion-anomalias-electorales.git
cd deteccion-anomalias-electorales
pip install -r requirements.txt

python -m electoral_anomalies.pipeline             # ejecuta todo y muestra el reporte
python -m electoral_anomalies.pipeline --regenerar # vuelve a simular el dataset
python -m pytest -q                                # tests
jupyter notebook notebooks/demo_deteccion_anomalias.ipynb  # demo paso a paso
```

## 📁 Estructura

```
├── electoral_anomalies/
│   ├── config.py          # parámetros, umbrales, rutas
│   ├── generate_data.py   # simulador del país ficticio + inyección de anomalías
│   ├── features.py        # variables por mesa y z-scores robustos
│   ├── rules.py           # Técnica 1: motor de reglas
│   ├── isolation.py       # Técnica 2: Isolation Forest
│   ├── evaluate.py        # métricas, prueba de dígitos, ranking municipal
│   ├── visualize.py       # 5 visualizaciones
│   └── pipeline.py        # orquestación + reporte en consola
├── data/mesas_simuladas.csv
├── outputs/               # alertas, ranking, métricas y figuras
├── notebooks/             # demo ejecutada
├── docs/                  # informe PDF
└── tests/
```

## ⚠️ Limitaciones

- Los umbrales y la contaminación del modelo se calibraron sobre datos simulados; con datos reales habría que recalibrarlos.
- Un adversario que conozca el sistema puede evadirlo con manipulaciones pequeñas y repartidas entre muchas mesas.
- El Isolation Forest genera más falsos positivos en bastiones legítimos (7,3 % frente a 1,3 % en el resto).

📄 Informe completo: [`docs/Informe_Deteccion_Anomalias_Electorales.pdf`](docs/Informe_Deteccion_Anomalias_Electorales.pdf)

## 📚 Referencias

- Klimek, P. et al. (2012). *Statistical detection of systematic election irregularities.* PNAS.
- Beber, B. y Scacco, A. (2012). *What the numbers say: A digit-based test for election fraud.* Political Analysis.
- Liu, F. T., Ting, K. M. y Zhou, Z.-H. (2008). *Isolation Forest.* IEEE ICDM.

---
**Autor:** Jose Guerrero, Ingeniería Telemática, Universidad Icesi · Licencia MIT
