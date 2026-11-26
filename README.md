# 🗳️ Detección de anomalías en un proceso electoral simulado

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Isolation%20Forest-orange)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/tests-22%20passing-brightgreen)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

Proyecto final del curso de **Ciberseguridad** (Ingeniería Telemática, Universidad Icesi). El sistema detecta actas de
escrutinio manipuladas en una elección **100 % simulada**. Combina un **motor de reglas de integridad** con un
**Isolation Forest** no supervisado e indica qué mesas y qué municipios debería revisar primero un auditor.

> ⚠️ **Consideración ética:** todos los datos, regiones, municipios y candidatos son ficticios ("República de Valdoria").
> Las anomalías las introdujo artificialmente el autor. Este proyecto no analiza ni hace afirmaciones sobre ningún
> proceso electoral real. Una alerta es una señal para revisión humana, **nunca una prueba de fraude**.

## 🎯 Problema y objetivos

En una elección, el activo crítico son las **actas de escrutinio**. Si un jurado, un digitador con acceso privilegiado
o un atacante altera un acta, se compromete la **integridad** de los datos. Revisar miles de actas a mano no es viable,
así que se necesitan métodos que **prioricen** qué revisar.

**Objetivos**
1. Definir cinco tipos de manipulación de actas y simularlos sobre un dataset electoral realista.
2. Implementar dos técnicas de detección: **reglas** y **Isolation Forest**.
3. Evaluarlas con métricas objetivas **sin filtración de información** entre el ajuste y la evaluación.
4. Explicar los hallazgos, los riesgos y las limitaciones.

## 📊 Resultados

Las métricas se reportan sobre un **dataset de evaluación independiente** (4.045 mesas, 230 anómalas = 5,7 %) que no se
usó para ajustar nada. También se reportan la media y la desviación estándar en **10 datasets adicionales**.

| Técnica | Precisión | Recall | F1 (evaluación) | F1 (10 réplicas) |
|---|---:|---:|---:|---:|
| 1. Reglas de integridad | 93,0 % | 74,8 % | 0,829 | 0,819 ± 0,009 |
| 2. Isolation Forest | 92,0 % | 64,8 % | 0,760 | 0,697 ± 0,025 |
| **Combinado (Reglas ∨ IF)** | 88,0 % | **79,6 %** | **0,836** | **0,803 ± 0,017** |

- 🎯 Las **172 mesas de prioridad ALTA** son anomalías reales en el **99,4 %** de los casos (97,2 % ± 1,3 % en las réplicas).
- 🗺️ La agregación por municipio (prueba binomial + Bonferroni) identifica los **4 focos** de manipulación simulados, sin ningún municipio señalado por error.
- 🔍 Las técnicas son **complementarias**: las reglas detectan el 100 % de las actas inconsistentes, mientras que el IF solo el 18 %. El IF, en cambio, detecta transferencias de votos que no violan ninguna regla.
- ⚠️ El punto débil son las **transferencias de votos** sin cambio del total: 22 % de recall en evaluación y entre 12 % y 22 % en las réplicas.
- ℹ️ El dataset de evaluación resultó algo favorable (su F1 está 1,9 desviaciones estándar sobre la media), así que la estimación más representativa es la de las réplicas.

<p align="center">
  <img src="outputs/figures/fig2_huella_electoral.png" width="49%">
  <img src="outputs/figures/fig5_recall_por_tipo.png" width="49%">
</p>

## 🧪 Protocolo experimental (sin filtración de información)

| Dataset | Semilla | Uso |
|---|---|---|
| `mesas_desarrollo.csv` | 2026 | **Único** dataset donde se consultaron etiquetas para ajustar el modelo |
| `mesas_evaluacion.csv` | 8128 | Usado **una sola vez**, con la configuración congelada; de él salen los resultados |
| 10 réplicas | 501–510 | Miden la variabilidad de las métricas |

- La configuración del Isolation Forest (variables y contaminación) se elige con `seleccion_modelo.py` sobre el dataset de desarrollo, con un criterio fijado de antemano (máximo F1 y, en empate, menos variables). Resultado: `outputs/seleccion_modelo.json`.
- Las etiquetas se **separan antes de detectar**: `detect()` rechaza cualquier entrada que las contenga.
- Un test demuestra que **barajar las etiquetas no cambia ninguna alerta**, y otro que la configuración congelada es la ganadora en desarrollo.
- `verificar_resultados.py` recalcula las métricas desde los CSV de salida sin usar el código del paquete (30/30 verificaciones).

## 🧩 Anomalías simuladas

| Tipo | Qué se simula | Mesas |
|---|---|---:|
| Sobrevotación | Más votos que inscritos | 30 |
| Relleno de urnas | Participación inflada a 91–99 % a favor de un candidato | 60 |
| Acta inconsistente | El total no coincide con la suma de sus componentes | 40 |
| Transferencia de votos | Votos movidos de un rival a otro candidato sin alterar el total | 60 |
| Cifras fabricadas | Conteos redondeados a múltiplos de 10 | 40 |

Además hay dos **bastiones legítimos** (apoyo local de ~80 %) que sirven para medir los falsos positivos.

## ⚙️ Arquitectura

```
 generate_data ──► data_io (validación) ──► split_labels ──┬──► actas ──► features (z-scores robustos por municipio)
                                                           │                  │
                                                           │        ┌─────────┴─────────┐
                                                           │   Técnica 1: rules    Técnica 2: isolation
                                                           │        └─────────┬─────────┘
                                                           │          alerta + prioridad (ALTA/MEDIA)
                                                           │                  │
                                                           └──► etiquetas ──► evaluate (métricas, ranking municipal)
                                                                              │
                                                                     visualize (5 figuras)
```

**Técnica 1: reglas** (umbrales fijados *a priori*)
`R1` total > inscritos · `R2` total ≠ suma de componentes · `R3` participación > 90 % · `R4` un candidato > 85 % · `R5` ≥ 3 de 4 conteos terminan en 0

**Técnica 2: Isolation Forest** con las variables `participacion`, `z_participacion`, `z_spread` y `n_redondos`, y
contaminación del 4 %. Cada mesa se compara con su municipio mediante z-scores robustos (mediana/MAD), para no castigar
a los bastiones legítimos.

## 🛠️ Tecnologías

Python 3.10+ · pandas · NumPy · SciPy (pruebas binomial y χ²) · scikit-learn (Isolation Forest) · Matplotlib · pytest · Jupyter.
No requiere servicios externos, API ni conexión a internet para ejecutarse.

## 🚀 Instalación y ejecución

```bash
git clone https://github.com/joseGuerrero2003/deteccion-anomalias-electorales.git
cd deteccion-anomalias-electorales
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m electoral_anomalies.generate_data             # 1. genera los datasets de desarrollo y evaluación
python -m electoral_anomalies.seleccion_modelo          # 2. selección del modelo (solo desarrollo)
python -m electoral_anomalies.pipeline                  # 3. detección + evaluación + robustez + figuras (~10 s)
python verificar_resultados.py                          # 4. verificación independiente de las métricas
python -m pytest -q                                     # 5. pruebas automatizadas
```

Con `make`: `make install && make all`. Para una demo rápida: `python -m electoral_anomalies.pipeline --sin-robustez`.
Hay un recorrido paso a paso en [`notebooks/demo_deteccion_anomalias.ipynb`](notebooks/demo_deteccion_anomalias.ipynb).

**Salidas** (`outputs/`): `alertas_mesas.csv` (cada mesa en alerta, con las reglas activadas, el puntaje y la prioridad),
`ranking_municipios.csv`, `metricas.json`, `seleccion_modelo.json` y `figures/`.

## 📁 Estructura

```
├── electoral_anomalies/
│   ├── config.py            # protocolo (semillas), umbrales, configuración congelada
│   ├── generate_data.py     # simulador del país ficticio + inyección de anomalías
│   ├── data_io.py           # carga, validación de esquema, separación de etiquetas
│   ├── features.py          # variables por mesa, z-scores robustos, conjuntos candidatos
│   ├── rules.py             # Técnica 1: motor de reglas
│   ├── isolation.py         # Técnica 2: Isolation Forest
│   ├── seleccion_modelo.py  # selección de la configuración del IF (solo desarrollo)
│   ├── evaluate.py          # métricas, prueba de dígitos, ranking municipal
│   ├── visualize.py         # 5 visualizaciones
│   └── pipeline.py          # orquestación, robustez y reporte en consola
├── data/                    # datasets simulados (desarrollo y evaluación)
├── outputs/                 # resultados y figuras
├── notebooks/               # demo ejecutada
├── docs/                    # informe PDF
├── tests/                   # 22 pruebas (reglas, métricas, validación, no filtración)
└── verificar_resultados.py  # verificación independiente
```

## ✅ Pruebas

`python -m pytest -q` ejecuta 22 pruebas:
- **Reglas:** cada regla R1–R5 se activa con su caso, y una mesa normal no genera alertas.
- **Métricas:** valores conocidos y casos límite (sin alertas, sin división por cero).
- **Validación de entrada:** columnas faltantes, negativos, duplicados, valores nulos, tipos incorrectos, archivo inexistente.
- **Protocolo:** la detección rechaza etiquetas, barajar las etiquetas no cambia las alertas, los datasets son independientes y la configuración congelada es la ganadora en desarrollo.
- **Reproducibilidad:** el generador es determinista.

## ⚠️ Limitaciones

- **Sesgo de diseño:** el mismo autor diseñó las anomalías y los detectores. R5 busca exactamente el patrón con el que se fabricaron las cifras, así que su 100 % de recall no demuestra eficacia frente a falsificadores reales.
- **Validez externa:** los datos son simulados y los umbrales se fijaron para este simulador; con datos reales habría que recalibrarlos.
- **Evasión:** las transferencias pequeñas que respetan el censo y cuadran las sumas pasan mayormente desapercibidas.
- **Falsos positivos en contexto:** el IF marca más mesas normales en los bastiones legítimos (1,6 %) que en el resto (0,3 %).

📄 Informe académico completo: [`docs/Informe_Deteccion_Anomalias_Electorales.pdf`](docs/Informe_Deteccion_Anomalias_Electorales.pdf)

## 📚 Referencias

- Klimek, P. et al. (2012). *Statistical detection of systematic election irregularities.* PNAS, 109(41).
- Beber, B. y Scacco, A. (2012). *What the numbers say: A digit-based test for election fraud.* Political Analysis, 20(2).
- Liu, F. T., Ting, K. M. y Zhou, Z.-H. (2008). *Isolation Forest.* IEEE ICDM.

## 📄 Licencia

[MIT](LICENSE) · Autor: **Jose Guerrero**, Ingeniería Telemática, Universidad Icesi
