.PHONY: install data select run verify test all

install:   ## instala dependencias
	pip install -r requirements.txt

data:      ## genera los datasets de desarrollo y evaluación
	python -m electoral_anomalies.generate_data

select:    ## selección del modelo SOLO con el dataset de desarrollo
	python -m electoral_anomalies.seleccion_modelo

run:       ## detección + evaluación + robustez + figuras
	python -m electoral_anomalies.pipeline

verify:    ## verificación independiente de las métricas publicadas
	python verificar_resultados.py

test:      ## pruebas automatizadas
	python -m pytest -q tests

all: data select run verify test
