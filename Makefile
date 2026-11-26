.PHONY: install data run test all

install:
	pip install -r requirements.txt

data:
	python -m electoral_anomalies.generate_data

run:
	python -m electoral_anomalies.pipeline

test:
	python -m pytest -q tests

all: data run test
