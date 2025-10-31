#!/bin/bash
set -e

echo "[1/4] Ingestão -> Bronze"
python -m src.ingest data_raw.jsonl

echo "[2/4] Otimizador GWO-TS (define batch/modelo ideais)"
python -m src.optimizer_gwts

echo "[3/4] Enriquecimento -> Silver (usa config salva)"

python -m src.enrich_with_llm

echo "[4/4] Load DW -> Gold"
python -m src.load_dw

echo "Pipeline finalizado ✨"
