#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="${PYTHONPATH:-.}"

echo "=== Menjalankan Pipeline End-to-End (Ingesti -> Praproses -> Multi-Horizon H+1..H+7) ==="
"$PYTHON_BIN" -m src.modeling.train_forecast --output-dir results
echo "=== Pipeline selesai. Keluaran tersimpan di folder results/ ==="
