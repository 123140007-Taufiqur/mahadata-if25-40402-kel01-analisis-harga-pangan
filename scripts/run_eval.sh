#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="${PYTHONPATH:-.}"

echo "=== 1. Ringkasan Evaluasi Model & Benchmark Paralel Spark ==="
"$PYTHON_BIN" -m src.evaluation.evaluate --results-dir results

echo ""
echo "=== 2. Menjalankan Uji Unit (tests/) ==="
if "$PYTHON_BIN" -c "import pytest" 2>/dev/null; then
  "$PYTHON_BIN" -m pytest -q tests/
else
  "$PYTHON_BIN" -m unittest discover -s tests -p "test_*.py" -v
fi
