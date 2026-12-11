#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if command -v uv >/dev/null 2>&1; then
  echo "==> creating .venv (main process)"
  uv venv .venv --python "$PYTHON_VERSION"
  uv pip install --python .venv/bin/python -r requirements-main.txt

  echo "==> creating .venv_florence (Florence-2, transformers 4.46)"
  uv venv .venv_florence --python "$PYTHON_VERSION"
  uv pip install --python .venv_florence/bin/python -r requirements-florence.txt
else
  echo "==> uv not found; falling back to python -m venv"
  "$PYTHON_BIN" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements-main.txt

  "$PYTHON_BIN" -m venv .venv_florence
  .venv_florence/bin/python -m pip install --upgrade pip
  .venv_florence/bin/python -m pip install -r requirements-florence.txt
fi

echo
echo "Done."
echo "Run:"
echo "  ./.venv/bin/python process_receipt.py --image cord/test/images/0004.jpg --profile photo --output-dir results/0004"
echo
echo "For already-framed receipts use --profile cord."
