#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export TF_CPP_MIN_LOG_LEVEL=2

if [ ! -x ".venv/bin/python" ]; then
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  if command -v python3 >/dev/null 2>&1; then
    uv venv .venv --python "$(command -v python3)"
  else
    uv venv .venv --python 3.11
  fi
  uv pip install --python .venv/bin/python --no-cache \
    "django>=5.2,<6.0" \
    "ai-edge-litert>=1.2.0" \
    "numpy>=2.0.0" \
    "pillow>=11.0.0" \
    "requests>=2.31.0"
  # Strip unused GPU/NPU vendor libraries, offline CLI tools, and numpy test suites inside .venv
  SITE_PKGS="$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')"
  rm -rf \
    "$SITE_PKGS/ai_edge_litert/libLiteRtWebGpuAccelerator.so" \
    "$SITE_PKGS/ai_edge_litert/vendors" \
    "$SITE_PKGS/ai_edge_litert/tools" \
    "$SITE_PKGS/numpy/f2py" \
    "$SITE_PKGS/numpy/distutils"
  find "$SITE_PKGS/numpy" -type d -name "tests" -exec rm -rf {} + 2>/dev/null || true
fi

# Ensure lightweight landmark MLP model exists (trains in ~1s in pure NumPy)
if [ ! -f "models/isl_model.npz" ] || [ ! -f "models/labels.json" ]; then
  if [ -f "data/landmarks.csv" ] && [ -f "ml/train.py" ]; then
    .venv/bin/python ml/train.py data/landmarks.csv >/dev/null 2>&1 || true
  fi
fi

# Apply Django SQLite migrations idempotently
.venv/bin/python manage.py makemigrations academy --noinput >/dev/null 2>&1 || true
.venv/bin/python manage.py migrate --noinput >/dev/null 2>&1
