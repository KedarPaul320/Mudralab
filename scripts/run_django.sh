#!/usr/bin/env bash
set -euo pipefail

bash scripts/ensure_python_env.sh
export TF_CPP_MIN_LOG_LEVEL=2
exec .venv/bin/python manage.py runserver "0.0.0.0:${PORT:-3000}" --noreload
