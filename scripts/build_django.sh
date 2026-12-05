#!/usr/bin/env bash
set -euo pipefail

bash scripts/ensure_python_env.sh
.venv/bin/python -m compileall -q src isl_web academy manage.py
.venv/bin/python manage.py check
.venv/bin/python manage.py collectstatic --noinput --clear >/dev/null
echo "MudraLab Python/Django/TensorFlow build verified."
