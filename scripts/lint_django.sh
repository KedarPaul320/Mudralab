#!/usr/bin/env bash
set -euo pipefail

bash scripts/ensure_python_env.sh
.venv/bin/python -m py_compile manage.py isl_web/*.py academy/*.py src/*.py src/modeling/*.py
.venv/bin/python manage.py check
echo "MudraLab Python/Django lint checks passed."
