"""Django settings for MudraLab — Indian Sign Language Academy & TensorFlow Recognition Studio."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_local_dotenv(dotenv_path: Path) -> None:
    """Load key=value pairs from a local .env file without overriding non-empty runtime env vars."""
    if not dotenv_path.is_file():
        return
    try:
        lines = dotenv_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if not os.environ.get(key, "").strip():
            os.environ[key] = value


_load_local_dotenv(BASE_DIR / ".env")


def _load_or_generate_secret_key() -> str:
    env_key = os.environ.get("DJANGO_SECRET_KEY", "").strip()
    if env_key:
        return env_key
    key_file = BASE_DIR / "data" / ".django_secret_key"
    try:
        if key_file.is_file():
            saved = key_file.read_text(encoding="utf-8").strip()
            if len(saved) >= 32:
                return saved
        key_file.parent.mkdir(parents=True, exist_ok=True)
        generated = secrets.token_urlsafe(50)
        key_file.write_text(generated, encoding="utf-8")
        try:
            os.chmod(key_file, 0o600)
        except OSError:
            pass
        return generated
    except OSError:
        return secrets.token_urlsafe(50)


SECRET_KEY = _load_or_generate_secret_key()

DEBUG = os.environ.get("DJANGO_DEBUG", "true").strip().lower() in ("1", "true", "yes", "on")

ALLOWED_HOSTS = ["*"]

CSRF_TRUSTED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "https://*.run.app",
]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "academy",
]

MIDDLEWARE = [
    "academy.middleware.IframeCookieMiddleware",
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
]

try:
    import whitenoise  # noqa: F401
except ImportError:
    pass
else:
    MIDDLEWARE.insert(2, "whitenoise.middleware.WhiteNoiseMiddleware")

ROOT_URLCONF = "isl_web.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "academy" / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
                "academy.context_processors.learner_nav_context",
            ],
        },
    },
]

WSGI_APPLICATION = "isl_web.wsgi.application"

# Local SQLite database for learner accounts, ISL curriculum progress, quizzes, and reminders
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
        "OPTIONS": {
            "timeout": 30,
        },
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator", "OPTIONS": {"min_length": 8}},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "Asia/Kolkata"
USE_I18N = True
USE_TZ = True

STATIC_URL = "/static/"
STATICFILES_DIRS = [
    BASE_DIR / "academy" / "static",
]
STATIC_ROOT = BASE_DIR / "staticfiles"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

LOGIN_URL = "/account/"

# Allow embedding inside AI Studio preview iframe
X_FRAME_OPTIONS = "ALLOWALL"

# Reverse-proxy HTTPS detection & iframe-compatible session cookies
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = "Lax"
SESSION_COOKIE_SECURE = False
CSRF_COOKIE_SAMESITE = "Lax"
CSRF_COOKIE_SECURE = False

# Firebase configuration file (excluded from Git; copy firebase-applet-config.example.json or set FIREBASE_* env vars)
FIREBASE_CONFIG_PATH = BASE_DIR / "firebase-applet-config.json"

# Real-time sign recognition pass threshold & 126-feature landmark pipeline paths
CONFIDENCE_PASS = 0.85
LANDMARKS_CSV_PATH = BASE_DIR / "data" / "landmarks.csv"
LANDMARKS_META_PATH = BASE_DIR / "data" / "landmarks_signers.csv"
LANDMARK_MODEL_PATH = BASE_DIR / "models" / "isl_model.npz"
LANDMARK_LABELS_PATH = BASE_DIR / "models" / "labels.json"
LANDMARK_METRICS_PATH = BASE_DIR / "models" / "landmark_metrics.json"

# Allow webcam base64 frame uploads smoothly
DATA_UPLOAD_MAX_MEMORY_SIZE = 10 * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 10 * 1024 * 1024
