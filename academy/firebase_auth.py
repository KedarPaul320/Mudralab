"""Firebase Auth ID token verification and public web config loader (reads firebase-applet-config.json)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

from django.conf import settings

PUBLIC_CONFIG_KEYS = (
    "apiKey",
    "authDomain",
    "projectId",
    "firestoreDatabaseId",
    "storageBucket",
    "messagingSenderId",
    "appId",
    "measurementId",
)

ENV_CONFIG_MAP = {
    "apiKey": "FIREBASE_API_KEY",
    "authDomain": "FIREBASE_AUTH_DOMAIN",
    "projectId": "FIREBASE_PROJECT_ID",
    "firestoreDatabaseId": "FIREBASE_FIRESTORE_DATABASE_ID",
    "storageBucket": "FIREBASE_STORAGE_BUCKET",
    "messagingSenderId": "FIREBASE_MESSAGING_SENDER_ID",
    "appId": "FIREBASE_APP_ID",
    "measurementId": "FIREBASE_MEASUREMENT_ID",
}


def load_firebase_applet_config() -> Dict[str, str]:
    """Load public Firebase Web SDK config atomically from FIREBASE_* env vars, falling back to firebase-applet-config.json."""
    env_project = os.environ.get(ENV_CONFIG_MAP["projectId"], "").strip()
    env_api_key = os.environ.get(ENV_CONFIG_MAP["apiKey"], "").strip()

    if env_project and env_api_key:
        result: Dict[str, str] = {}
        for key in PUBLIC_CONFIG_KEYS:
            val = os.environ.get(ENV_CONFIG_MAP[key], "").strip()
            if val:
                result[key] = val
        result.setdefault("firestoreDatabaseId", "(default)")
        return result

    raw: Dict[str, object] = {}
    cfg_path = Path(getattr(settings, "FIREBASE_CONFIG_PATH", settings.BASE_DIR / "firebase-applet-config.json"))
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw = loaded
        except (OSError, ValueError):
            raw = {}

    result = {}
    for key in PUBLIC_CONFIG_KEYS:
        if raw.get(key) is not None:
            val = str(raw.get(key, "")).strip()
            if val:
                result[key] = val
    if result.get("projectId") and result.get("apiKey"):
        result.setdefault("firestoreDatabaseId", "(default)")
    return result


def verify_firebase_id_token(id_token: str) -> Tuple[Optional[Dict[str, object]], Optional[str]]:
    """Verify a Firebase Auth ID token via Google Identity Toolkit accounts:lookup (requires no IAM)."""
    if not id_token or not isinstance(id_token, str) or len(id_token) < 40:
        return None, "Missing or malformed Firebase ID token."

    cfg = load_firebase_applet_config()
    api_key = cfg.get("apiKey", "")
    if not api_key:
        return None, "Firebase configuration is missing from firebase-applet-config.json."

    url = f"https://identitytoolkit.googleapis.com/v1/accounts:lookup?key={urlparse.quote(api_key, safe='')}"
    body = json.dumps({"idToken": id_token}).encode("utf-8")
    req = urlrequest.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlrequest.urlopen(req, timeout=8) as resp:
            if resp.status != 200:
                return None, "Firebase token verification failed. Please sign in again."
            data = json.loads(resp.read().decode("utf-8"))
    except (urlerror.HTTPError, urlerror.URLError, TimeoutError, ValueError):
        return None, "Unable to verify your Firebase sign-in token. Please try again."

    users = data.get("users") or []
    if not users or not isinstance(users, list):
        return None, "No verified Firebase account matched the provided token."

    account = users[0]
    uid = str(account.get("localId") or "").strip()
    email = str(account.get("email") or "").strip().lower()
    display_name = str(account.get("displayName") or "").strip()
    email_verified = bool(account.get("emailVerified", False))
    if not uid or not email:
        return None, "Firebase account is missing required identifier or email."
    if not email_verified:
        return None, "Please verify your email address before signing in."

    return {
        "uid": uid,
        "email": email,
        "display_name": display_name or email.split("@")[0],
        "email_verified": email_verified,
    }, None
