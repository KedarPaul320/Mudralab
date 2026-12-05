"""Middleware ensuring SameSite=None; Secure cookies in HTTPS iframe contexts while preserving local HTTP dev."""

from __future__ import annotations

from django.conf import settings


class IframeCookieMiddleware:
    """Apply SameSite=None and Secure on session/CSRF cookies when served over HTTPS (e.g., AI Studio iframe)."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        response = self.get_response(request)
        if request.is_secure():
            for name in (settings.SESSION_COOKIE_NAME, settings.CSRF_COOKIE_NAME):
                if name in response.cookies:
                    response.cookies[name]["samesite"] = "None"
                    response.cookies[name]["secure"] = True
                    if name == settings.SESSION_COOKIE_NAME:
                        response.cookies[name]["httponly"] = True
        return response
