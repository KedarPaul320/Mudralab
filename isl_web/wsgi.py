"""WSGI config for MudraLab ISL Academy."""

import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "isl_web.settings")
application = get_wsgi_application()
