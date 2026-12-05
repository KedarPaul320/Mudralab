"""Root URL configuration for MudraLab ISL Academy."""

from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("academy.urls")),
]
