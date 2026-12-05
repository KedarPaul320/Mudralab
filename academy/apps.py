from django.apps import AppConfig
from django.db.backends.signals import connection_created


def _configure_sqlite_connection(sender, connection, **kwargs) -> None:
    if connection.vendor != "sqlite":
        return
    db_name = str(connection.settings_dict.get("NAME") or "")
    with connection.cursor() as cursor:
        cursor.execute("PRAGMA busy_timeout = 30000;")
        cursor.execute("PRAGMA foreign_keys = ON;")
        if db_name and db_name != ":memory:" and "mode=memory" not in db_name:
            cursor.execute("PRAGMA journal_mode = WAL;")
            cursor.execute("PRAGMA synchronous = NORMAL;")


class AcademyConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "academy"
    verbose_name = "MudraLab ISL Academy"

    def ready(self) -> None:
        connection_created.connect(
            _configure_sqlite_connection,
            dispatch_uid="academy_configure_sqlite_wal",
        )
