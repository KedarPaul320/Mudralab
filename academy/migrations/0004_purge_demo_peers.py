"""Data migration removing any legacy seeded demo peer accounts from SQLite."""

from django.db import migrations


def purge_demo_peers(apps, schema_editor):
    User = apps.get_model("auth", "User")
    LearnerProfile = apps.get_model("academy", "LearnerProfile")

    demo_user_ids = list(
        LearnerProfile.objects.filter(is_demo_peer=True).values_list("user_id", flat=True)
    )
    if demo_user_ids:
        User.objects.filter(id__in=demo_user_ids).delete()
    User.objects.filter(username__startswith="peer_").delete()


class Migration(migrations.Migration):
    dependencies = [
        ("academy", "0003_learnerprofile_dpdp_consent_accepted_and_more"),
    ]

    operations = [
        migrations.RunPython(purge_demo_peers, migrations.RunPython.noop),
    ]
