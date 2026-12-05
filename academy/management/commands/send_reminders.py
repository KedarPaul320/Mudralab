"""Daily engagement reminder command: `python manage.py send_reminders [--dry-run]`.

Finds non-demo learners who have not practiced since yesterday (last_active_date < today)
and have daily_reminders enabled, and records an EngagementNotification in the learner's inbox.
"""

from __future__ import annotations

from django.core.management.base import BaseCommand
from django.db.models import Q
from django.utils import timezone

from academy.models import EngagementNotification, LearnerProfile, NotificationPreference


class Command(BaseCommand):
    help = "Send daily ISL practice reminders to learners inactive since yesterday."

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Preview eligible learners without creating notifications.",
        )

    def handle(self, *args, **options) -> None:
        dry_run = bool(options.get("dry_run"))
        today = timezone.localdate()

        inactive_profiles = (
            LearnerProfile.objects.filter(is_demo_peer=False)
            .filter(Q(last_active_date__isnull=True) | Q(last_active_date__lt=today))
            .select_related("user")
        )

        notified_count = 0
        for profile in inactive_profiles:
            pref = NotificationPreference.objects.filter(user=profile.user).first()
            if pref and not pref.daily_reminders:
                continue

            title = "Keep your MudraLab ISL streak alive"
            body = (
                f"Hi {profile.display_name}, you haven't practiced since "
                f"{profile.last_active_date.isoformat() if profile.last_active_date else 'your last visit'}. "
                "Try a 2-minute sign check or personalized quiz today."
            )

            if dry_run:
                self.stdout.write(f"[DRY RUN] Would remind {profile.user.username} ({profile.display_name})")
                notified_count += 1
                continue

            EngagementNotification.objects.create(
                user=profile.user,
                kind="reminder",
                title=title,
                body=body,
                action_url="/quiz/?mode=personalized",
            )
            notified_count += 1

        self.stdout.write(
            self.style.SUCCESS(f"Processed reminders: {notified_count} learner(s) notified.")
        )
