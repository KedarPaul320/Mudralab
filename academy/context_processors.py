"""Template context processor exposing active learner profile and unread notification counts."""

from __future__ import annotations

from academy.models import EngagementNotification, LearnerProfile


def learner_nav_context(request):
    if not request.user.is_authenticated:
        return {
            "nav_learner": None,
            "unread_notifications_count": 0,
        }

    profile = LearnerProfile.objects.filter(user=request.user).first()
    unread = EngagementNotification.objects.filter(user=request.user, is_read=False).count()
    return {
        "nav_learner": profile,
        "unread_notifications_count": unread,
    }
