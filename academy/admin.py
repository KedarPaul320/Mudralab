from django.contrib import admin

from academy.models import (
    EngagementNotification,
    LearnerProfile,
    MilestoneUnlock,
    NotificationPreference,
    PushSubscription,
    QuizAttempt,
    RecognitionLog,
    SignLesson,
)


@admin.register(SignLesson)
class SignLessonAdmin(admin.ModelAdmin):
    list_display = ("label", "category", "difficulty", "handedness", "completed", "practice_count", "best_confidence")
    list_filter = ("category", "difficulty", "completed")
    search_fields = ("label", "devanagari", "slug")


@admin.register(LearnerProfile)
class LearnerProfileAdmin(admin.ModelAdmin):
    list_display = ("display_name", "city", "auth_provider", "xp_points", "lessons_completed_count", "current_streak")
    list_filter = ("auth_provider", "is_demo_peer")
    search_fields = ("display_name", "city")


@admin.register(MilestoneUnlock)
class MilestoneUnlockAdmin(admin.ModelAdmin):
    list_display = ("user", "title", "xp_reward", "unlocked_at")


@admin.register(RecognitionLog)
class RecognitionLogAdmin(admin.ModelAdmin):
    list_display = ("predicted_label", "user", "target_slug", "matched_target", "confidence", "latency_ms", "source", "created_at")
    list_filter = ("source", "matched_target")


@admin.register(QuizAttempt)
class QuizAttemptAdmin(admin.ModelAdmin):
    list_display = ("user", "score", "total_questions", "accuracy_pct", "is_personalized", "category_filter", "created_at")


@admin.register(NotificationPreference)
class NotificationPreferenceAdmin(admin.ModelAdmin):
    list_display = ("user", "browser_push_enabled", "daily_reminders", "milestone_alerts", "leaderboard_alerts")


@admin.register(PushSubscription)
class PushSubscriptionAdmin(admin.ModelAdmin):
    list_display = ("user", "browser_label", "active", "created_at")


@admin.register(EngagementNotification)
class EngagementNotificationAdmin(admin.ModelAdmin):
    list_display = ("user", "kind", "title", "is_read", "created_at")
    list_filter = ("kind", "is_read")
