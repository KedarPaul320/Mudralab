"""Django ORM models for ISL curriculum, learner profiles, milestones, leaderboard, OAuth, and push notifications."""

from __future__ import annotations

from django.conf import settings
from django.db import models


class SignLesson(models.Model):
    slug = models.SlugField(unique=True, max_length=64)
    label = models.CharField(max_length=80)
    short_code = models.CharField(max_length=12)
    category = models.CharField(max_length=24, db_index=True)
    devanagari = models.CharField(max_length=64)
    pronunciation = models.CharField(max_length=64)
    difficulty = models.CharField(max_length=24, db_index=True)
    handedness = models.CharField(max_length=24)
    duration_sec = models.PositiveIntegerField(default=35)
    video_url = models.URLField(
        blank=True,
        default="",
        help_text="Optional YouTube embed URL (https://www.youtube.com/embed/VIDEO_ID)",
    )
    summary = models.TextField()
    completed = models.BooleanField(default=False)
    practice_count = models.PositiveIntegerField(default=0)
    best_confidence = models.FloatField(default=0.0)
    last_practiced_at = models.DateTimeField(null=True, blank=True)
    display_order = models.PositiveIntegerField(default=0)

    class Meta:
        ordering = ["display_order", "label"]

    def __str__(self) -> str:
        return f"{self.label} ({self.category})"


class LearnerProfile(models.Model):
    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="learner_profile",
    )
    display_name = models.CharField(max_length=80)
    city = models.CharField(max_length=64, blank=True, default="India")
    auth_provider = models.CharField(max_length=24, default="local")  # google | github | local
    provider_subject = models.CharField(max_length=128, blank=True, default="")
    xp_points = models.PositiveIntegerField(default=0, db_index=True)
    current_streak = models.PositiveIntegerField(default=1)
    longest_streak = models.PositiveIntegerField(default=1)
    lessons_completed_count = models.PositiveIntegerField(default=0)
    best_quiz_accuracy = models.FloatField(default=0.0)
    avg_quiz_accuracy = models.FloatField(default=0.0)
    verified_signs_count = models.PositiveIntegerField(default=0)
    last_active_date = models.DateField(null=True, blank=True)
    show_on_leaderboard = models.BooleanField(default=True)
    dpdp_consent_accepted = models.BooleanField(default=False)
    is_demo_peer = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-xp_points", "-lessons_completed_count", "display_name"]

    def __str__(self) -> str:
        return f"{self.display_name} ({self.xp_points} XP)"


class UserLessonProgress(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="lesson_progress",
    )
    lesson = models.ForeignKey(SignLesson, on_delete=models.CASCADE, related_name="user_progress")
    completed = models.BooleanField(default=False)
    practice_count = models.PositiveIntegerField(default=0)
    best_confidence = models.FloatField(default=0.0)
    quiz_missed_count = models.PositiveIntegerField(default=0)
    quiz_correct_count = models.PositiveIntegerField(default=0)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ("user", "lesson")


class MilestoneUnlock(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="milestones",
    )
    code = models.CharField(max_length=48)
    title = models.CharField(max_length=96)
    xp_reward = models.PositiveIntegerField(default=100)
    unlocked_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ("user", "code")
        ordering = ["-unlocked_at"]


class RecognitionLog(models.Model):
    SOURCE_CHOICES = [
        ("webcam", "Live Webcam"),
        ("upload", "Photo Upload"),
        ("sample", "Gesture Test Bench"),
    ]

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="recognition_logs",
    )
    predicted_slug = models.CharField(max_length=64, db_index=True)
    predicted_label = models.CharField(max_length=80)
    target_slug = models.CharField(max_length=64, blank=True, default="")
    matched_target = models.BooleanField(default=False)
    confidence = models.FloatField()
    latency_ms = models.FloatField(default=0.0)
    source = models.CharField(max_length=16, choices=SOURCE_CHOICES, default="webcam")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.predicted_label} ({self.confidence:.1f}%)"


class QuizAttempt(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="quiz_attempts",
    )
    score = models.PositiveIntegerField()
    total_questions = models.PositiveIntegerField()
    accuracy_pct = models.FloatField()
    category_filter = models.CharField(max_length=24, default="all")
    is_personalized = models.BooleanField(default=False)
    missed_slugs = models.CharField(max_length=255, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"Quiz {self.score}/{self.total_questions} ({self.accuracy_pct:.0f}%)"


class NotificationPreference(models.Model):
    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="notification_pref",
    )
    browser_push_enabled = models.BooleanField(default=False)
    daily_reminders = models.BooleanField(default=True)
    milestone_alerts = models.BooleanField(default=True)
    leaderboard_alerts = models.BooleanField(default=True)
    personalized_quiz_alerts = models.BooleanField(default=True)
    reminder_hour_utc = models.PositiveSmallIntegerField(default=14)
    updated_at = models.DateTimeField(auto_now=True)


class PushSubscription(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="push_subscriptions",
    )
    endpoint = models.URLField(max_length=500)
    p256dh = models.CharField(max_length=255, blank=True, default="")
    auth = models.CharField(max_length=255, blank=True, default="")
    browser_label = models.CharField(max_length=80, blank=True, default="Web Browser")
    active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]


class EngagementNotification(models.Model):
    KIND_CHOICES = [
        ("milestone", "Milestone"),
        ("reminder", "Practice Reminder"),
        ("leaderboard", "Leaderboard"),
        ("quiz", "Personalized Quiz"),
    ]

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="engagement_notifications",
    )
    kind = models.CharField(max_length=24, choices=KIND_CHOICES, default="reminder")
    title = models.CharField(max_length=120)
    body = models.TextField()
    action_url = models.CharField(max_length=160, default="/dashboard/")
    is_read = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
