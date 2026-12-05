"""Domain services for MudraLab ISL curriculum, milestones, adaptive quizzes, leaderboard, and notifications."""

from __future__ import annotations

import random
import threading
from datetime import timedelta
from typing import Dict, List, Optional, Tuple

from django.contrib.auth import get_user_model
from django.db import transaction
from django.db.models import Avg, Count, Max
from django.utils import timezone

from academy.models import (
    EngagementNotification,
    LearnerProfile,
    MilestoneUnlock,
    NotificationPreference,
    QuizAttempt,
    RecognitionLog,
    SignLesson,
    UserLessonProgress,
)
from src.config import ISL_SIGNS, SIGN_BY_SLUG, TUTORIAL_FRAME_COUNT
from src.kaggle_isl import get_lesson_real_photo_sequence
from src.modeling.predict import load_training_metrics

User = get_user_model()
_CURRICULUM_SYNC_LOCK = threading.Lock()

CATEGORY_META = {
    "all": {"label": "All Signs", "description": "Complete 48-sign Indian Sign Language curriculum (Everyday Words, A–Z, and 1–9)."},
    "greeting": {
        "label": "Everyday Words",
        "description": "Essential conversational Indian Sign Language greetings, polite requests, and daily words.",
    },
    "alphabet": {
        "label": "Alphabet A–Z",
        "description": "Complete 26-letter Indian Sign Language manual alphabet with real multi-angle photo tutorials.",
    },
    "number": {
        "label": "Numbers 1–9",
        "description": "Clear finger-counting signs from 1 through 9 with multi-angle visual guides.",
    },
}

MILESTONE_CATALOG = [
    {
        "code": "first_sign",
        "title": "First Sign Mastered",
        "description": "Complete your first interactive Indian Sign Language video tutorial.",
        "xp_reward": 100,
        "target": 1,
        "metric": "lessons_completed",
    },
    {
        "code": "greetings_track",
        "title": "Everyday Conversationalist",
        "description": "Complete at least 5 signs in the Everyday Words track.",
        "xp_reward": 150,
        "target": 5,
        "metric": "greetings_completed",
    },
    {
        "code": "tensorflow_verified",
        "title": "Live Camera Signer",
        "description": "Verify 3 hand signs clearly using the live camera practice.",
        "xp_reward": 150,
        "target": 3,
        "metric": "verified_signs",
    },
    {
        "code": "quiz_ace",
        "title": "Sharp Eye Assessment",
        "description": "Score 80% or higher on a visual ISL comprehension quiz.",
        "xp_reward": 150,
        "target": 80,
        "metric": "best_quiz_accuracy",
    },
    {
        "code": "fingerspeller",
        "title": "A–Z Fingerspeller",
        "description": "Complete at least 8 Alphabet A–Z lessons including two-handed forms.",
        "xp_reward": 200,
        "target": 8,
        "metric": "alphabets_completed",
    },
    {
        "code": "isl_graduate",
        "title": "ISL Academy Scholar",
        "description": f"Master all {len(ISL_SIGNS)} Indian Sign Language signs across everyday words, A–Z, and 1–9.",
        "xp_reward": 500,
        "target": len(ISL_SIGNS),
        "metric": "lessons_completed",
    },
]

_LESSON_SYNC_FIELDS = (
    "label",
    "short_code",
    "category",
    "devanagari",
    "pronunciation",
    "difficulty",
    "handedness",
    "duration_sec",
    "summary",
    "display_order",
)


def _lesson_payload_matches(existing_row: dict, spec, idx: int) -> bool:
    return (
        existing_row["label"] == spec.label
        and existing_row["short_code"] == spec.short_code
        and existing_row["category"] == spec.category
        and existing_row["devanagari"] == spec.devanagari
        and existing_row["pronunciation"] == spec.pronunciation
        and existing_row["difficulty"] == spec.difficulty
        and existing_row["handedness"] == spec.handedness
        and existing_row["duration_sec"] == spec.duration_sec
        and existing_row["summary"] == spec.summary
        and existing_row["display_order"] == idx
    )


def sync_curriculum_lessons() -> None:
    """Ensure all 48 ISL lessons exist in the database without writing when already up-to-date."""
    existing_rows = {
        row["slug"]: row
        for row in SignLesson.objects.values("slug", *_LESSON_SYNC_FIELDS)
    }
    if len(existing_rows) >= len(ISL_SIGNS) and all(
        spec.slug in existing_rows and _lesson_payload_matches(existing_rows[spec.slug], spec, idx)
        for idx, spec in enumerate(ISL_SIGNS, start=1)
    ):
        return

    with _CURRICULUM_SYNC_LOCK:
        existing_objs = SignLesson.objects.in_bulk(field_name="slug")
        to_create: List[SignLesson] = []
        to_update: List[SignLesson] = []

        for idx, spec in enumerate(ISL_SIGNS, start=1):
            defaults = {
                "label": spec.label,
                "short_code": spec.short_code,
                "category": spec.category,
                "devanagari": spec.devanagari,
                "pronunciation": spec.pronunciation,
                "difficulty": spec.difficulty,
                "handedness": spec.handedness,
                "duration_sec": spec.duration_sec,
                "summary": spec.summary,
                "display_order": idx,
            }
            obj = existing_objs.get(spec.slug)
            if obj is None:
                to_create.append(SignLesson(slug=spec.slug, **defaults))
            else:
                changed = False
                for field, value in defaults.items():
                    if getattr(obj, field) != value:
                        setattr(obj, field, value)
                        changed = True
                if changed:
                    to_update.append(obj)

        if not to_create and not to_update:
            return

        with transaction.atomic():
            if to_create:
                SignLesson.objects.bulk_create(to_create, ignore_conflicts=True)
            if to_update:
                SignLesson.objects.bulk_update(to_update, list(_LESSON_SYNC_FIELDS))


def ensure_learner_profile(user, display_name: str = "", auth_provider: str = "local", provider_subject: str = "") -> LearnerProfile:
    """Ensure every authenticated Django User has a LearnerProfile, NotificationPreference, and welcome notification."""
    name = (display_name or user.get_full_name() or user.username).strip()[:80]
    profile, created = LearnerProfile.objects.get_or_create(
        user=user,
        defaults={
            "display_name": name,
            "auth_provider": auth_provider,
            "provider_subject": provider_subject,
            "last_active_date": timezone.now().date(),
        },
    )
    NotificationPreference.objects.get_or_create(user=user)
    if created:
        EngagementNotification.objects.create(
            user=user,
            kind="reminder",
            title="Welcome to MudraLab",
            body="Finish your first video lesson or practice a sign with your camera to unlock your first milestone (+100 XP).",
            action_url="/lessons/namaste/",
        )
    return profile


def _touch_streak(profile: LearnerProfile) -> None:
    today = timezone.now().date()
    if profile.last_active_date is None:
        profile.current_streak = 1
    elif profile.last_active_date == today:
        pass
    elif profile.last_active_date == today - timedelta(days=1):
        profile.current_streak += 1
    else:
        profile.current_streak = 1
    if profile.current_streak > profile.longest_streak:
        profile.longest_streak = profile.current_streak
    profile.last_active_date = today


def recompute_learner_gamification(user) -> Tuple[LearnerProfile, List[MilestoneUnlock]]:
    """Recalculate XP, milestones, streak, and quiz/lesson stats for a signed-in learner."""
    profile = ensure_learner_profile(user)
    _touch_streak(profile)

    completed_qs = UserLessonProgress.objects.filter(user=user, completed=True).select_related("lesson")
    completed_count = completed_qs.count()
    greetings_done = completed_qs.filter(lesson__category="greeting").count()
    alphabets_done = completed_qs.filter(lesson__category="alphabet").count()

    verified_count = RecognitionLog.objects.filter(user=user, confidence__gte=80.0).count()
    quiz_stats = QuizAttempt.objects.filter(user=user).aggregate(
        best=Max("accuracy_pct"),
        avg=Avg("accuracy_pct"),
        correct_total=Count("id"),
    )
    best_quiz = round(float(quiz_stats["best"] or 0.0), 1)
    avg_quiz = round(float(quiz_stats["avg"] or 0.0), 1)
    total_quiz_correct = sum(QuizAttempt.objects.filter(user=user).values_list("score", flat=True))

    metric_values = {
        "lessons_completed": completed_count,
        "greetings_completed": greetings_done,
        "alphabets_completed": alphabets_done,
        "verified_signs": verified_count,
        "best_quiz_accuracy": best_quiz,
    }

    newly_unlocked: List[MilestoneUnlock] = []
    existing_codes = set(MilestoneUnlock.objects.filter(user=user).values_list("code", flat=True))
    pref = NotificationPreference.objects.filter(user=user).first()

    for spec in MILESTONE_CATALOG:
        code = spec["code"]
        val = metric_values.get(spec["metric"], 0)
        if val >= spec["target"] and code not in existing_codes:
            unlock = MilestoneUnlock.objects.create(
                user=user,
                code=code,
                title=spec["title"],
                xp_reward=spec["xp_reward"],
            )
            newly_unlocked.append(unlock)
            existing_codes.add(code)
            if not pref or pref.milestone_alerts:
                EngagementNotification.objects.create(
                    user=user,
                    kind="milestone",
                    title=f"Milestone Unlocked: {spec['title']}",
                    body=f"You earned +{spec['xp_reward']} XP — {spec['description']}",
                    action_url="/dashboard/",
                )

    milestone_xp = sum(MilestoneUnlock.objects.filter(user=user).values_list("xp_reward", flat=True))
    xp = (completed_count * 50) + (verified_count * 15) + (total_quiz_correct * 20) + milestone_xp

    profile.lessons_completed_count = completed_count
    profile.verified_signs_count = verified_count
    profile.best_quiz_accuracy = best_quiz
    profile.avg_quiz_accuracy = avg_quiz
    profile.xp_points = xp
    profile.save()
    return profile, newly_unlocked


def get_learner_milestones(user) -> List[Dict[str, object]]:
    """Return full milestone list with live progress bars and unlocked timestamps."""
    if user and user.is_authenticated:
        completed_qs = UserLessonProgress.objects.filter(user=user, completed=True).select_related("lesson")
        completed_count = completed_qs.count()
        greetings_done = completed_qs.filter(lesson__category="greeting").count()
        alphabets_done = completed_qs.filter(lesson__category="alphabet").count()
        verified_count = RecognitionLog.objects.filter(user=user, confidence__gte=80.0).count()
        best_quiz = round(float(QuizAttempt.objects.filter(user=user).aggregate(m=Max("accuracy_pct"))["m"] or 0.0), 1)
        unlocks = {m.code: m for m in MilestoneUnlock.objects.filter(user=user)}
    else:
        completed_count = SignLesson.objects.filter(completed=True).count()
        greetings_done = SignLesson.objects.filter(completed=True, category="greeting").count()
        alphabets_done = SignLesson.objects.filter(completed=True, category="alphabet").count()
        verified_count = RecognitionLog.objects.filter(confidence__gte=80.0).count()
        best_quiz = round(float(QuizAttempt.objects.aggregate(m=Max("accuracy_pct"))["m"] or 0.0), 1)
        unlocks = {}

    metric_values = {
        "lessons_completed": completed_count,
        "greetings_completed": greetings_done,
        "alphabets_completed": alphabets_done,
        "verified_signs": verified_count,
        "best_quiz_accuracy": best_quiz,
    }

    rows = []
    for spec in MILESTONE_CATALOG:
        cur = metric_values.get(spec["metric"], 0)
        target = spec["target"]
        pct = min(100, int(round((cur / target) * 100))) if target else 0
        unlock = unlocks.get(spec["code"])
        is_unlocked = bool(unlock) or (not (user and user.is_authenticated) and cur >= target)
        rows.append(
            {
                "code": spec["code"],
                "title": spec["title"],
                "description": spec["description"],
                "xp_reward": spec["xp_reward"],
                "current": int(cur) if spec["metric"] != "best_quiz_accuracy" else cur,
                "target": target,
                "unit": "%" if spec["metric"] == "best_quiz_accuracy" else "",
                "progress_pct": 100 if is_unlocked else pct,
                "unlocked": is_unlocked,
                "unlocked_at": unlock.unlocked_at if unlock else None,
            }
        )
    return rows


def get_personalized_focus_signs(user, limit: int = 5) -> List[Dict[str, object]]:
    """Rank ISL signs needing attention for a personalized adaptive quiz (missed > low confidence > uncompleted)."""
    sync_curriculum_lessons()
    lessons = list(SignLesson.objects.all())
    progress_map: Dict[int, UserLessonProgress] = {}
    if user and user.is_authenticated:
        for p in UserLessonProgress.objects.filter(user=user):
            progress_map[p.lesson_id] = p

    scored = []
    for lesson in lessons:
        p = progress_map.get(lesson.id)
        if p:
            completed = p.completed
            best_conf = p.best_confidence
            missed = p.quiz_missed_count
            practiced = p.practice_count
        else:
            completed = lesson.completed if not (user and user.is_authenticated) else False
            best_conf = lesson.best_confidence if not (user and user.is_authenticated) else 0.0
            missed = 0
            practiced = lesson.practice_count if not (user and user.is_authenticated) else 0

        priority = 0.0
        reason = "Recommended next foundation sign"
        if missed > 0:
            priority += 100.0 + (missed * 25.0)
            reason = f"Missed {missed} time(s) in recent quizzes"
        elif not completed and practiced == 0:
            priority += 65.0
            reason = "Not yet practiced or completed"
        elif best_conf < 85.0:
            priority += 50.0 + (85.0 - best_conf)
            reason = f"Needs a little more practice ({best_conf:.0f}% best match)" if best_conf > 0 else "Try practicing this sign with your camera"
        else:
            priority += 10.0
            reason = "Quick refresher"

        scored.append(
            {
                "lesson": lesson,
                "slug": lesson.slug,
                "label": lesson.label,
                "devanagari": lesson.devanagari,
                "category_label": CATEGORY_META[lesson.category]["label"],
                "priority": priority,
                "reason": reason,
                "best_confidence": round(best_conf, 1),
                "completed": completed,
                "preview_webp": f"/media-assets/tutorials/{lesson.slug}.webp",
            }
        )

    scored.sort(key=lambda x: (-x["priority"], x["lesson"].display_order))
    return scored[:limit]


def get_leaderboard(
    sort_by: str = "xp",
    current_user=None,
    timeframe: str = "all",
) -> Tuple[List[Dict[str, object]], Optional[int]]:
    """Build ranked leaderboard table across learners opting into public visibility (All-Time or Weekly)."""
    sync_curriculum_lessons()
    if timeframe not in ("all", "weekly"):
        timeframe = "all"

    order_map = {
        "xp": ["-xp_points", "-lessons_completed_count", "display_name"],
        "lessons": ["-lessons_completed_count", "-xp_points", "display_name"],
        "quiz": ["-avg_quiz_accuracy", "-best_quiz_accuracy", "-xp_points"],
        "streak": ["-current_streak", "-xp_points", "display_name"],
    }
    ordering = order_map.get(sort_by, order_map["xp"])
    profiles = list(
        LearnerProfile.objects.filter(show_on_leaderboard=True, is_demo_peer=False)
        .select_related("user")
        .order_by(*ordering)
    )

    week_ago = timezone.now() - timedelta(days=7)
    rows = []
    for prof in profiles:
        is_me = bool(current_user and current_user.is_authenticated and prof.user_id == current_user.id)
        if timeframe == "weekly":
            weekly_lessons = UserLessonProgress.objects.filter(
                user=prof.user, completed=True, updated_at__gte=week_ago
            ).count()
            weekly_verified = RecognitionLog.objects.filter(
                user=prof.user, confidence__gte=80.0, created_at__gte=week_ago
            ).count()
            weekly_quiz_correct = sum(
                QuizAttempt.objects.filter(user=prof.user, created_at__gte=week_ago).values_list("score", flat=True)
            )
            weekly_milestones = sum(
                MilestoneUnlock.objects.filter(user=prof.user, unlocked_at__gte=week_ago).values_list(
                    "xp_reward", flat=True
                )
            )
            weekly_xp = (weekly_lessons * 50) + (weekly_verified * 15) + (weekly_quiz_correct * 20) + weekly_milestones
            xp_val = weekly_xp
            lessons_val = weekly_lessons
            verified_val = weekly_verified
        else:
            xp_val = prof.xp_points
            lessons_val = prof.lessons_completed_count
            verified_val = prof.verified_signs_count

        rows.append(
            {
                "rank": 0,
                "display_name": prof.display_name,
                "city": prof.city or "India",
                "auth_provider": prof.auth_provider.title(),
                "xp_points": xp_val,
                "xp_fmt": f"{xp_val:,}",
                "lessons_completed": lessons_val,
                "avg_quiz_accuracy": round(prof.avg_quiz_accuracy, 1),
                "current_streak": prof.current_streak,
                "verified_signs": verified_val,
                "is_current_user": is_me,
            }
        )

    if timeframe == "weekly":
        sort_key_map = {
            "xp": lambda r: (-r["xp_points"], -r["lessons_completed"], r["display_name"]),
            "lessons": lambda r: (-r["lessons_completed"], -r["xp_points"], r["display_name"]),
            "quiz": lambda r: (-r["avg_quiz_accuracy"], -r["xp_points"], r["display_name"]),
            "streak": lambda r: (-r["current_streak"], -r["xp_points"], r["display_name"]),
        }
        rows.sort(key=sort_key_map.get(sort_by, sort_key_map["xp"]))

    current_rank = None
    for idx, row in enumerate(rows, start=1):
        row["rank"] = idx
        if row["is_current_user"]:
            current_rank = idx
    return rows, current_rank


def enrich_lesson(lesson: SignLesson, user=None) -> Dict[str, object]:
    """Combine persisted progress (per-user when signed in) with static pedagogical metadata."""
    spec = SIGN_BY_SLUG[lesson.slug]
    real_sequence = get_lesson_real_photo_sequence(lesson.slug)
    if real_sequence:
        frames = real_sequence
        is_real_photo_sequence = True
    else:
        frames = [f"/media-assets/tutorials/{lesson.slug}/frame_{i:02d}.png" for i in range(TUTORIAL_FRAME_COUNT)]
        is_real_photo_sequence = False

    completed = lesson.completed
    practice_count = lesson.practice_count
    best_confidence = lesson.best_confidence
    if user and user.is_authenticated:
        prog = UserLessonProgress.objects.filter(user=user, lesson=lesson).first()
        if prog:
            completed = prog.completed
            practice_count = prog.practice_count
            best_confidence = prog.best_confidence
        else:
            completed = False
            practice_count = 0
            best_confidence = 0.0

    safe_embed_url = ""
    raw_video = (lesson.video_url or "").strip()
    if raw_video.startswith("https://www.youtube.com/embed/") or raw_video.startswith("https://www.youtube-nocookie.com/embed/"):
        safe_embed_url = raw_video

    return {
        "lesson": lesson,
        "slug": lesson.slug,
        "label": lesson.label,
        "short_code": lesson.short_code,
        "category": lesson.category,
        "category_label": CATEGORY_META.get(lesson.category, {}).get("label", lesson.category.title()),
        "devanagari": lesson.devanagari,
        "pronunciation": lesson.pronunciation,
        "difficulty": lesson.difficulty,
        "handedness": lesson.handedness,
        "duration_sec": lesson.duration_sec,
        "video_url": safe_embed_url,
        "summary": lesson.summary,
        "completed": completed,
        "practice_count": practice_count,
        "best_confidence": round(best_confidence, 1),
        "posture_steps": list(spec.posture_steps),
        "common_mistake": spec.common_mistake,
        "cultural_note": spec.cultural_note,
        "preview_webp": f"/media-assets/tutorials/{lesson.slug}.webp",
        "sample_png": f"/media-assets/samples/{lesson.slug}.png",
        "frames": frames,
        "frame_count": len(frames),
        "is_real_photo_sequence": is_real_photo_sequence,
    }


def get_progress_overview(user=None) -> Dict[str, object]:
    """Compute live learner and model summary KPIs from SQLite + TensorFlow metrics."""
    sync_curriculum_lessons()
    total_lessons = SignLesson.objects.count()
    if user and user.is_authenticated:
        completed_lessons = UserLessonProgress.objects.filter(user=user, completed=True).count()
        rec_qs = RecognitionLog.objects.filter(user=user)
        quiz_qs = QuizAttempt.objects.filter(user=user)
    else:
        completed_lessons = 0
        rec_qs = RecognitionLog.objects.none()
        quiz_qs = QuizAttempt.objects.none()

    completion_pct = round((completed_lessons / total_lessons) * 100) if total_lessons else 0
    rec_agg = rec_qs.aggregate(total=Count("id"), avg_conf=Avg("confidence"), avg_latency=Avg("latency_ms"))
    quiz_agg = quiz_qs.aggregate(total=Count("id"), best_acc=Max("accuracy_pct"))
    metrics = load_training_metrics()

    return {
        "total_lessons": total_lessons,
        "completed_lessons": completed_lessons,
        "completion_pct": completion_pct,
        "total_recognitions": rec_agg["total"] or 0,
        "avg_confidence": round(rec_agg["avg_conf"] or 0.0, 1),
        "avg_latency_ms": round(rec_agg["avg_latency"] or 0.0, 1),
        "quiz_attempts": quiz_agg["total"] or 0,
        "best_quiz_pct": round(quiz_agg["best_acc"] or 0.0, 1),
        "model_test_accuracy": metrics.get("test_accuracy", 0.0),
        "model_macro_f1": metrics.get("macro_f1", 0.0),
        "model_params": metrics.get("total_params", 0),
        "model_params_fmt": f"{int(metrics.get('total_params', 0)):,}",
        "tensorflow_version": metrics.get("tensorflow_version", "2.x"),
    }


def record_recognition_result(result: Dict[str, object], source: str, user=None) -> RecognitionLog:
    """Persist a TensorFlow inference event, update lesson stats, and recompute gamification if signed in."""
    auth_user = user if (user and user.is_authenticated) else None
    log = RecognitionLog.objects.create(
        user=auth_user,
        predicted_slug=str(result["predicted_slug"]),
        predicted_label=str(result["predicted_label"]),
        target_slug=str(result.get("target_slug") or ""),
        matched_target=bool(result.get("matched_target", False)),
        confidence=float(result["confidence"]),
        latency_ms=float(result.get("latency_ms", 0.0)),
        source=source if source in ("webcam", "upload", "sample") else "webcam",
    )

    lesson = SignLesson.objects.filter(slug=log.predicted_slug).first()
    if lesson:
        lesson.practice_count += 1
        if log.confidence > lesson.best_confidence:
            lesson.best_confidence = log.confidence
        lesson.last_practiced_at = timezone.now()
        lesson.save(update_fields=["practice_count", "best_confidence", "last_practiced_at"])

        if auth_user:
            prog, _ = UserLessonProgress.objects.get_or_create(user=auth_user, lesson=lesson)
            prog.practice_count += 1
            if log.confidence > prog.best_confidence:
                prog.best_confidence = log.confidence
            prog.save(update_fields=["practice_count", "best_confidence", "updated_at"])

    if auth_user:
        recompute_learner_gamification(auth_user)
    return log


def build_quiz_questions(
    category: str = "all",
    count: int = 5,
    seed: Optional[int] = None,
    personalized_user=None,
) -> List[Dict[str, object]]:
    """Generate visual ISL quiz questions — either topic-based or adaptively personalized to learner weak spots."""
    rng = random.Random(seed)

    if personalized_user is not None:
        focus = get_personalized_focus_signs(personalized_user, limit=count)
        chosen = [SIGN_BY_SLUG[str(item["slug"])] for item in focus]
        reason_map = {str(item["slug"]): str(item["reason"]) for item in focus}
    else:
        pool = [s for s in ISL_SIGNS if category == "all" or s.category == category]
        if len(pool) < 4:
            pool = list(ISL_SIGNS)
        chosen = rng.sample(pool, k=min(count, len(pool)))
        reason_map = {}

    questions: List[Dict[str, object]] = []
    for idx, correct in enumerate(chosen, start=1):
        distractors = [s for s in ISL_SIGNS if s.slug != correct.slug]
        same_cat = [s for s in distractors if s.category == correct.category]
        other_cat = [s for s in distractors if s.category != correct.category]
        picks = rng.sample(same_cat, k=min(2, len(same_cat)))
        remaining = 3 - len(picks)
        if remaining > 0:
            picks += rng.sample(other_cat, k=min(remaining, len(other_cat)))

        options = [correct] + picks
        rng.shuffle(options)
        questions.append(
            {
                "index": idx,
                "slug": correct.slug,
                "correct_label": correct.label,
                "devanagari": correct.devanagari,
                "category": CATEGORY_META[correct.category]["label"],
                "handedness": correct.handedness,
                "image_url": f"/media-assets/tutorials/{correct.slug}.webp",
                "hint": correct.posture_steps[0],
                "focus_reason": reason_map.get(correct.slug, ""),
                "options": [
                    {"slug": opt.slug, "label": opt.label, "devanagari": opt.devanagari}
                    for opt in options
                ],
            }
        )
    return questions


def grade_quiz_submission(
    questions: List[Dict[str, object]],
    submitted_answers: Dict[str, str],
    category: str = "all",
    user=None,
    is_personalized: bool = False,
) -> Dict[str, object]:
    """Grade quiz on server, persist QuizAttempt + per-sign mastery stats, and award XP & milestones."""
    auth_user = user if (user and user.is_authenticated) else None
    results = []
    score = 0
    missed_slugs = []

    for q in questions:
        key = f"q_{q['index']}"
        selected_slug = submitted_answers.get(key, "")
        correct_slug = str(q["slug"])
        is_correct = selected_slug == correct_slug
        if is_correct:
            score += 1
        else:
            missed_slugs.append(correct_slug)

        if auth_user:
            lesson = SignLesson.objects.filter(slug=correct_slug).first()
            if lesson:
                prog, _ = UserLessonProgress.objects.get_or_create(user=auth_user, lesson=lesson)
                if is_correct:
                    prog.quiz_correct_count += 1
                else:
                    prog.quiz_missed_count += 1
                prog.save(update_fields=["quiz_correct_count", "quiz_missed_count", "updated_at"])

        selected_spec = SIGN_BY_SLUG.get(selected_slug)
        results.append(
            {
                "index": q["index"],
                "slug": correct_slug,
                "correct_label": q["correct_label"],
                "devanagari": q["devanagari"],
                "image_url": q["image_url"],
                "selected_slug": selected_slug,
                "selected_label": selected_spec.label if selected_spec else "Not answered",
                "is_correct": is_correct,
                "summary": SIGN_BY_SLUG[correct_slug].summary,
            }
        )

    total = len(questions)
    accuracy_pct = round((score / total) * 100.0, 1) if total else 0.0
    attempt = QuizAttempt.objects.create(
        user=auth_user,
        score=score,
        total_questions=total,
        accuracy_pct=accuracy_pct,
        category_filter="personalized" if is_personalized else category,
        is_personalized=is_personalized,
        missed_slugs=",".join(missed_slugs),
    )

    xp_earned = score * 20
    if auth_user:
        recompute_learner_gamification(auth_user)
        pref = NotificationPreference.objects.filter(user=auth_user).first()
        if not pref or pref.personalized_quiz_alerts:
            EngagementNotification.objects.create(
                user=auth_user,
                kind="quiz",
                title=f"Assessment Complete: {score}/{total} ({accuracy_pct:.0f}%)",
                body=(
                    f"You earned +{xp_earned} XP. "
                    + (
                        "A new personalized refresher quiz is ready for the signs you missed."
                        if missed_slugs
                        else "Flawless score—try raising your live webcam recognition streak next."
                    )
                ),
                action_url="/quiz/?mode=personalized",
            )

    return {
        "attempt": attempt,
        "score": score,
        "total": total,
        "accuracy_pct": accuracy_pct,
        "xp_earned": xp_earned,
        "is_personalized": is_personalized,
        "items": results,
    }
