"""Django views, Firebase/Firestore auth endpoints, dashboard, leaderboard, push notifications, and TensorFlow recognition API."""

from __future__ import annotations

import base64
import json
import re
from functools import wraps
from typing import Optional
from urllib.parse import urlparse

from django.conf import settings
from django.contrib.auth import get_user_model, login, logout
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.db.models import Q
from django.http import FileResponse, Http404, HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from academy.firebase_auth import load_firebase_applet_config, verify_firebase_id_token
from academy.models import (
    EngagementNotification,
    LearnerProfile,
    NotificationPreference,
    PushSubscription,
    QuizAttempt,
    RecognitionLog,
    SignLesson,
    UserLessonProgress,
)
from academy.services import (
    CATEGORY_META,
    build_quiz_questions,
    enrich_lesson,
    ensure_learner_profile,
    get_leaderboard,
    get_learner_milestones,
    get_personalized_focus_signs,
    get_progress_overview,
    grade_quiz_submission,
    recompute_learner_gamification,
    record_recognition_result,
    sync_curriculum_lessons,
)
from src.config import FIGURES_DIR, PROCESSED_DATA_DIR, PROJ_ROOT, SIGN_BY_SLUG
from src.kaggle_isl import (
    INCLUDE_WORDS_DIR,
    KAGGLE_ISL_DIR,
    get_kaggle_isl_catalog,
    get_kaggle_samples_for_lesson,
    get_kaggle_sign_detail,
)
from src.landmarks import (
    DEFAULT_CSV_PATH,
    DEFAULT_META_PATH,
    LandmarkRecognizer,
    append_landmark_samples,
    ensure_seed_landmarks_dataset,
    get_landmark_dataset_summary,
    synthesize_sign_landmarks,
)
from src.modeling.predict import ISLRecognizer, load_training_metrics

User = get_user_model()
GENERATED_IMAGES_DIR = PROJ_ROOT / "src" / "assets" / "images"
SIGNER_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{2,36}$")


def _find_studio_image(prefix: str) -> Optional[str]:
    if not GENERATED_IMAGES_DIR.exists():
        return None
    matches = sorted(GENERATED_IMAGES_DIR.glob(f"{prefix}_*.jpg"))
    if matches:
        return f"/media-assets/studio/{matches[-1].name}"
    return None


def _safe_next_url(raw_next: str, fallback: str = "/dashboard/") -> str:
    """Allow only relative internal application paths to prevent open redirects."""
    candidate = str(raw_next or "").strip()
    if (
        candidate
        and candidate.startswith("/")
        and not candidate.startswith("//")
        and "\\" not in candidate
        and "://" not in candidate
    ):
        return candidate
    return fallback


def _signin_notice_for_next(next_path: str) -> str:
    """Return a friendly, plain-language prompt explaining why sign-in was requested."""
    if not next_path:
        return ""
    if next_path.startswith("/lessons"):
        return "Sign in with Google to open the 48 video lessons and track your progress."
    if next_path.startswith("/recognize"):
        return "Sign in with Google to use Live Camera Practice and earn sign-mastery XP."
    if next_path.startswith("/quiz"):
        return "Sign in with Google to take interactive ISL quizzes and save your scores."
    if next_path.startswith("/leaderboard"):
        return "Sign in with Google to view the community leaderboard and track your rank."
    if next_path.startswith("/dashboard"):
        return "Sign in with Google to open your personal learning dashboard and milestones."
    return "Sign in with Google to access MudraLab's interactive learning features."


def api_login_required(view_func):
    """Return HTTP 401 JSON when an unauthenticated caller hits a protected API endpoint."""

    @wraps(view_func)
    def _wrapped(request: HttpRequest, *args, **kwargs):
        if not request.user.is_authenticated:
            return JsonResponse({"error": "Please sign in to access this feature."}, status=401)
        return view_func(request, *args, **kwargs)

    return _wrapped


@require_GET
def home(request: HttpRequest) -> HttpResponse:
    overview = get_progress_overview(request.user)
    lessons = list(SignLesson.objects.all())
    featured_slugs = ["namaste", "letter-a", "number-7"]
    featured = [enrich_lesson(l, request.user) for l in lessons if l.slug in featured_slugs]
    featured.sort(key=lambda item: featured_slugs.index(str(item["slug"])))

    enriched_all = [enrich_lesson(l, request.user) for l in lessons]
    tracks = [
        {
            "key": "greeting",
            "title": "Everyday Words & Greetings",
            "count": sum(1 for l in enriched_all if l["category"] == "greeting"),
            "completed": sum(1 for l in enriched_all if l["category"] == "greeting" and l["completed"]),
            "description": "Master respectful greetings, polite requests, and daily words like Water, Food, Family, and Friend.",
            "image": _find_studio_image("lesson_greetings_studio"),
            "sample_sign": "namaste",
        },
        {
            "key": "alphabet",
            "title": "Complete Manual Alphabet (A–Z)",
            "count": sum(1 for l in enriched_all if l["category"] == "alphabet"),
            "completed": sum(1 for l in enriched_all if l["category"] == "alphabet" and l["completed"]),
            "description": "Learn all 26 Indian Sign Language letters with real multi-angle photo tutorials for two-handed and one-handed shapes.",
            "image": "/media-assets/tutorials/letter-a.webp",
            "sample_sign": "letter-a",
        },
        {
            "key": "number",
            "title": "Counting & Numbers (1–9)",
            "count": sum(1 for l in enriched_all if l["category"] == "number"),
            "completed": sum(1 for l in enriched_all if l["category"] == "number" and l["completed"]),
            "description": "Practice clean finger counting from 1 through 9 with multi-angle hand views and live camera coaching.",
            "image": _find_studio_image("lesson_numbers_practice"),
            "sample_sign": "number-3",
        },
    ]

    top_learners, user_rank = get_leaderboard(sort_by="xp", current_user=request.user)
    context = {
        "active_nav": "home",
        "overview": overview,
        "featured_lessons": featured,
        "tracks": tracks,
        "top_learners": top_learners[:5],
        "user_rank": user_rank,
        "hero_image": _find_studio_image("hero_isl_instructor"),
    }
    return render(request, "academy/home.html", context)


@login_required
@require_GET
def dashboard(request: HttpRequest) -> HttpResponse:
    """Minimal, calm learner dashboard focused on active progress, next 3 signs, and top milestones."""
    sync_curriculum_lessons()
    overview = get_progress_overview(request.user)
    milestones = get_learner_milestones(request.user)
    unlocked_count = sum(1 for m in milestones if m["unlocked"])
    # Prioritize up to 3 active/next milestones so the main dashboard stays calm and scannable
    ordered_milestones = sorted(milestones, key=lambda m: (bool(m["unlocked"]), -int(m["progress_pct"])))
    primary_milestones = ordered_milestones[:3]
    remaining_milestones = ordered_milestones[3:]
    focus_signs = get_personalized_focus_signs(request.user, limit=3)

    lessons = [enrich_lesson(l, request.user) for l in SignLesson.objects.all()]
    category_progress = []
    for key in ("greeting", "alphabet", "number"):
        cat_items = [l for l in lessons if l["category"] == key]
        done = sum(1 for l in cat_items if l["completed"])
        total = len(cat_items)
        category_progress.append(
            {
                "key": key,
                "label": CATEGORY_META[key]["label"],
                "completed": done,
                "total": total,
                "pct": int(round((done / total) * 100)) if total else 0,
            }
        )

    profile, _ = recompute_learner_gamification(request.user)
    _, user_rank = get_leaderboard(sort_by="xp", current_user=request.user)
    unread_reminders = EngagementNotification.objects.filter(user=request.user, is_read=False).count()

    context = {
        "active_nav": "dashboard",
        "overview": overview,
        "profile": profile,
        "user_rank": user_rank,
        "milestones": milestones,
        "primary_milestones": primary_milestones,
        "remaining_milestones": remaining_milestones,
        "unlocked_count": unlocked_count,
        "total_milestones": len(milestones),
        "category_progress": category_progress,
        "focus_signs": focus_signs,
        "unread_reminders": unread_reminders,
    }
    return render(request, "academy/dashboard.html", context)


@login_required
@require_GET
def leaderboard_view(request: HttpRequest) -> HttpResponse:
    sort_by = request.GET.get("sort", "xp")
    if sort_by not in ("xp", "lessons", "quiz", "streak"):
        sort_by = "xp"
    timeframe = request.GET.get("timeframe", "all")
    if timeframe not in ("all", "weekly"):
        timeframe = "all"
    rows, current_rank = get_leaderboard(sort_by=sort_by, current_user=request.user, timeframe=timeframe)
    profile = LearnerProfile.objects.filter(user=request.user).first()
    total_lessons = SignLesson.objects.count()

    context = {
        "active_nav": "leaderboard",
        "sort_by": sort_by,
        "timeframe": timeframe,
        "rows": rows,
        "current_rank": current_rank,
        "profile": profile,
        "total_learners": len(rows),
        "total_lessons": total_lessons,
    }
    return render(request, "academy/leaderboard.html", context)


@require_GET
def account_view(request: HttpRequest) -> HttpResponse:
    """Firebase Authentication, profile privacy settings, and Practice Reminders hub."""
    sync_curriculum_lessons()
    active_tab = request.GET.get("tab", "signin")
    if active_tab not in ("signin", "register"):
        active_tab = "signin"

    raw_next = request.GET.get("next", "").strip()
    next_url = _safe_next_url(raw_next, fallback="/dashboard/")
    signin_notice = _signin_notice_for_next(raw_next) if (raw_next and not request.user.is_authenticated) else ""

    profile = None
    notif_pref = None
    notifications = []
    push_sub_count = 0
    if request.user.is_authenticated:
        profile = ensure_learner_profile(request.user)
        notif_pref, _ = NotificationPreference.objects.get_or_create(user=request.user)
        notifications = list(EngagementNotification.objects.filter(user=request.user)[:6])
        push_sub_count = PushSubscription.objects.filter(user=request.user, active=True).count()

    firebase_cfg = load_firebase_applet_config()
    context = {
        "active_nav": "account",
        "active_tab": active_tab,
        "profile": profile,
        "next_url": next_url,
        "signin_notice": signin_notice,
        "notif_pref": notif_pref,
        "notifications": notifications,
        "push_sub_count": push_sub_count,
        "firebase_ready": bool(firebase_cfg.get("projectId") and firebase_cfg.get("apiKey")),
        "firebase_project_id": firebase_cfg.get("projectId", ""),
    }
    return render(request, "academy/account.html", context)


@require_POST
def account_logout(request: HttpRequest) -> HttpResponse:
    logout(request)
    return redirect("home")


@login_required
@require_POST
def update_privacy_settings(request: HttpRequest) -> HttpResponse:
    """Sync signed-in learner's Firestore display name, city, and leaderboard visibility to Django."""
    profile = ensure_learner_profile(request.user)
    display_name = request.POST.get("display_name", "").strip()
    city = request.POST.get("city", "").strip()
    if display_name:
        profile.display_name = display_name[:80]
    if city:
        profile.city = city[:64]
    profile.show_on_leaderboard = request.POST.get("show_on_leaderboard") == "on"
    profile.dpdp_consent_accepted = True
    profile.save(update_fields=["display_name", "city", "show_on_leaderboard", "dpdp_consent_accepted"])
    return redirect("account")


@require_GET
def api_firebase_config(request: HttpRequest) -> JsonResponse:
    """Serve public Firebase Web SDK configuration from firebase-applet-config.json."""
    cfg = load_firebase_applet_config()
    if not cfg.get("projectId"):
        return JsonResponse({"error": "Firebase configuration not configured yet."}, status=503)
    return JsonResponse(cfg)


@require_POST
def api_firebase_session(request: HttpRequest) -> JsonResponse:
    """Verify Firebase Auth ID token server-side and sync the Firestore account into a Django session."""
    sync_curriculum_lessons()
    try:
        payload = json.loads(request.body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return JsonResponse({"error": "Invalid JSON payload."}, status=400)

    id_token = str(payload.get("idToken") or "").strip()
    identity, err = verify_firebase_id_token(id_token)
    if err or not identity:
        return JsonResponse({"error": err or "Invalid Firebase authentication token."}, status=401)

    uid = str(identity["uid"])
    email = str(identity["email"])
    display_name = str(payload.get("displayName") or identity["display_name"] or "ISL Learner").strip()[:80]
    city = str(payload.get("city") or "India").strip()[:64] or "India"
    show_on_leaderboard = bool(payload.get("showOnLeaderboard", True))
    dpdp_consent = bool(payload.get("dpdpConsentAccepted", True))

    with transaction.atomic():
        existing_profile = (
            LearnerProfile.objects.filter(auth_provider="firebase", provider_subject=uid)
            .select_related("user")
            .first()
        )

        if existing_profile:
            user = existing_profile.user
            if email and user.email != email:
                user.email = email
                user.save(update_fields=["email"])
            existing_profile.display_name = display_name or existing_profile.display_name
            existing_profile.city = city or existing_profile.city
            existing_profile.show_on_leaderboard = show_on_leaderboard
            existing_profile.dpdp_consent_accepted = dpdp_consent
            existing_profile.save(
                update_fields=["display_name", "city", "show_on_leaderboard", "dpdp_consent_accepted"]
            )
        else:
            base_uname = re.sub(r"[^a-zA-Z0-9_]", "_", f"fb_{uid}")[:28]
            uname = base_uname
            suffix = 1
            while User.objects.filter(username=uname).exists():
                uname = f"{base_uname[:24]}_{suffix}"
                suffix += 1
            user = User.objects.create_user(username=uname, email=email)
            user.set_unusable_password()
            user.save(update_fields=["password"])
            profile = ensure_learner_profile(
                user,
                display_name=display_name,
                auth_provider="firebase",
                provider_subject=uid,
            )
            profile.city = city
            profile.show_on_leaderboard = show_on_leaderboard
            profile.dpdp_consent_accepted = dpdp_consent
            profile.save(update_fields=["city", "show_on_leaderboard", "dpdp_consent_accepted"])

    login(request, user)
    redirect_to = _safe_next_url(str(payload.get("next") or ""), fallback="/dashboard/")
    return JsonResponse({"ok": True, "redirect": redirect_to, "uid": uid})


@login_required
@require_POST
def update_notification_preferences(request: HttpRequest) -> HttpResponse:
    """Update authenticated learner's engagement notification preferences in SQLite."""
    pref, _ = NotificationPreference.objects.get_or_create(user=request.user)
    pref.daily_reminders = request.POST.get("daily_reminders") == "on"
    pref.milestone_alerts = request.POST.get("milestone_alerts") == "on"
    pref.leaderboard_alerts = request.POST.get("leaderboard_alerts") == "on"
    pref.personalized_quiz_alerts = request.POST.get("personalized_quiz_alerts") == "on"
    try:
        hour = int(request.POST.get("reminder_hour_utc", pref.reminder_hour_utc))
        if 0 <= hour <= 23:
            pref.reminder_hour_utc = hour
    except ValueError:
        pass
    pref.save()
    return redirect("/account/#reminders")


@require_POST
def api_push_subscribe(request: HttpRequest) -> JsonResponse:
    """Register a browser push notification subscription for the signed-in learner."""
    if not request.user.is_authenticated:
        return JsonResponse({"error": "Sign in to enable browser push notifications."}, status=401)

    try:
        payload = json.loads(request.body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return JsonResponse({"error": "Invalid JSON payload."}, status=400)

    endpoint = str(payload.get("endpoint") or "").strip()
    browser_label = str(payload.get("browser_label") or "Web Browser").strip()[:80]
    keys = payload.get("keys") if isinstance(payload.get("keys"), dict) else {}
    p256dh = str(keys.get("p256dh") or payload.get("p256dh") or "").strip()[:255]
    auth_key = str(keys.get("auth") or payload.get("auth") or "").strip()[:255]

    parsed = urlparse(endpoint)
    if parsed.scheme != "https" or not parsed.netloc:
        return JsonResponse({"error": "Push subscription endpoint must be a valid HTTPS URL."}, status=400)

    PushSubscription.objects.update_or_create(
        user=request.user,
        endpoint=endpoint[:500],
        defaults={
            "browser_label": browser_label,
            "p256dh": p256dh,
            "auth": auth_key,
            "active": True,
        },
    )
    pref, _ = NotificationPreference.objects.get_or_create(user=request.user)
    pref.browser_push_enabled = True
    pref.save(update_fields=["browser_push_enabled", "updated_at"])

    return JsonResponse({"status": "subscribed", "browser_push_enabled": True, "vapid_keys_stored": bool(p256dh and auth_key)})


@require_GET
def service_worker(request: HttpRequest) -> HttpResponse:
    """Serve the push-notification Service Worker from root scope /sw.js."""
    sw_path = PROJ_ROOT / "academy" / "static" / "academy" / "js" / "sw.js"
    if not sw_path.is_file():
        raise Http404("Service worker not found")
    resp = HttpResponse(sw_path.read_text(encoding="utf-8"), content_type="application/javascript")
    resp["Service-Worker-Allowed"] = "/"
    resp["Cache-Control"] = "no-cache"
    return resp


@require_POST
def api_send_test_notification(request: HttpRequest) -> JsonResponse:
    """Create a real engagement practice reminder in SQLite and return payload for browser Push API display."""
    if not request.user.is_authenticated:
        return JsonResponse({"error": "Sign in to send and store practice reminders."}, status=401)

    focus = get_personalized_focus_signs(request.user, limit=1)
    top_sign = focus[0]["label"] if focus else "Namaste"
    top_slug = focus[0]["slug"] if focus else "namaste"

    notif = EngagementNotification.objects.create(
        user=request.user,
        kind="reminder",
        title=f"Practice Reminder: Review {top_sign}",
        body=f"Keep your daily ISL streak alive—spend 2 minutes practicing {top_sign} in the live practice studio.",
        action_url=f"/lessons/{top_slug}/",
    )
    return JsonResponse(
        {
            "id": notif.id,
            "title": notif.title,
            "body": notif.body,
            "action_url": notif.action_url,
            "created_at": notif.created_at.strftime("%Y-%m-%d %H:%M UTC"),
        }
    )


@login_required
@require_POST
def mark_notification_read(request: HttpRequest, notif_id: int) -> HttpResponse:
    notif = get_object_or_404(EngagementNotification, id=notif_id, user=request.user)
    notif.is_read = True
    notif.save(update_fields=["is_read"])
    return redirect("/account/#reminders")


@login_required
@require_POST
def mark_all_notifications_read(request: HttpRequest) -> HttpResponse:
    EngagementNotification.objects.filter(user=request.user, is_read=False).update(is_read=True)
    return redirect("/account/#reminders")


@login_required
@require_GET
def lesson_list(request: HttpRequest) -> HttpResponse:
    sync_curriculum_lessons()
    category = request.GET.get("category", "all")
    if category not in CATEGORY_META:
        category = "all"
    difficulty = request.GET.get("difficulty", "all")
    if difficulty not in ("all", "Beginner", "Intermediate"):
        difficulty = "all"
    query = request.GET.get("q", "").strip()

    qs = SignLesson.objects.all()
    if category != "all":
        qs = qs.filter(category=category)
    if difficulty != "all":
        qs = qs.filter(difficulty=difficulty)
    if query:
        qs = qs.filter(
            Q(label__icontains=query)
            | Q(devanagari__icontains=query)
            | Q(summary__icontains=query)
            | Q(pronunciation__icontains=query)
        )

    all_lessons = list(SignLesson.objects.all())
    category_counts = {
        "all": len(all_lessons),
        "greeting": sum(1 for l in all_lessons if l.category == "greeting"),
        "alphabet": sum(1 for l in all_lessons if l.category == "alphabet"),
        "number": sum(1 for l in all_lessons if l.category == "number"),
    }

    lessons = [enrich_lesson(item, request.user) for item in qs]
    overview = get_progress_overview(request.user)

    context = {
        "active_nav": "lessons",
        "lessons": lessons,
        "category": category,
        "difficulty": difficulty,
        "query": query,
        "categories": [
            {"key": k, "label": v["label"], "count": category_counts.get(k, 0)}
            for k, v in CATEGORY_META.items()
        ],
        "overview": overview,
    }
    return render(request, "academy/lessons.html", context)


@login_required
@require_GET
def lesson_detail(request: HttpRequest, slug: str) -> HttpResponse:
    sync_curriculum_lessons()
    lesson = get_object_or_404(SignLesson, slug=slug)
    enriched = enrich_lesson(lesson, request.user)

    all_lessons = list(SignLesson.objects.all())
    idx = next((i for i, l in enumerate(all_lessons) if l.slug == slug), 0)
    prev_lesson = all_lessons[idx - 1] if idx > 0 else None
    next_lesson = all_lessons[idx + 1] if idx + 1 < len(all_lessons) else None

    related = [
        enrich_lesson(l, request.user)
        for l in all_lessons
        if l.category == lesson.category and l.slug != lesson.slug
    ][:4]
    recent_attempts = RecognitionLog.objects.filter(Q(predicted_slug=slug) | Q(target_slug=slug))[:5]

    kaggle_samples = get_kaggle_samples_for_lesson(slug, limit=6)

    context = {
        "active_nav": "lessons",
        "item": enriched,
        "frames_json": json.dumps(enriched["frames"]),
        "prev_lesson": prev_lesson,
        "next_lesson": next_lesson,
        "related_lessons": related,
        "recent_attempts": recent_attempts,
        "kaggle_samples": kaggle_samples,
        "confidence_pass_pct": int(round(settings.CONFIDENCE_PASS * 100)),
    }
    return render(request, "academy/lesson_detail.html", context)


@require_GET
def sign_explorer(request: HttpRequest) -> HttpResponse:
    """Interactive visual browser for all 35 Indian Sign Language signs (1–9, A–Z) from the Kaggle ISL dataset."""
    sync_curriculum_lessons()
    category = request.GET.get("category", "all").strip().lower()
    if category not in ("all", "number", "alphabet"):
        category = "all"
    query = request.GET.get("q", "").strip()
    requested_sign = request.GET.get("sign", "").strip().upper()

    catalog = get_kaggle_isl_catalog(category=category, query=query)
    active_sign = get_kaggle_sign_detail(requested_sign) if requested_sign else None
    if active_sign is None:
        default_code = catalog["signs"][0].code if catalog["signs"] else "A"
        active_sign = get_kaggle_sign_detail(default_code)

    context = {
        "active_nav": "signs",
        "catalog": catalog,
        "category": category,
        "query": query,
        "active_sign": active_sign,
        "active_sign_json": json.dumps(active_sign) if active_sign else "null",
    }
    return render(request, "academy/sign_explorer.html", context)


@require_GET
def api_kaggle_sign_detail(request: HttpRequest, sign_code: str) -> JsonResponse:
    """Return real Kaggle ISL dataset photo URLs and metadata for a single sign (1–9 or A–Z)."""
    detail = get_kaggle_sign_detail(sign_code)
    if detail is None:
        return JsonResponse({"error": "Unknown ISL dataset sign code. Use 1–9 or A–Z."}, status=404)
    return JsonResponse(detail)


@login_required
@require_POST
def toggle_lesson_complete(request: HttpRequest, slug: str) -> HttpResponse:
    sync_curriculum_lessons()
    lesson = get_object_or_404(SignLesson, slug=slug)
    prog, _ = UserLessonProgress.objects.get_or_create(user=request.user, lesson=lesson)
    prog.completed = not prog.completed
    prog.save(update_fields=["completed", "updated_at"])
    recompute_learner_gamification(request.user)

    next_url = _safe_next_url(request.POST.get("next", ""), fallback=f"/lessons/{slug}/")
    return redirect(next_url)


@login_required
@require_GET
def recognizer_studio(request: HttpRequest) -> HttpResponse:
    sync_curriculum_lessons()
    target_slug = request.GET.get("target", "").strip()
    if target_slug not in SIGN_BY_SLUG:
        target_slug = ""

    lessons = [enrich_lesson(l, request.user) for l in SignLesson.objects.all()]
    target_item = next((l for l in lessons if l["slug"] == target_slug), None)
    log_qs = RecognitionLog.objects.filter(user=request.user) if request.user.is_authenticated else RecognitionLog.objects.all()
    recent_logs = list(log_qs[:10])
    overview = get_progress_overview(request.user)

    context = {
        "active_nav": "recognize",
        "lessons": lessons,
        "target_slug": target_slug,
        "target_item": target_item,
        "recent_logs": recent_logs,
        "overview": overview,
        "confidence_pass_pct": int(round(settings.CONFIDENCE_PASS * 100)),
    }
    return render(request, "academy/recognizer.html", context)


@csrf_exempt
@api_login_required
@require_POST
def api_complete_lesson(request: HttpRequest, slug: str) -> JsonResponse:
    """Mark a lesson complete after verified hold-to-complete recognition above CONFIDENCE_PASS (85%)."""
    sync_curriculum_lessons()
    lesson = get_object_or_404(SignLesson, slug=slug)
    try:
        payload = json.loads(request.body.decode("utf-8")) if request.body else {}
        raw_conf = float(payload.get("confidence", 0.0))
    except (ValueError, TypeError, UnicodeDecodeError):
        return JsonResponse({"error": "Invalid confidence payload."}, status=400)

    # Normalize either 0..1 ratio or 0..100 percentage into 0..100 percentage
    conf_pct = raw_conf * 100.0 if 0.0 <= raw_conf <= 1.0 else raw_conf
    threshold_pct = settings.CONFIDENCE_PASS * 100.0
    if conf_pct < threshold_pct:
        return JsonResponse(
            {"ok": False, "confidence_pct": round(conf_pct, 1), "required_pct": round(threshold_pct, 1)}
        )

    first_completion = False
    if request.user.is_authenticated:
        prog, _ = UserLessonProgress.objects.get_or_create(user=request.user, lesson=lesson)
        first_completion = not prog.completed
        prog.completed = True
        prog.best_confidence = max(prog.best_confidence, conf_pct)
        prog.save(update_fields=["completed", "best_confidence", "updated_at"])
        recompute_learner_gamification(request.user)
    else:
        first_completion = not lesson.completed
        lesson.completed = True
        lesson.best_confidence = max(lesson.best_confidence, conf_pct)
        lesson.save(update_fields=["completed", "best_confidence"])

    return JsonResponse(
        {
            "ok": True,
            "slug": lesson.slug,
            "label": lesson.label,
            "points_awarded": 50 if first_completion else 0,
            "already_completed": not first_completion,
        }
    )


@csrf_exempt
@api_login_required
@require_POST
def api_recognize_landmarks(request: HttpRequest) -> JsonResponse:
    """Classify a 126-float wrist-relative hand landmark vector using the trained landmark MLP."""
    sync_curriculum_lessons()
    try:
        payload = json.loads(request.body.decode("utf-8"))
        feats = payload.get("landmarks")
        target_slug = str(payload.get("target_slug") or "").strip()
        if not isinstance(feats, list):
            return JsonResponse({"error": "Provide a 126-element 'landmarks' array."}, status=400)
        result = LandmarkRecognizer.get_instance().predict(feats, target_slug=target_slug or None)
        return JsonResponse(result)
    except FileNotFoundError as exc:
        return JsonResponse({"error": str(exc)}, status=503)
    except (ValueError, TypeError, UnicodeDecodeError) as exc:
        return JsonResponse({"error": str(exc)}, status=400)


@login_required
@require_GET
def collect_studio(request: HttpRequest) -> HttpResponse:
    """126-feature ISL landmark dataset collector & person-level holdout TensorFlow trainer."""
    sync_curriculum_lessons()
    ensure_seed_landmarks_dataset(DEFAULT_CSV_PATH, DEFAULT_META_PATH)
    summary = get_landmark_dataset_summary(DEFAULT_CSV_PATH, DEFAULT_META_PATH)
    lessons = [enrich_lesson(l, request.user) for l in SignLesson.objects.all()]
    default_signer = (
        re.sub(r"[^A-Za-z0-9_.-]", "_", request.user.username)[:32]
        if request.user.is_authenticated
        else "signer_local_01"
    )
    context = {
        "active_nav": "collect",
        "lessons": lessons,
        "summary": summary,
        "default_signer": default_signer,
        "confidence_pass_pct": int(round(settings.CONFIDENCE_PASS * 100)),
    }
    return render(request, "academy/collect.html", context)


@csrf_exempt
@api_login_required
@require_POST
def api_collect_landmarks(request: HttpRequest) -> JsonResponse:
    """Validate and append 126-float landmark samples to data/landmarks.csv with signer metadata."""
    sync_curriculum_lessons()
    try:
        payload = json.loads(request.body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return JsonResponse({"error": "Invalid JSON payload."}, status=400)

    label = str(payload.get("label") or "").strip()
    if label not in SIGN_BY_SLUG:
        return JsonResponse({"error": "Select a valid ISL sign label from the curriculum."}, status=400)

    signer_id = str(payload.get("signer_id") or "").strip()
    if not SIGNER_ID_RE.match(signer_id):
        return JsonResponse(
            {"error": "Signer ID must be 2–36 characters (letters, numbers, dots, hyphens, underscores)."},
            status=400,
        )

    hand_mode = str(payload.get("hand_mode") or "right").strip().lower()
    if hand_mode not in ("right", "left", "both"):
        hand_mode = "right"

    samples = payload.get("samples")
    preview_vec = None
    try:
        if isinstance(samples, list) and samples:
            if len(samples) > 100:
                return JsonResponse({"error": "Maximum 100 samples per capture burst."}, status=400)
            added = append_landmark_samples(
                label=label,
                samples=samples,
                signer_id=signer_id,
                hand_mode=hand_mode,
                csv_path=DEFAULT_CSV_PATH,
                meta_path=DEFAULT_META_PATH,
            )
            preview_vec = samples[-1]
        elif payload.get("generate_guided_burst"):
            burst_count = max(1, min(25, int(payload.get("burst_count", 10))))
            generated = [
                synthesize_sign_landmarks(label, signer_id=signer_id, hand_mode=hand_mode)
                for _ in range(burst_count)
            ]
            added = append_landmark_samples(
                label=label,
                samples=generated,
                signer_id=signer_id,
                hand_mode=hand_mode,
                csv_path=DEFAULT_CSV_PATH,
                meta_path=DEFAULT_META_PATH,
            )
            preview_vec = generated[-1]
        else:
            return JsonResponse({"error": "Provide 'samples' (126-float vectors) or guided burst request."}, status=400)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    summary = get_landmark_dataset_summary(DEFAULT_CSV_PATH, DEFAULT_META_PATH)
    return JsonResponse(
        {
            "ok": True,
            "added": added,
            "label": label,
            "label_count": summary["per_label"].get(label, 0),
            "total_rows": summary["total_rows"],
            "unique_signers": summary["unique_signers"],
            "preview_vector": preview_vec,
        }
    )


@api_login_required
@require_POST
def api_train_landmark_model(request: HttpRequest) -> JsonResponse:
    """Run person-level holdout TensorFlow MLP training on data/landmarks.csv and reload LandmarkRecognizer."""
    ensure_seed_landmarks_dataset(DEFAULT_CSV_PATH, DEFAULT_META_PATH)
    try:
        from ml.train import train_landmark_model

        metrics = train_landmark_model(DEFAULT_CSV_PATH, meta_path=DEFAULT_META_PATH, epochs=35)
        LandmarkRecognizer.reset()
        return JsonResponse({"ok": True, "metrics": metrics})
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception:
        return JsonResponse({"error": "Landmark model training failed. Verify data/landmarks.csv."}, status=500)


@login_required
@require_GET
def download_landmarks_csv(request: HttpRequest) -> HttpResponse:
    """Download data/landmarks.csv (label,f0..f125) for offline training with python ml/train.py."""
    ensure_seed_landmarks_dataset(DEFAULT_CSV_PATH, DEFAULT_META_PATH)
    if not DEFAULT_CSV_PATH.is_file():
        raise Http404("Landmarks CSV not found")
    resp = FileResponse(open(DEFAULT_CSV_PATH, "rb"), content_type="text/csv")
    resp["Content-Disposition"] = 'attachment; filename="landmarks.csv"'
    return resp


@csrf_exempt
@api_login_required
@require_POST
def api_recognize(request: HttpRequest) -> JsonResponse:
    """Real-time TensorFlow hand sign recognition endpoint."""
    sync_curriculum_lessons()
    recognizer = ISLRecognizer.get_instance()

    target_slug = ""
    source = "webcam"

    try:
        if request.content_type and "application/json" in request.content_type:
            payload = json.loads(request.body.decode("utf-8"))
            target_slug = str(payload.get("target_slug") or "").strip()
            sample_slug = str(payload.get("sample_slug") or "").strip()
            frame_data = str(payload.get("frame_data") or "").strip()

            if sample_slug:
                source = "sample"
                seed = payload.get("seed")
                result = recognizer.predict_sample_variation(
                    sample_slug,
                    target_slug=target_slug or None,
                    seed=int(seed) if seed is not None else None,
                )
            elif frame_data:
                source = str(payload.get("source") or "webcam")
                if "," in frame_data:
                    frame_data = frame_data.split(",", 1)[1]
                image_bytes = base64.b64decode(frame_data)
                result = recognizer.predict_bytes(image_bytes, target_slug=target_slug or None)
            else:
                return JsonResponse(
                    {"error": "Provide either a webcam frame, an uploaded image, or a sample sign."},
                    status=400,
                )
        else:
            target_slug = str(request.POST.get("target_slug") or "").strip()
            sample_slug = str(request.POST.get("sample_slug") or "").strip()
            uploaded = request.FILES.get("image")

            if uploaded is not None:
                source = "upload"
                result = recognizer.predict_bytes(uploaded.read(), target_slug=target_slug or None)
            elif sample_slug:
                source = "sample"
                result = recognizer.predict_sample_variation(sample_slug, target_slug=target_slug or None)
            else:
                return JsonResponse({"error": "No image file provided."}, status=400)

        log = record_recognition_result(result, source=source, user=request.user)
        result["log_id"] = log.id
        result["source"] = log.get_source_display()
        result["timestamp"] = log.created_at.strftime("%H:%M:%S UTC")
        return JsonResponse(result)

    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception:
        return JsonResponse(
            {"error": "Unable to process the provided image. Please try another hand photo or sample."},
            status=500,
        )


@login_required
def quiz_view(request: HttpRequest) -> HttpResponse:
    sync_curriculum_lessons()
    mode = request.GET.get("mode", request.POST.get("mode", "standard"))
    is_personalized = mode == "personalized"
    category = request.GET.get("category", request.POST.get("category", "all"))
    if category not in CATEGORY_META:
        category = "all"

    graded = None
    validation_error = ""

    if request.method == "POST":
        stored_questions = request.session.get("active_quiz_questions")
        stored_category = request.session.get("active_quiz_category", category)
        stored_personalized = bool(request.session.get("active_quiz_personalized", is_personalized))
        if not stored_questions:
            stored_questions = build_quiz_questions(
                category=category,
                count=5,
                seed=101,
                personalized_user=request.user if is_personalized else None,
            )
        submitted = {
            f"q_{q['index']}": request.POST.get(f"q_{q['index']}", "").strip()
            for q in stored_questions
        }
        missing = [q["index"] for q in stored_questions if not submitted.get(f"q_{q['index']}")]
        if missing:
            validation_error = f"Please select an answer for question(s): {', '.join(str(m) for m in missing)}."
            questions = stored_questions
        else:
            graded = grade_quiz_submission(
                stored_questions,
                submitted,
                category=stored_category,
                user=request.user,
                is_personalized=stored_personalized,
            )
            questions = stored_questions
    else:
        seed_param = request.GET.get("seed")
        seed = int(seed_param) if seed_param and seed_param.isdigit() else None
        questions = build_quiz_questions(
            category=category,
            count=5,
            seed=seed,
            personalized_user=request.user if is_personalized else None,
        )
        request.session["active_quiz_questions"] = questions
        request.session["active_quiz_category"] = category
        request.session["active_quiz_personalized"] = is_personalized

    attempt_qs = QuizAttempt.objects.filter(user=request.user) if request.user.is_authenticated else QuizAttempt.objects.all()
    recent_attempts = list(attempt_qs[:6])
    overview = get_progress_overview(request.user)

    context = {
        "active_nav": "quiz",
        "is_personalized": is_personalized,
        "category": category,
        "categories": [{"key": k, "label": v["label"]} for k, v in CATEGORY_META.items()],
        "questions": questions,
        "graded": graded,
        "validation_error": validation_error,
        "recent_attempts": recent_attempts,
        "overview": overview,
    }
    return render(request, "academy/quiz.html", context)


@login_required
def model_lab(request: HttpRequest) -> HttpResponse:
    sync_curriculum_lessons()
    metrics = load_training_metrics()
    eval_batch = None

    if request.method == "POST" and request.POST.get("action") == "run_eval_batch":
        recognizer = ISLRecognizer.get_instance()
        sample_slugs = ["namaste", "hello", "thank-you", "letter-a", "letter-l", "number-3", "number-5", "help"]
        rows = []
        correct_count = 0
        total_latency = 0.0
        for idx, slug in enumerate(sample_slugs):
            res = recognizer.predict_sample_variation(slug, target_slug=slug, seed=300 + idx)
            ok = res["predicted_slug"] == slug
            if ok:
                correct_count += 1
            total_latency += float(res["latency_ms"])
            rows.append(
                {
                    "expected_label": SIGN_BY_SLUG[slug].label,
                    "expected_slug": slug,
                    "predicted_label": res["predicted_label"],
                    "confidence": res["confidence"],
                    "latency_ms": res["latency_ms"],
                    "matched": ok,
                }
            )
        eval_batch = {
            "rows": rows,
            "correct": correct_count,
            "total": len(rows),
            "accuracy": round((correct_count / len(rows)) * 100.0, 1),
            "avg_latency": round(total_latency / len(rows), 1),
        }

    context = {
        "active_nav": "model_lab",
        "metrics": metrics,
        "total_params_fmt": f"{int(metrics.get('total_params', 0)):,}",
        "dataset_total_fmt": f"{int(metrics.get('dataset_split', {}).get('total', 0)):,}",
        "eval_batch": eval_batch,
        "curves_url": "/media-assets/figures/training_curves.png",
        "confusion_url": "/media-assets/figures/confusion_matrix.png",
    }
    return render(request, "academy/model_lab.html", context)


@require_GET
def serve_media_asset(request: HttpRequest, bucket: str, subpath: str) -> HttpResponse:
    """Safely serve generated tutorial media, reference samples, Matplotlib figures, and studio photos."""
    bucket_roots = {
        "tutorials": PROCESSED_DATA_DIR / "tutorials",
        "samples": PROCESSED_DATA_DIR / "samples",
        "figures": FIGURES_DIR,
        "studio": GENERATED_IMAGES_DIR,
        "kaggle_isl": KAGGLE_ISL_DIR,
        "include_words": INCLUDE_WORDS_DIR,
    }
    root = bucket_roots.get(bucket)
    if root is None:
        raise Http404("Unknown asset bucket")

    target = (root / subpath).resolve()
    root_resolved = root.resolve()
    if root_resolved not in target.parents and target != root_resolved:
        raise Http404("Invalid asset path")
    if not target.is_file():
        raise Http404("Asset not found")

    content_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }
    resp = FileResponse(
        open(target, "rb"),
        content_type=content_types.get(target.suffix.lower(), "application/octet-stream"),
    )
    resp["Cache-Control"] = "public, max-age=300"
    return resp
