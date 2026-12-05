"""Unit and integration tests for MudraLab ISL Academy (Python + Django + TensorFlow)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from django.contrib.auth import get_user_model
from django.test import Client, TestCase

from academy.models import (
    EngagementNotification,
    LearnerProfile,
    MilestoneUnlock,
    NotificationPreference,
    PushSubscription,
    QuizAttempt,
    RecognitionLog,
    SignLesson,
    UserLessonProgress,
)
from src.config import IMAGE_SIZE, ISL_SIGNS, NUM_CHANNELS
from src.features import extract_gesture_tensor, render_hand_pose
from src.modeling.predict import ISLRecognizer

User = get_user_model()


class MLFeatureAndInferenceTests(TestCase):
    def test_extract_gesture_tensor_shape_and_range(self) -> None:
        rgb = render_hand_pose("namaste", phase=0.55, size=220, style="ml")
        tensor, diagnostics = extract_gesture_tensor(rgb)
        self.assertEqual(tensor.shape, (IMAGE_SIZE, IMAGE_SIZE, NUM_CHANNELS))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertGreaterEqual(float(tensor.min()), 0.0)
        self.assertLessEqual(float(tensor.max()), 1.0)
        self.assertTrue(diagnostics["hand_detected"])

    def test_tensorflow_recognizer_predicts_core_isl_signs(self) -> None:
        recognizer = ISLRecognizer.get_instance()
        for idx, slug in enumerate(["namaste", "water", "letter-a", "letter-m", "number-3", "number-8"]):
            res = recognizer.predict_sample_variation(slug, target_slug=slug, seed=1000 + idx)
            self.assertEqual(res["predicted_slug"], slug)
            self.assertTrue(res["matched_target"])
            self.assertGreaterEqual(float(res["confidence"]), 60.0)
            self.assertEqual(len(res["top_predictions"]), 5)
            self.assertTrue(str(res["annotated_preview"]).startswith("data:image/png;base64,"))


class DjangoAcademyWebTests(TestCase):
    def setUp(self) -> None:
        self.client = Client()
        self.user = User.objects.create_user(username="learner_web", email="learner_web@example.com")
        self.user.set_unusable_password()
        self.user.save(update_fields=["password"])
        self.client.force_login(self.user)

    def test_pages_render_successfully(self) -> None:
        for url in [
            "/",
            "/dashboard/",
            "/lessons/",
            "/lessons/namaste/",
            "/recognize/",
            "/quiz/",
            "/quiz/?mode=personalized",
            "/leaderboard/",
            "/account/",
            "/model-lab/",
        ]:
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 200, f"Expected 200 on {url}")

    def test_lesson_filtering_and_completion_persistence(self) -> None:
        all_resp = self.client.get("/lessons/")
        self.assertEqual(all_resp.status_code, 200)
        self.assertEqual(len(all_resp.context["lessons"]), 48)

        greet_resp = self.client.get("/lessons/?category=greeting")
        self.assertEqual(len(greet_resp.context["lessons"]), 13)
        self.assertContains(greet_resp, "Water")
        self.assertContains(greet_resp, "Good Morning")

        alpha_resp = self.client.get("/lessons/?category=alphabet")
        self.assertEqual(len(alpha_resp.context["lessons"]), 26)
        self.assertContains(alpha_resp, "Letter M")
        self.assertContains(alpha_resp, "Letter Z")

        resp = self.client.get("/lessons/?category=number")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(resp.context["lessons"]), 9)
        self.assertContains(resp, "Number 1")
        self.assertContains(resp, "Number 9")
        self.assertNotContains(resp, "Letter A")

        # Toggle Namaste completion via POST
        toggle_resp = self.client.post("/lessons/namaste/toggle-complete/", {"next": "/lessons/namaste/"})
        self.assertEqual(toggle_resp.status_code, 302)
        self.assertTrue(
            UserLessonProgress.objects.filter(user=self.user, lesson__slug="namaste", completed=True).exists()
        )

        # Open redirect attempts are clamped to internal path
        evil_resp = self.client.post(
            "/lessons/namaste/toggle-complete/", {"next": "https://evil.example.com/phish"}
        )
        self.assertEqual(evil_resp.status_code, 302)
        self.assertEqual(evil_resp["Location"], "/lessons/namaste/")

        # Toggle back to completed and verify persisted state on reload
        self.client.post("/lessons/namaste/toggle-complete/", {"next": "/lessons/namaste/"})
        detail_resp = self.client.get("/lessons/namaste/")
        self.assertContains(detail_resp, "Completed (Mark Incomplete)")

    def test_api_recognize_sample_logs_to_database(self) -> None:
        resp = self.client.post(
            "/api/recognize/",
            data=json.dumps({"sample_slug": "letter-l", "target_slug": "letter-l", "seed": 42}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["predicted_slug"], "letter-l")
        self.assertTrue(data["matched_target"])
        self.assertEqual(RecognitionLog.objects.count(), 1)

        # Reject missing payload gracefully
        bad = self.client.post("/api/recognize/", data=json.dumps({}), content_type="application/json")
        self.assertEqual(bad.status_code, 400)

    def test_quiz_validation_and_grading(self) -> None:
        get_resp = self.client.get("/quiz/?category=greeting&seed=77")
        self.assertEqual(get_resp.status_code, 200)
        questions = self.client.session["active_quiz_questions"]
        self.assertEqual(len(questions), 5)

        # Incomplete submission returns validation error without creating attempt
        incomplete = self.client.post("/quiz/", {"category": "greeting", "q_1": questions[0]["slug"]})
        self.assertEqual(incomplete.status_code, 200)
        self.assertContains(incomplete, "Please select an answer")
        self.assertEqual(QuizAttempt.objects.count(), 0)

        # Complete submission grades and persists QuizAttempt
        payload = {"category": "greeting"}
        for q in questions:
            payload[f"q_{q['index']}"] = q["slug"]
        complete = self.client.post("/quiz/", payload)
        self.assertEqual(complete.status_code, 200)
        self.assertContains(complete, "5 / 5 Correct")
        self.assertEqual(QuizAttempt.objects.count(), 1)
        self.assertEqual(QuizAttempt.objects.first().accuracy_pct, 100.0)

    def test_model_lab_live_eval_batch(self) -> None:
        resp = self.client.post("/model-lab/", {"action": "run_eval_batch"})
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Live TensorFlow Evaluation Batch Results")
        self.assertEqual(SignLesson.objects.count(), len(ISL_SIGNS))


class AuthDashboardLeaderboardPushTests(TestCase):
    def setUp(self) -> None:
        self.client = Client()

    def _sign_in_firebase(
        self,
        client: Client | None = None,
        uid: str = "uid_ananya_001",
        email: str = "ananya@example.com",
        display_name: str = "Ananya Rao",
        city: str = "Mumbai",
        show_on_leaderboard: bool = True,
    ) -> LearnerProfile:
        target_client = client or self.client
        with patch(
            "academy.views.verify_firebase_id_token",
            return_value=(
                {
                    "uid": uid,
                    "email": email,
                    "display_name": display_name,
                    "email_verified": True,
                },
                None,
            ),
        ):
            resp = target_client.post(
                "/api/auth/firebase-session/",
                data=json.dumps(
                    {
                        "idToken": f"valid-firebase-id-token-{uid}",
                        "displayName": display_name,
                        "city": city,
                        "showOnLeaderboard": show_on_leaderboard,
                        "dpdpConsentAccepted": True,
                    }
                ),
                content_type="application/json",
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["redirect"], "/dashboard/")
        self.assertEqual(body["uid"], uid)
        return LearnerProfile.objects.get(auth_provider="firebase", provider_subject=uid)

    def test_firebase_config_schema_and_rules_exist(self) -> None:
        resp = self.client.get("/api/firebase-config/")
        self.assertEqual(resp.status_code, 200)
        cfg = resp.json()
        for required_key in ("projectId", "authDomain", "appId", "apiKey"):
            self.assertTrue(cfg.get(required_key), f"Expected non-empty {required_key}")
        self.assertNotIn("oAuthClientId", cfg)

        # Verify Firestore schema blueprint, rules, and safe example config exist
        self.assertTrue(Path("firebase-blueprint.json").is_file())
        self.assertTrue(Path("firestore.rules").is_file())
        self.assertTrue(Path("firebase-applet-config.example.json").is_file())

    def test_firebase_env_vars_override_atomically_without_leaking_stale_db_id(self) -> None:
        env_overrides = {
            "DJANGO_SECRET_KEY": "super-secret-server-signing-key-should-never-leak",
            "FIREBASE_API_KEY": "test-public-web-key",
            "FIREBASE_AUTH_DOMAIN": "example-app.firebaseapp.com",
            "FIREBASE_PROJECT_ID": "example-app",
            "FIREBASE_FIRESTORE_DATABASE_ID": "",
            "FIREBASE_STORAGE_BUCKET": "example-app.firebasestorage.app",
            "FIREBASE_MESSAGING_SENDER_ID": "1234567890",
            "FIREBASE_APP_ID": "1:1234567890:web:abcdef123456",
            "FIREBASE_MEASUREMENT_ID": "",
        }
        with patch.dict(os.environ, env_overrides, clear=False):
            resp = self.client.get("/api/firebase-config/")
            self.assertEqual(resp.status_code, 200)
            cfg = resp.json()
            self.assertEqual(cfg["projectId"], "example-app")
            self.assertEqual(cfg["apiKey"], "test-public-web-key")
            self.assertEqual(cfg["firestoreDatabaseId"], "(default)")
            self.assertNotIn("measurementId", cfg)
            self.assertNotIn("oAuthClientId", cfg)
            self.assertNotIn("DJANGO_SECRET_KEY", json.dumps(cfg))
            self.assertNotIn("super-secret-server-signing-key", json.dumps(cfg))

        env_overrides["FIREBASE_FIRESTORE_DATABASE_ID"] = "mudralab"
        with patch.dict(os.environ, env_overrides, clear=False):
            resp_named = self.client.get("/api/firebase-config/")
            self.assertEqual(resp_named.status_code, 200)
            self.assertEqual(resp_named.json()["firestoreDatabaseId"], "mudralab")

    def test_local_dotenv_loader_respects_existing_runtime_env_vars(self) -> None:
        from isl_web.settings import _load_local_dotenv

        with tempfile.TemporaryDirectory() as tmpdir:
            dotenv_file = Path(tmpdir) / ".env"
            dotenv_file.write_text(
                "# comment\n"
                "MUDRALAB_TEST_A=from-file\n"
                'export MUDRALAB_TEST_B="quoted value"\n'
                "MUDRALAB_TEST_EXISTING=should-not-override\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"MUDRALAB_TEST_EXISTING": "from-runtime"}, clear=False):
                os.environ.pop("MUDRALAB_TEST_A", None)
                os.environ.pop("MUDRALAB_TEST_B", None)
                _load_local_dotenv(dotenv_file)
                self.assertEqual(os.environ.get("MUDRALAB_TEST_A"), "from-file")
                self.assertEqual(os.environ.get("MUDRALAB_TEST_B"), "quoted value")
                self.assertEqual(os.environ.get("MUDRALAB_TEST_EXISTING"), "from-runtime")

    def test_firestore_account_creation_login_update_and_logout(self) -> None:
        # Missing or invalid ID token rejected with 401
        with patch(
            "academy.views.verify_firebase_id_token",
            return_value=(None, "Firebase token verification failed. Please sign in again."),
        ):
            bad = self.client.post(
                "/api/auth/firebase-session/",
                data=json.dumps({"idToken": "forged-token"}),
                content_type="application/json",
            )
            self.assertEqual(bad.status_code, 401)
            self.assertFalse(LearnerProfile.objects.filter(auth_provider="firebase").exists())

        # Valid Firebase token creates Firestore-backed LearnerProfile + welcome notification
        profile = self._sign_in_firebase(
            uid="uid_ananya_001",
            email="ananya@example.com",
            display_name="Ananya Rao",
            city="Mumbai",
        )
        self.assertEqual(profile.display_name, "Ananya Rao")
        self.assertEqual(profile.city, "Mumbai")
        self.assertEqual(profile.user.email, "ananya@example.com")
        self.assertFalse(profile.user.has_usable_password())
        self.assertGreaterEqual(EngagementNotification.objects.filter(user=profile.user).count(), 1)

        # Updating profile via /account/privacy/ persists display_name, city, and leaderboard preference
        priv = self.client.post(
            "/account/privacy/",
            {"display_name": "Ananya R.", "city": "Pune", "show_on_leaderboard": "on"},
        )
        self.assertEqual(priv.status_code, 302)
        profile.refresh_from_db()
        self.assertEqual(profile.display_name, "Ananya R.")
        self.assertEqual(profile.city, "Pune")
        self.assertTrue(profile.show_on_leaderboard)

        # Logout clears Django session
        logout_resp = self.client.post("/account/logout/")
        self.assertEqual(logout_resp.status_code, 302)

        # Returning login with same Firebase UID reuses existing User & updates profile
        returned = self._sign_in_firebase(
            uid="uid_ananya_001",
            email="ananya@example.com",
            display_name="Ananya Rao",
            city="Bengaluru",
        )
        self.assertEqual(returned.user_id, profile.user_id)
        self.assertEqual(returned.city, "Bengaluru")

    def test_milestones_personalized_quiz_and_leaderboard_sync(self) -> None:
        profile = self._sign_in_firebase(
            uid="uid_rohan_002",
            email="rohan@example.com",
            display_name="Rohan Deshmukh",
            city="Pune",
        )
        user = profile.user

        # Completing a lesson unlocks the "First ISL Sign Completed" milestone (+100 XP) and lesson XP (+60 XP)
        self.client.post("/lessons/namaste/toggle-complete/", {"next": "/dashboard/"})
        self.assertTrue(UserLessonProgress.objects.filter(user=user, lesson__slug="namaste", completed=True).exists())
        self.assertTrue(MilestoneUnlock.objects.filter(user=user, code="first_sign").exists())
        profile = LearnerProfile.objects.get(user=user)
        self.assertGreaterEqual(profile.xp_points, 150)

        # Personalized quiz builds 5 questions, grades them, awards XP, and unlocks quiz milestone
        q_get = self.client.get("/quiz/?mode=personalized&seed=99")
        self.assertEqual(q_get.status_code, 200)
        self.assertContains(q_get, "Personalized ISL Assessment")
        questions = self.client.session["active_quiz_questions"]
        payload = {"mode": "personalized", "category": "all"}
        for q in questions:
            payload[f"q_{q['index']}"] = q["slug"]
        q_post = self.client.post("/quiz/", payload)
        self.assertEqual(q_post.status_code, 200)
        self.assertContains(q_post, "5 / 5 Correct")
        self.assertTrue(QuizAttempt.objects.filter(user=user, is_personalized=True).exists())
        self.assertTrue(MilestoneUnlock.objects.filter(user=user, code="quiz_ace").exists())

        # Leaderboard highlights the signed-in learner and supports sorting
        for sort_key in ("xp", "lessons", "quiz", "streak"):
            lb = self.client.get(f"/leaderboard/?sort={sort_key}")
            self.assertEqual(lb.status_code, 200)
            self.assertContains(lb, "Rohan Deshmukh")

    def test_push_notifications_preferences_and_idor_protection(self) -> None:
        # Unauthenticated push API requests return 401
        unauth_sub = self.client.post(
            "/api/notifications/subscribe/",
            data=json.dumps({"endpoint": "https://push.mudralab.edu/web/test"}),
            content_type="application/json",
        )
        self.assertEqual(unauth_sub.status_code, 401)

        alpha_profile = self._sign_in_firebase(
            uid="uid_alpha_003",
            email="alpha@example.com",
            display_name="User Alpha",
        )
        alpha = alpha_profile.user

        # Reject non-HTTPS push subscription URLs (prevents javascript: / http: injection)
        bad_sub = self.client.post(
            "/api/notifications/subscribe/",
            data=json.dumps({"endpoint": "javascript:alert(1)"}),
            content_type="application/json",
        )
        self.assertEqual(bad_sub.status_code, 400)

        # Valid HTTPS push subscription succeeds
        good_sub = self.client.post(
            "/api/notifications/subscribe/",
            data=json.dumps({"endpoint": "https://push.mudralab.edu/web/alpha", "browser_label": "Chrome Desktop"}),
            content_type="application/json",
        )
        self.assertEqual(good_sub.status_code, 200)
        self.assertTrue(PushSubscription.objects.filter(user=alpha, active=True).exists())
        self.assertTrue(NotificationPreference.objects.get(user=alpha).browser_push_enabled)

        # Preferences update persists
        pref_resp = self.client.post(
            "/notifications/preferences/",
            {"daily_reminders": "on", "milestone_alerts": "on", "reminder_hour_utc": "18"},
        )
        self.assertEqual(pref_resp.status_code, 302)
        pref = NotificationPreference.objects.get(user=alpha)
        self.assertTrue(pref.daily_reminders)
        self.assertFalse(pref.leaderboard_alerts)
        self.assertEqual(pref.reminder_hour_utc, 18)

        # Send practice reminder creates notification
        test_resp = self.client.post("/api/notifications/test/")
        self.assertEqual(test_resp.status_code, 200)
        notif_id = test_resp.json()["id"]

        # Cross-user IDOR check: User Beta cannot mark User Alpha's notification as read
        client_beta = Client()
        self._sign_in_firebase(
            client=client_beta,
            uid="uid_beta_004",
            email="beta@example.com",
            display_name="User Beta",
        )
        idor_resp = client_beta.post(f"/notifications/{notif_id}/read/")
        self.assertEqual(idor_resp.status_code, 404)
        self.assertFalse(EngagementNotification.objects.get(id=notif_id).is_read)

        # Owner can mark their own notification read
        owner_resp = self.client.post(f"/notifications/{notif_id}/read/")
        self.assertEqual(owner_resp.status_code, 302)
        self.assertTrue(EngagementNotification.objects.get(id=notif_id).is_read)

    def test_iframe_cookie_middleware_sets_samesite_none_over_https(self) -> None:
        resp = self.client.get("/account/", HTTP_X_FORWARDED_PROTO="https")
        self.assertEqual(resp.status_code, 200)
        if "csrftoken" in resp.cookies:
            self.assertEqual(resp.cookies["csrftoken"]["samesite"], "None")
            self.assertTrue(resp.cookies["csrftoken"]["secure"])


class LandmarkCollectorHoldCompleteAndRemindersTests(TestCase):
    def setUp(self) -> None:
        self.client = Client()
        self.user = User.objects.create_user(username="learner_lab", email="learner_lab@example.com")
        self.user.set_unusable_password()
        self.user.save(update_fields=["password"])
        self.client.force_login(self.user)

    def test_canonical_126_landmark_normalization_sorts_hands_left_to_right(self) -> None:
        from src.landmarks import FEATURE_DIM, normalize_two_hand_landmarks, synthesize_sign_landmarks

        # Right-side hand first, left-side hand second — normalizer must sort left-to-right by wrist X
        hand_right = [(0.75 + i * 0.002, 0.60 - i * 0.004, 0.0) for i in range(21)]
        hand_left = [(0.25 + i * 0.001, 0.55 - i * 0.005, 0.0) for i in range(21)]
        vec_a = normalize_two_hand_landmarks([hand_right, hand_left])
        vec_b = normalize_two_hand_landmarks([hand_left, hand_right])
        self.assertEqual(len(vec_a), FEATURE_DIM)
        self.assertEqual(vec_a, vec_b)
        # Wrists must normalize to (0, 0, 0)
        self.assertEqual(vec_a[0:3], [0.0, 0.0, 0.0])
        self.assertEqual(vec_a[63:66], [0.0, 0.0, 0.0])

        # Single synthesized vector has exact length 126
        synth = synthesize_sign_landmarks("namaste", signer_id="signer_test", hand_mode="both", seed=12)
        self.assertEqual(len(synth), 126)

    def test_collect_page_api_and_person_holdout_training_and_inference(self) -> None:
        import tempfile
        from pathlib import Path
        from ml.train import train_landmark_model
        from src.landmarks import append_landmark_samples, synthesize_sign_landmarks

        resp = self.client.get("/collect/")
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "ISL Landmark Dataset Collector")

        # Validate CSV collection API rejects unknown sign labels and invalid signer IDs
        bad_lbl = self.client.post(
            "/api/collect/",
            data=json.dumps({"label": "not-a-sign", "signer_id": "signer_01", "generate_guided_burst": True}),
            content_type="application/json",
        )
        self.assertEqual(bad_lbl.status_code, 400)

        # Test person-level holdout training on isolated temp CSV (4 signers x 4 signs)
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_p = Path(tmpdir) / "landmarks.csv"
            meta_p = Path(tmpdir) / "landmarks_signers.csv"
            for signer in ("p1", "p2", "p3", "p4"):
                for slug in ("namaste", "letter-l", "number-1", "number-5"):
                    batch = [
                        synthesize_sign_landmarks(slug, signer_id=signer, seed=hash((signer, slug, k)) % 100000)
                        for k in range(12)
                    ]
                    append_landmark_samples(slug, batch, signer_id=signer, csv_path=csv_p, meta_path=meta_p)

            metrics = train_landmark_model(csv_p, meta_path=meta_p, epochs=18)
            self.assertEqual(metrics["split_strategy"], "person_holdout")
            self.assertEqual(metrics["num_classes"], 4)
            self.assertGreaterEqual(metrics["held_out_accuracy_pct"], 80.0)

            # Live /api/recognize-landmarks/ uses the newly saved model
            from src.landmarks import LandmarkRecognizer

            LandmarkRecognizer.reset()
            sample_vec = synthesize_sign_landmarks("letter-l", signer_id="unseen_p9", seed=909)
            rec = self.client.post(
                "/api/recognize-landmarks/",
                data=json.dumps({"landmarks": sample_vec, "target_slug": "letter-l"}),
                content_type="application/json",
            )
            self.assertEqual(rec.status_code, 200)
            body = rec.json()
            self.assertEqual(body["slug"], "letter-l")
            self.assertGreaterEqual(body["confidence"], 0.5)

    def test_hold_to_complete_confidence_threshold(self) -> None:
        # Below 85% threshold does not complete lesson
        low = self.client.post(
            "/api/complete/namaste/",
            data=json.dumps({"confidence": 0.72}),
            content_type="application/json",
        )
        self.assertEqual(low.status_code, 200)
        self.assertFalse(low.json()["ok"])

        # Above 85% threshold completes lesson and awards 50 XP
        high = self.client.post(
            "/api/complete/namaste/",
            data=json.dumps({"confidence": 0.93}),
            content_type="application/json",
        )
        self.assertEqual(high.status_code, 200)
        self.assertTrue(high.json()["ok"])
        self.assertEqual(high.json()["points_awarded"], 50)
        self.assertTrue(
            UserLessonProgress.objects.filter(user=self.user, lesson__slug="namaste", completed=True).exists()
        )

    def test_send_reminders_command_service_worker_and_weekly_leaderboard_privacy(self) -> None:
        from datetime import timedelta
        from io import StringIO
        from django.core.management import call_command
        from django.utils import timezone

        # Service worker endpoint responds with JavaScript and Service-Worker-Allowed header
        sw_resp = self.client.get("/sw.js")
        self.assertEqual(sw_resp.status_code, 200)
        self.assertIn("application/javascript", sw_resp["Content-Type"])
        self.assertEqual(sw_resp["Service-Worker-Allowed"], "/")

        # Sign in via Firebase Auth, age last_active_date by 2 days, verify send_reminders notifies them
        with patch(
            "academy.views.verify_firebase_id_token",
            return_value=(
                {
                    "uid": "uid_priya_005",
                    "email": "priya@example.com",
                    "display_name": "Priya Menon",
                    "email_verified": True,
                },
                None,
            ),
        ):
            login_resp = self.client.post(
                "/api/auth/firebase-session/",
                data=json.dumps(
                    {
                        "idToken": "valid-firebase-token-priya",
                        "displayName": "Priya Menon",
                        "city": "Kochi",
                        "showOnLeaderboard": True,
                        "dpdpConsentAccepted": True,
                    }
                ),
                content_type="application/json",
            )
        self.assertEqual(login_resp.status_code, 200)
        profile = LearnerProfile.objects.get(auth_provider="firebase", provider_subject="uid_priya_005")
        profile.last_active_date = timezone.localdate() - timedelta(days=2)
        profile.save(update_fields=["last_active_date"])
        before = EngagementNotification.objects.filter(user=profile.user).count()

        out = StringIO()
        call_command("send_reminders", stdout=out)
        self.assertIn("1 learner(s) notified", out.getvalue())
        self.assertEqual(EngagementNotification.objects.filter(user=profile.user).count(), before + 1)

        # Weekly leaderboard renders & privacy opt-out hides user from public leaderboard rows
        weekly = self.client.get("/leaderboard/?timeframe=weekly")
        self.assertEqual(weekly.status_code, 200)
        self.assertTrue(any(r["display_name"] == "Priya Menon" for r in weekly.context["rows"]))

        self.client.post("/account/privacy/", {})  # unchecked show_on_leaderboard -> False
        weekly_after = self.client.get("/leaderboard/?timeframe=weekly")
        self.assertFalse(any(r["display_name"] == "Priya Menon" for r in weekly_after.context["rows"]))

    def test_youtube_embed_allowlist_blocks_untrusted_iframe_urls(self) -> None:
        self.client.get("/lessons/namaste/")
        lesson = SignLesson.objects.get(slug="namaste")
        lesson.video_url = "https://evil.example.com/embed/xss"
        lesson.save(update_fields=["video_url"])
        resp_bad = self.client.get("/lessons/namaste/")
        self.assertNotContains(resp_bad, "evil.example.com")

        lesson.video_url = "https://www.youtube.com/embed/dQw4w9WgXcQ"
        lesson.save(update_fields=["video_url"])
        resp_good = self.client.get("/lessons/namaste/")
        self.assertContains(resp_good, "https://www.youtube.com/embed/dQw4w9WgXcQ")


class KaggleISLDatasetTests(TestCase):
    def setUp(self) -> None:
        self.client = Client()

    def test_sign_explorer_lists_all_35_kaggle_signs_and_filters(self) -> None:
        resp = self.client.get("/signs/")
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Explore All 35 Real Hand Signs")
        self.assertEqual(len(resp.context["catalog"]["signs"]), 35)

        nums = self.client.get("/signs/?category=number")
        self.assertEqual(nums.status_code, 200)
        self.assertEqual(len(nums.context["catalog"]["signs"]), 9)

        alphas = self.client.get("/signs/?category=alphabet")
        self.assertEqual(alphas.status_code, 200)
        self.assertEqual(len(alphas.context["catalog"]["signs"]), 26)

    def test_kaggle_sign_api_and_media_asset_serving(self) -> None:
        api_resp = self.client.get("/api/kaggle-signs/A/")
        self.assertEqual(api_resp.status_code, 200)
        data = api_resp.json()
        self.assertEqual(data["code"], "A")
        self.assertEqual(data["lesson_slug"], "letter-a")
        self.assertGreaterEqual(len(data["sample_urls"]), 12)

        # Serve real JPEG sample from kaggle_isl media bucket
        img_resp = self.client.get(data["sample_urls"][0])
        self.assertEqual(img_resp.status_code, 200)
        self.assertEqual(img_resp["Content-Type"], "image/jpeg")
        img_resp.close()

        # Unknown sign code returns 404
        bad = self.client.get("/api/kaggle-signs/INVALID/")
        self.assertEqual(bad.status_code, 404)

    def test_lesson_detail_includes_kaggle_reference_photos(self) -> None:
        user = User.objects.create_user(username="learner_kaggle", email="learner_kaggle@example.com")
        user.set_unusable_password()
        user.save(update_fields=["password"])
        self.client.force_login(user)

        resp = self.client.get("/lessons/letter-a/")
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Real Hand Sign Photographs for Letter A")
        self.assertContains(resp, "/media-assets/kaggle_isl/A/sample_01.jpg")
        self.assertContains(resp, 'id="lessonFilmstrip"')
        self.assertTrue(resp.context["item"]["is_real_photo_sequence"])

        # Newly added letters and numbers also have full real multi-angle photo lessons
        resp_m = self.client.get("/lessons/letter-m/")
        self.assertEqual(resp_m.status_code, 200)
        self.assertTrue(resp_m.context["item"]["is_real_photo_sequence"])
        self.assertGreaterEqual(resp_m.context["item"]["frame_count"], 12)

        resp_8 = self.client.get("/lessons/number-8/")
        self.assertEqual(resp_8.status_code, 200)
        self.assertTrue(resp_8.context["item"]["is_real_photo_sequence"])

        # Every single one of the 35 static Kaggle signs maps to an interactive lesson
        explorer_resp = self.client.get("/signs/")
        for rec in explorer_resp.context["catalog"]["signs"]:
            self.assertIsNotNone(rec.lesson_slug, f"Sign {rec.code} should link to a full lesson")


class WebRTCCameraComponentTests(TestCase):
    def setUp(self) -> None:
        self.client = Client()
        self.user = User.objects.create_user(username="learner_webrtc", email="learner_webrtc@example.com")
        self.user.set_unusable_password()
        self.user.save(update_fields=["password"])
        self.client.force_login(self.user)

    def test_reusable_webrtc_camera_renders_on_recognizer_studio(self) -> None:
        resp = self.client.get("/recognize/?target=namaste")
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'id="studioWebrtcCamera"')
        self.assertContains(resp, 'data-webrtc-camera')
        self.assertContains(resp, 'data-target-slug="namaste"')
        self.assertContains(resp, 'data-role="camera-select"')
        self.assertContains(resp, 'data-role="mirror-btn"')
        self.assertContains(resp, 'data-role="guide-overlay"')
        self.assertContains(resp, 'data-role="hold-meter"')
        self.assertContains(resp, "academy/js/webrtc_camera.js")

    def test_reusable_webrtc_camera_renders_on_lesson_detail_with_target_binding(self) -> None:
        resp = self.client.get("/lessons/letter-l/")
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'id="lessonWebrtcCamera"')
        self.assertContains(resp, 'data-target-slug="letter-l"')
        self.assertContains(resp, 'data-target-label="Letter L"')
        self.assertContains(resp, 'data-pass-threshold="85"')
        self.assertContains(resp, 'data-variant="lesson"')
        self.assertContains(resp, "academy/js/webrtc_camera.js")

    def test_webrtc_base64_jpeg_frame_posts_cleanly_to_tensorflow_api(self) -> None:
        import base64
        from io import BytesIO
        from PIL import Image

        rgb = render_hand_pose("letter-l", phase=0.55, size=256, style="ml")
        buf = BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=85)
        frame_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        resp = self.client.post(
            "/api/recognize/",
            data=json.dumps({"frame_data": frame_b64, "target_slug": "letter-l", "source": "webcam"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("predicted_slug", body)
        self.assertIn("confidence", body)
        self.assertIn("latency_ms", body)
        self.assertTrue(str(body["annotated_preview"]).startswith("data:image/png;base64,"))


class AccessControlAndMinimalDashboardTests(TestCase):
    def setUp(self) -> None:
        self.client = Client()

    def test_public_routes_accessible_without_signin_and_zero_demo_users_seeded(self) -> None:
        for url in ("/", "/account/", "/signs/", "/api/kaggle-signs/A/", "/api/firebase-config/", "/sw.js"):
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 200, f"Public route {url} should return 200")

        # No demo users or profiles should ever be seeded
        self.assertEqual(User.objects.count(), 0)
        self.assertEqual(LearnerProfile.objects.count(), 0)

        home_resp = self.client.get("/")
        self.assertContains(home_resp, "Sign In to Start Learning")
        self.assertContains(home_resp, "Be the first learner on the leaderboard")

    def test_protected_pages_redirect_anonymous_visitors_to_account_with_next(self) -> None:
        protected_paths = (
            "/dashboard/",
            "/lessons/",
            "/lessons/namaste/",
            "/recognize/",
            "/quiz/",
            "/leaderboard/",
            "/collect/",
            "/model-lab/",
        )
        for path in protected_paths:
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 302, f"Protected path {path} must redirect anonymous users")
            self.assertEqual(resp["Location"], f"/account/?next={path}")

        # Visiting /account/?next=/lessons/ displays contextual sign-in required notice
        acct_resp = self.client.get("/account/?next=/lessons/")
        self.assertEqual(acct_resp.status_code, 200)
        self.assertContains(acct_resp, "Sign In Required")
        self.assertContains(acct_resp, "Sign in with Google to open the 48 video lessons")

    def test_protected_apis_return_401_for_anonymous_requests(self) -> None:
        api_endpoints = (
            ("/api/recognize/", {"sample_slug": "namaste"}),
            ("/api/complete/namaste/", {"confidence": 0.95}),
            ("/api/recognize-landmarks/", {"landmarks": [0.0] * 126}),
            ("/api/collect/", {"label": "namaste", "signer_id": "s1"}),
            ("/api/collect/train/", {}),
            ("/api/notifications/subscribe/", {"endpoint": "https://push.mudralab.edu/web/anon"}),
            ("/api/notifications/test/", {}),
        )
        for endpoint, payload in api_endpoints:
            resp = self.client.post(endpoint, data=json.dumps(payload), content_type="application/json")
            self.assertEqual(resp.status_code, 401, f"Protected API {endpoint} must return 401 when signed out")
            self.assertIn("error", resp.json())

    def test_firebase_session_respects_safe_next_and_clamps_external_redirects(self) -> None:
        mock_claims = (
            {
                "uid": "uid_next_001",
                "email": "next@example.com",
                "display_name": "Meera Nair",
                "email_verified": True,
            },
            None,
        )
        with patch("academy.views.verify_firebase_id_token", return_value=mock_claims):
            good = self.client.post(
                "/api/auth/firebase-session/",
                data=json.dumps({"idToken": "tok-1", "next": "/lessons/", "dpdpConsentAccepted": True}),
                content_type="application/json",
            )
            self.assertEqual(good.status_code, 200)
            self.assertEqual(good.json()["redirect"], "/lessons/")

            evil = self.client.post(
                "/api/auth/firebase-session/",
                data=json.dumps({"idToken": "tok-2", "next": "https://evil.example.com/steal"}),
                content_type="application/json",
            )
            self.assertEqual(evil.status_code, 200)
            self.assertEqual(evil.json()["redirect"], "/dashboard/")

            proto_rel = self.client.post(
                "/api/auth/firebase-session/",
                data=json.dumps({"idToken": "tok-3", "next": "//evil.example.com/steal"}),
                content_type="application/json",
            )
            self.assertEqual(proto_rel.status_code, 200)
            self.assertEqual(proto_rel.json()["redirect"], "/dashboard/")

    def test_minimal_dashboard_relocated_reminders_and_empty_leaderboard(self) -> None:
        user = User.objects.create_user(username="learner_minimal", email="minimal@example.com")
        user.set_unusable_password()
        user.save(update_fields=["password"])
        self.client.force_login(user)

        # Minimal Dashboard: top 3 focus signs, 3 primary milestones + remaining inside <details>, link to /account/#reminders
        dash = self.client.get("/dashboard/")
        self.assertEqual(dash.status_code, 200)
        self.assertEqual(len(dash.context["focus_signs"]), 3)
        self.assertEqual(len(dash.context["primary_milestones"]), 3)
        self.assertGreaterEqual(len(dash.context["remaining_milestones"]), 1)
        self.assertContains(dash, 'class="milestone-disclosure"')
        self.assertContains(dash, "/account/#reminders")
        self.assertNotContains(dash, "Daily study streak reminder")

        # Relocated Reminders section lives on /account/#reminders
        acct = self.client.get("/account/")
        self.assertEqual(acct.status_code, 200)
        self.assertContains(acct, 'id="reminders"')
        self.assertContains(acct, "Practice Reminders &amp; Alerts")
        self.assertContains(acct, "Daily study streak reminder")

        pref_resp = self.client.post(
            "/notifications/preferences/",
            {"daily_reminders": "on", "milestone_alerts": "on", "reminder_hour_utc": "14"},
        )
        self.assertEqual(pref_resp.status_code, 302)
        self.assertEqual(pref_resp["Location"], "/account/#reminders")

        # Opt out of leaderboard -> Leaderboard shows clean empty state with zero demo peers
        self.client.post("/account/privacy/", {"display_name": "Quiet Learner", "city": "India"})
        lb = self.client.get("/leaderboard/")
        self.assertEqual(lb.status_code, 200)
        self.assertEqual(lb.context["total_learners"], 0)
        self.assertEqual(lb.context["total_lessons"], 48)
        self.assertContains(lb, 'data-testid="leaderboard-empty"')

    def test_account_get_and_curriculum_sync_avoid_redundant_sqlite_writes(self) -> None:
        from django.db import connection
        from django.test.utils import CaptureQueriesContext
        from academy.services import sync_curriculum_lessons

        # First sync seeds all 48 lessons
        sync_curriculum_lessons()
        self.assertEqual(SignLesson.objects.count(), len(ISL_SIGNS))

        # Subsequent sync performs a single SELECT and zero writes
        with CaptureQueriesContext(connection) as ctx:
            sync_curriculum_lessons()
        sql_statements = [q["sql"].strip().upper() for q in ctx.captured_queries]
        self.assertEqual(len(sql_statements), 1)
        self.assertFalse(
            any(s.startswith(("INSERT", "UPDATE", "DELETE")) for s in sql_statements),
            f"Expected zero writes on already-synced curriculum, got: {sql_statements}",
        )

        # GET /account/ performs zero SQLite writes (prevents 'database is locked' under concurrent traffic)
        with CaptureQueriesContext(connection) as acct_ctx:
            resp = self.client.get("/account/")
        self.assertEqual(resp.status_code, 200)
        acct_sql = [q["sql"].strip().upper() for q in acct_ctx.captured_queries]
        self.assertFalse(
            any(s.startswith(("INSERT", "UPDATE", "DELETE")) for s in acct_sql),
            f"Expected zero writes on GET /account/, got: {acct_sql}",
        )

        # SQLite busy_timeout PRAGMA is configured for concurrency resilience
        with connection.cursor() as cursor:
            cursor.execute("PRAGMA busy_timeout;")
            busy_timeout = cursor.fetchone()[0]
        self.assertGreaterEqual(int(busy_timeout), 30000)
