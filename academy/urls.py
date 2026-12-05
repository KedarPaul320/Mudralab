"""URL routes for MudraLab ISL Academy."""

from django.urls import path

from academy import views

urlpatterns = [
    path("", views.home, name="home"),
    path("dashboard/", views.dashboard, name="dashboard"),
    path("leaderboard/", views.leaderboard_view, name="leaderboard"),
    path("account/", views.account_view, name="account"),
    path("account/logout/", views.account_logout, name="account_logout"),
    path("account/privacy/", views.update_privacy_settings, name="update_privacy_settings"),
    path("api/firebase-config/", views.api_firebase_config, name="api_firebase_config"),
    path("api/auth/firebase-session/", views.api_firebase_session, name="api_firebase_session"),
    path("notifications/preferences/", views.update_notification_preferences, name="update_notification_preferences"),
    path("notifications/<int:notif_id>/read/", views.mark_notification_read, name="mark_notification_read"),
    path("notifications/read-all/", views.mark_all_notifications_read, name="mark_all_notifications_read"),
    path("api/notifications/subscribe/", views.api_push_subscribe, name="api_push_subscribe"),
    path("api/notifications/test/", views.api_send_test_notification, name="api_send_test_notification"),
    path("sw.js", views.service_worker, name="service_worker"),
    path("lessons/", views.lesson_list, name="lesson_list"),
    path("lessons/<slug:slug>/", views.lesson_detail, name="lesson_detail"),
    path("lessons/<slug:slug>/toggle-complete/", views.toggle_lesson_complete, name="toggle_lesson_complete"),
    path("signs/", views.sign_explorer, name="sign_explorer"),
    path("api/kaggle-signs/<str:sign_code>/", views.api_kaggle_sign_detail, name="api_kaggle_sign_detail"),
    path("api/complete/<slug:slug>/", views.api_complete_lesson, name="api_complete_lesson"),
    path("recognize/", views.recognizer_studio, name="recognizer"),
    path("api/recognize/", views.api_recognize, name="api_recognize"),
    path("api/recognize-landmarks/", views.api_recognize_landmarks, name="api_recognize_landmarks"),
    path("collect/", views.collect_studio, name="collect"),
    path("api/collect/", views.api_collect_landmarks, name="api_collect_landmarks"),
    path("api/collect/train/", views.api_train_landmark_model, name="api_train_landmark_model"),
    path("collect/download/", views.download_landmarks_csv, name="download_landmarks_csv"),
    path("quiz/", views.quiz_view, name="quiz"),
    path("model-lab/", views.model_lab, name="model_lab"),
    path("media-assets/<str:bucket>/<path:subpath>", views.serve_media_asset, name="serve_media_asset"),
]
