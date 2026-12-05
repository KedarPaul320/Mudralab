"""Real-time MobileNetV2 LiteRT inference engine for 48-sign Indian Sign Language hand gesture recognition."""

from __future__ import annotations

import json
import threading
import time
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from src.config import IMAGE_SIZE, INDEX_TO_CLASS, METRICS_PATH, MODEL_PATH, NUM_CHANNELS, SIGN_BY_SLUG
from src.features import (
    decode_image_bytes,
    extract_gesture_tensor,
    render_annotated_preview_b64,
    render_hand_pose,
)
from src.kaggle_isl import get_curated_real_image_paths


def _create_tflite_interpreter(model_path: str):
    """Load a TFLite/LiteRT interpreter using ai-edge-litert (lightweight) with safe fallbacks."""
    try:
        from ai_edge_litert.interpreter import Interpreter

        return Interpreter(model_path=model_path)
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter

        return Interpreter(model_path=model_path)
    except ImportError:
        pass
    import tensorflow as tf

    return tf.lite.Interpreter(model_path=model_path)


class ISLRecognizer:
    """Thread-safe singleton wrapper around the trained MobileNetV2 ISL recognition model."""

    _instance: Optional["ISLRecognizer"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._interpreter = None
        self._input_index: int = 0
        self._output_index: int = 0
        self._target_size: int = IMAGE_SIZE
        self._infer_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "ISLRecognizer":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._instance = None

    def _ensure_loaded(self) -> None:
        if self._interpreter is None:
            with self._infer_lock:
                if self._interpreter is None:
                    if not MODEL_PATH.exists():
                        raise FileNotFoundError(f"ISL MobileNetV2 TFLite model not found at {MODEL_PATH}")
                    interp = _create_tflite_interpreter(str(MODEL_PATH))
                    interp.allocate_tensors()
                    in_det = interp.get_input_details()[0]
                    out_det = interp.get_output_details()[0]
                    shape = in_det["shape"]
                    h = int(shape[1]) if len(shape) >= 4 and shape[1] else IMAGE_SIZE
                    w = int(shape[2]) if len(shape) >= 4 and shape[2] else IMAGE_SIZE
                    self._input_index = int(in_det["index"])
                    self._output_index = int(out_det["index"])
                    self._target_size = h
                    dummy = np.zeros((1, h, w, NUM_CHANNELS), dtype=np.float32)
                    interp.set_tensor(self._input_index, dummy)
                    interp.invoke()
                    self._interpreter = interp

    def predict_rgb(
        self,
        rgb_image: np.ndarray,
        target_slug: Optional[str] = None,
        include_preview: bool = True,
    ) -> Dict[str, object]:
        """Run square RGB preprocessing + MobileNetV2 forward pass on an RGB image."""
        self._ensure_loaded()
        t0 = time.perf_counter()

        tensor, diagnostics = extract_gesture_tensor(rgb_image, size=self._target_size)
        batch = np.expand_dims(tensor, axis=0).astype(np.float32)

        with self._infer_lock:
            self._interpreter.set_tensor(self._input_index, batch)
            self._interpreter.invoke()
            logits_or_probs = np.asarray(self._interpreter.get_tensor(self._output_index)[0], dtype=np.float32)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        top_indices = np.argsort(logits_or_probs)[::-1][:5]
        top_predictions: List[Dict[str, object]] = []
        for idx in top_indices:
            slug = INDEX_TO_CLASS.get(int(idx))
            if not slug or slug not in SIGN_BY_SLUG:
                continue
            spec = SIGN_BY_SLUG[slug]
            top_predictions.append(
                {
                    "slug": slug,
                    "label": spec.label,
                    "devanagari": spec.devanagari,
                    "category": spec.category,
                    "confidence": round(float(logits_or_probs[int(idx)]) * 100.0, 1),
                }
            )

        best = top_predictions[0]
        matched_target = bool(target_slug and best["slug"] == target_slug and float(best["confidence"]) >= 55.0)
        feedback = self._build_feedback(best, target_slug, matched_target, diagnostics)

        result: Dict[str, object] = {
            "predicted_slug": best["slug"],
            "predicted_label": best["label"],
            "devanagari": best["devanagari"],
            "category": best["category"],
            "confidence": best["confidence"],
            "latency_ms": latency_ms,
            "top_predictions": top_predictions,
            "target_slug": target_slug or "",
            "matched_target": matched_target,
            "hand_detected": diagnostics["hand_detected"],
            "hand_area_ratio": diagnostics["hand_area_ratio"],
            "feedback": feedback,
        }

        if include_preview:
            result["annotated_preview"] = render_annotated_preview_b64(
                rgb_image,
                tensor,
                diagnostics["bbox_norm"],
                str(best["label"]),
            )
        return result

    def predict_bytes(
        self,
        image_bytes: bytes,
        target_slug: Optional[str] = None,
        include_preview: bool = True,
    ) -> Dict[str, object]:
        rgb = decode_image_bytes(image_bytes)
        return self.predict_rgb(rgb, target_slug=target_slug, include_preview=include_preview)

    def predict_sample_variation(
        self,
        sample_slug: str,
        target_slug: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, object]:
        """Run inference on a real curated hand photo (when available for A-Z / 1-9) or a live variation."""
        if sample_slug not in SIGN_BY_SLUG:
            raise ValueError(f"Unknown ISL sign slug: {sample_slug}")
        rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

        real_paths = get_curated_real_image_paths(sample_slug)
        if real_paths:
            pick = real_paths[int(rng.integers(0, len(real_paths)))]
            with Image.open(pick) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            return self.predict_rgb(rgb, target_slug=target_slug, include_preview=True)

        phase = float(rng.uniform(0.40, 0.72))
        rgb = render_hand_pose(sample_slug, phase=phase, size=256, rng=rng, style="ml")
        return self.predict_rgb(rgb, target_slug=target_slug, include_preview=True)

    @staticmethod
    def _build_feedback(
        best: Dict[str, object],
        target_slug: Optional[str],
        matched_target: bool,
        diagnostics: Dict[str, object],
    ) -> str:
        if not diagnostics["hand_detected"]:
            return "Center your hand clearly inside the box with good lighting so it is easy to see."
        if target_slug:
            target_spec = SIGN_BY_SLUG.get(target_slug)
            if matched_target:
                return f"Great match for {target_spec.label} ({best['confidence']}% match). Hold steady to lock it in."
            if target_spec:
                return (
                    f"Looks like {best['label']} ({best['confidence']}% match). "
                    f"To sign {target_spec.label}: {target_spec.posture_steps[0]}"
                )
        return f"Recognized {best['label']} ({best['devanagari']}) — {best['confidence']}% match."


def load_training_metrics() -> Dict[str, object]:
    if not METRICS_PATH.exists():
        from src.modeling.train import train_and_evaluate

        return train_and_evaluate()
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
