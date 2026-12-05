"""Canonical 126-feature two-hand landmark processing, CSV storage, and TensorFlow landmark inference.

Feature contract (exact match with academy/static/academy/js/landmarks.js):
- Up to 2 hands, each with 21 (x, y, z) landmarks (MediaPipe Hands topology).
- Hands sorted left-to-right by wrist x coordinate.
- Each hand translated relative to its wrist (landmark 0 -> 0, 0, 0).
- Each hand scaled by max Euclidean distance from its wrist (scale-invariant).
- Missing second hand padded with 63 zeros -> fixed length 126 float32 vector.
"""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.config import MODELS_DIR, PROJ_ROOT, SIGN_BY_SLUG, ISL_SIGNS

NUM_HANDS = 2
POINTS_PER_HAND = 21
COORDS_PER_POINT = 3
FEATURE_DIM = NUM_HANDS * POINTS_PER_HAND * COORDS_PER_POINT  # 126

DEFAULT_CSV_PATH = PROJ_ROOT / "data" / "landmarks.csv"
DEFAULT_META_PATH = PROJ_ROOT / "data" / "landmarks_signers.csv"
LANDMARK_MODEL_PATH = MODELS_DIR / "isl_model.npz"
LANDMARK_LABELS_PATH = MODELS_DIR / "labels.json"
LANDMARK_METRICS_PATH = MODELS_DIR / "landmark_metrics.json"

# Finger extension profile (thumb, index, middle, ring, pinky), palm tilt (deg), and two-handed flag
_SIGN_LANDMARK_PROFILES: Dict[str, Tuple[Tuple[float, float, float, float, float], float, bool]] = {
    "namaste": ((0.85, 0.98, 1.0, 0.96, 0.88), 0.0, True),
    "hello": ((0.90, 1.0, 1.0, 0.96, 0.92), -14.0, False),
    "thank-you": ((0.75, 0.96, 0.98, 0.94, 0.86), 24.0, False),
    "please": ((0.70, 0.94, 0.96, 0.92, 0.85), -32.0, False),
    "yes": ((0.42, 0.22, 0.20, 0.18, 0.18), 8.0, False),
    "no": ((0.78, 0.95, 0.92, 0.22, 0.20), -18.0, False),
    "help": ((0.95, 0.22, 0.20, 0.18, 0.18), 0.0, True),
    "letter-a": ((0.92, 0.24, 0.22, 0.20, 0.18), 6.0, True),
    "letter-b": ((0.35, 0.96, 0.98, 0.92, 0.86), -4.0, True),
    "letter-c": ((0.82, 0.64, 0.60, 0.54, 0.48), 18.0, False),
    "letter-l": ((0.98, 1.0, 0.22, 0.20, 0.18), 0.0, False),
    "letter-v": ((0.38, 1.0, 1.0, 0.20, 0.18), 4.0, False),
    "letter-y": ((0.98, 0.22, 0.20, 0.20, 0.98), -6.0, False),
    "number-1": ((0.34, 1.0, 0.20, 0.18, 0.18), 0.0, False),
    "number-2": ((0.34, 1.0, 1.0, 0.18, 0.18), -5.0, False),
    "number-3": ((0.85, 1.0, 1.0, 0.96, 0.20), 0.0, False),
    "number-4": ((0.28, 1.0, 1.0, 0.96, 0.90), 0.0, False),
    "number-5": ((0.96, 1.0, 1.0, 0.98, 0.94), 0.0, False),
}


def normalize_single_hand(points: Sequence[Sequence[float]]) -> List[float]:
    """Translate 21 (x,y,z) points relative to wrist and scale by max distance from wrist."""
    if len(points) != POINTS_PER_HAND:
        raise ValueError(f"Expected {POINTS_PER_HAND} hand landmarks, got {len(points)}.")

    wx, wy, wz = float(points[0][0]), float(points[0][1]), float(points[0][2])
    rel: List[Tuple[float, float, float]] = []
    max_dist = 0.0
    for pt in points:
        dx = float(pt[0]) - wx
        dy = float(pt[1]) - wy
        dz = float(pt[2]) - wz
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist > max_dist:
            max_dist = dist
        rel.append((dx, dy, dz))

    scale = max_dist if max_dist > 1e-6 else 1.0
    out: List[float] = []
    for dx, dy, dz in rel:
        out.extend([round(dx / scale, 6), round(dy / scale, 6), round(dz / scale, 6)])
    return out


def normalize_two_hand_landmarks(hands: Sequence[Sequence[Sequence[float]]]) -> List[float]:
    """Sort up to 2 hands left-to-right by wrist X, wrist-normalize + scale each, and pad to 126 floats."""
    valid_hands = [list(h) for h in hands if len(h) == POINTS_PER_HAND][:NUM_HANDS]
    if not valid_hands:
        raise ValueError("At least one 21-point hand landmark set is required.")

    # Sort left-to-right by wrist X coordinate (exact match with recognize.js / landmarks.js)
    valid_hands.sort(key=lambda h: float(h[0][0]))

    vec: List[float] = []
    for hand in valid_hands:
        vec.extend(normalize_single_hand(hand))
    while len(vec) < FEATURE_DIM:
        vec.append(0.0)
    return vec[:FEATURE_DIM]


def validate_feature_vector(features: Sequence[float]) -> List[float]:
    """Validate that features is a 126-element list of finite floats within reasonable bounds."""
    if len(features) != FEATURE_DIM:
        raise ValueError(f"Expected exactly {FEATURE_DIM} numeric features, got {len(features)}.")
    cleaned: List[float] = []
    for val in features:
        f = float(val)
        if not math.isfinite(f):
            raise ValueError("Landmark vector contains non-finite values.")
        if abs(f) > 5.0:
            raise ValueError("Landmark coordinate outside normalized range [-5, 5].")
        cleaned.append(round(f, 6))
    return cleaned


def _build_raw_hand_21(
    extensions: Tuple[float, float, float, float, float],
    tilt_deg: float,
    wrist_xy: Tuple[float, float],
    mirror_x: bool,
    rng: random.Random,
    bone_scale: float,
) -> List[Tuple[float, float, float]]:
    """Construct an anatomically ordered 21-point hand skeleton (MediaPipe topology)."""
    rad = math.radians(tilt_deg + rng.uniform(-6.0, 6.0))
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    flip = -1.0 if mirror_x else 1.0

    def rot(lx: float, ly: float, lz: float) -> Tuple[float, float, float]:
        lx_f = lx * flip * bone_scale
        ly_f = ly * bone_scale
        rx = lx_f * cos_a - ly_f * sin_a
        ry = lx_f * sin_a + ly_f * cos_a
        return (
            wrist_xy[0] + rx + rng.gauss(0.0, 0.004),
            wrist_xy[1] + ry + rng.gauss(0.0, 0.004),
            lz + rng.gauss(0.0, 0.004),
        )

    pts: List[Tuple[float, float, float]] = [rot(0.0, 0.0, 0.0)]  # 0: wrist

    # Finger base offsets (x, y), spread angles, and lengths for thumb..pinky
    finger_specs = [
        (-0.075, -0.045, -0.68, 0.115),  # thumb (1..4)
        (-0.055, -0.145, -0.14, 0.165),  # index (5..8)
        (-0.012, -0.158, 0.0, 0.180),    # middle (9..12)
        (0.030, -0.148, 0.12, 0.168),    # ring (13..16)
        (0.068, -0.130, 0.24, 0.138),    # pinky (17..20)
    ]

    for ext, (bx, by, spread, flen) in zip(extensions, finger_specs):
        ext_var = max(0.12, min(1.05, ext + rng.gauss(0.0, 0.035)))
        dx = math.sin(spread)
        dy = -math.cos(spread)
        for seg_idx, frac in enumerate((0.0, 0.36, 0.70, 1.0)):
            reach = flen * frac * ext_var
            curl_z = -0.04 * (1.0 - ext_var) * frac
            pts.append(rot(bx + dx * reach, by + dy * reach, curl_z))

    return pts


def synthesize_sign_landmarks(
    slug: str,
    signer_id: str = "signer_01",
    hand_mode: str = "right",
    seed: Optional[int] = None,
) -> List[float]:
    """Synthesize a realistic, signer-specific 126-float landmark vector for a given ISL sign."""
    if slug not in _SIGN_LANDMARK_PROFILES:
        raise ValueError(f"Unknown ISL sign slug: {slug}")

    # Deterministic per-signer anatomical variation (bone scale & natural tilt bias)
    signer_rng = random.Random(f"signer::{signer_id}")
    bone_scale = signer_rng.uniform(0.86, 1.16)
    signer_tilt_bias = signer_rng.uniform(-7.0, 7.0)

    rng = random.Random(seed)
    ext, tilt, is_two_handed = _SIGN_LANDMARK_PROFILES[slug]
    hands: List[List[Tuple[float, float, float]]] = []

    use_both = is_two_handed or hand_mode == "both"
    if use_both:
        left_h = _build_raw_hand_21(ext, tilt + signer_tilt_bias, (0.36, 0.68), True, rng, bone_scale)
        right_h = _build_raw_hand_21(ext, -tilt + signer_tilt_bias, (0.64, 0.68), False, rng, bone_scale)
        hands.extend([left_h, right_h])
    elif hand_mode == "left":
        hands.append(_build_raw_hand_21(ext, -tilt + signer_tilt_bias, (0.44, 0.68), True, rng, bone_scale))
    else:
        hands.append(_build_raw_hand_21(ext, tilt + signer_tilt_bias, (0.56, 0.68), False, rng, bone_scale))

    return normalize_two_hand_landmarks(hands)


def append_landmark_samples(
    label: str,
    samples: Sequence[Sequence[float]],
    signer_id: str = "signer_01",
    hand_mode: str = "right",
    csv_path: Path = DEFAULT_CSV_PATH,
    meta_path: Path = DEFAULT_META_PATH,
) -> int:
    """Append validated 126-float samples to data/landmarks.csv (label,f0..f125) and companion signer metadata."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    validated = [validate_feature_vector(s) for s in samples]
    if not validated:
        return 0

    write_csv_header = not csv_path.exists() or csv_path.stat().st_size == 0
    write_meta_header = not meta_path.exists() or meta_path.stat().st_size == 0

    with csv_path.open("a", newline="", encoding="utf-8") as f_csv:
        writer = csv.writer(f_csv)
        if write_csv_header:
            writer.writerow(["label"] + [f"f{i}" for i in range(FEATURE_DIM)])
        for vec in validated:
            writer.writerow([label] + vec)

    with meta_path.open("a", newline="", encoding="utf-8") as f_meta:
        mwriter = csv.writer(f_meta)
        if write_meta_header:
            mwriter.writerow(["label", "signer_id", "hand_mode"])
        for _ in validated:
            mwriter.writerow([label, signer_id, hand_mode])

    return len(validated)


def ensure_seed_landmarks_dataset(
    csv_path: Path = DEFAULT_CSV_PATH,
    meta_path: Path = DEFAULT_META_PATH,
    samples_per_sign: int = 30,
) -> int:
    """Create a starter multi-signer landmarks CSV across all 18 ISL signs if data/landmarks.csv does not exist."""
    if csv_path.exists() and csv_path.stat().st_size > 128:
        return 0

    signers = ["signer_aarav", "signer_meera", "signer_rohan", "signer_diya", "signer_kabir", "signer_sana"]
    total = 0
    for sign_idx, spec in enumerate(ISL_SIGNS):
        for s_idx, signer in enumerate(signers):
            per_signer = max(2, samples_per_sign // len(signers))
            batch = []
            for k in range(per_signer):
                mode = "both" if spec.handedness == "Two-handed" else ("left" if k % 3 == 0 else "right")
                seed = 7000 + sign_idx * 100 + s_idx * 17 + k
                batch.append(synthesize_sign_landmarks(spec.slug, signer_id=signer, hand_mode=mode, seed=seed))
            total += append_landmark_samples(
                label=spec.slug,
                samples=batch,
                signer_id=signer,
                hand_mode="both" if spec.handedness == "Two-handed" else "mixed",
                csv_path=csv_path,
                meta_path=meta_path,
            )
    return total


def get_landmark_dataset_summary(
    csv_path: Path = DEFAULT_CSV_PATH,
    meta_path: Path = DEFAULT_META_PATH,
) -> Dict[str, object]:
    """Return total rows, per-sign counts, signer diversity, and readiness metrics."""
    per_label: Dict[str, int] = {}
    signers: set[str] = set()
    total_rows = 0

    if csv_path.exists() and csv_path.stat().st_size > 0:
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header:
                for row in reader:
                    if len(row) >= 1 + FEATURE_DIM:
                        lbl = row[0].strip()
                        per_label[lbl] = per_label.get(lbl, 0) + 1
                        total_rows += 1

    if meta_path.exists() and meta_path.stat().st_size > 0:
        with meta_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sid = (row.get("signer_id") or "").strip()
                if sid:
                    signers.add(sid)

    sign_rows = []
    for spec in ISL_SIGNS:
        count = per_label.get(spec.slug, 0)
        sign_rows.append(
            {
                "slug": spec.slug,
                "label": spec.label,
                "devanagari": spec.devanagari,
                "category": spec.category,
                "handedness": spec.handedness,
                "count": count,
                "target": 200,
                "pct": min(100, int(round((count / 200.0) * 100))),
            }
        )

    return {
        "csv_exists": csv_path.exists(),
        "total_rows": total_rows,
        "unique_labels": len(per_label),
        "unique_signers": len(signers),
        "signers": sorted(signers),
        "per_label": per_label,
        "sign_rows": sign_rows,
        "model_trained": LANDMARK_MODEL_PATH.exists() and LANDMARK_LABELS_PATH.exists(),
        "metrics": load_landmark_metrics(),
    }


def load_landmark_metrics() -> Dict[str, object]:
    if LANDMARK_METRICS_PATH.exists():
        try:
            return json.loads(LANDMARK_METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


class LandmarkRecognizer:
    """Singleton pure-NumPy MLP classifier for 126-float hand landmark vectors."""

    _instance: Optional["LandmarkRecognizer"] = None

    def __init__(self) -> None:
        self._weights: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        self._labels: List[str] = []

    @classmethod
    def get_instance(cls) -> "LandmarkRecognizer":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        cls._instance = None

    def _ensure_loaded(self) -> None:
        if self._weights is not None:
            return
        if not LANDMARK_MODEL_PATH.exists() or not LANDMARK_LABELS_PATH.exists():
            raise FileNotFoundError("Landmark model not trained yet. Run: python ml/train.py data/landmarks.csv")
        with np.load(LANDMARK_MODEL_PATH, allow_pickle=False) as data:
            layers: List[Tuple[np.ndarray, np.ndarray]] = []
            idx = 0
            while f"W{idx}" in data and f"b{idx}" in data:
                layers.append((data[f"W{idx}"].astype(np.float32), data[f"b{idx}"].astype(np.float32)))
                idx += 1
        if not layers:
            raise ValueError(f"Landmark weight archive {LANDMARK_MODEL_PATH} contains no layers.")
        self._weights = layers
        self._labels = json.loads(LANDMARK_LABELS_PATH.read_text(encoding="utf-8"))

    def predict(self, features: Sequence[float], target_slug: Optional[str] = None) -> Dict[str, object]:
        self._ensure_loaded()
        vec = validate_feature_vector(features)
        h = np.asarray(vec, dtype=np.float32).reshape(1, FEATURE_DIM)
        assert self._weights is not None
        for i, (w, b) in enumerate(self._weights):
            h = h @ w + b
            if i < len(self._weights) - 1:
                h = np.maximum(h, 0.0)
        logits = h[0]
        logits = logits - float(np.max(logits))
        exp_l = np.exp(logits)
        probs = exp_l / float(np.sum(exp_l))
        top_idx = int(np.argmax(probs))
        pred_slug = self._labels[top_idx]
        conf = float(probs[top_idx])
        spec = SIGN_BY_SLUG.get(pred_slug)

        order = np.argsort(probs)[::-1][:5]
        top_predictions = [
            {
                "slug": self._labels[int(i)],
                "label": SIGN_BY_SLUG[self._labels[int(i)]].label if self._labels[int(i)] in SIGN_BY_SLUG else self._labels[int(i)],
                "confidence": round(float(probs[int(i)]) * 100.0, 1),
            }
            for i in order
        ]
        return {
            "slug": pred_slug,
            "label": spec.label if spec else pred_slug,
            "devanagari": spec.devanagari if spec else "",
            "confidence": round(conf, 4),
            "confidence_pct": round(conf * 100.0, 1),
            "passed_threshold": conf >= 0.85,
            "matched_target": bool(target_slug and pred_slug == target_slug and conf >= 0.85),
            "top_predictions": top_predictions,
        }
