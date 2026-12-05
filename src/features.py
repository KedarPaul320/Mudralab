"""Anatomical ISL hand gesture renderer and OpenCV/NumPy feature extraction pipeline."""

from __future__ import annotations

import base64
import io
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.config import IMAGE_SIZE, SIGN_BY_SLUG

# Normalized (x, y) palm center & 5 finger chains: [thumb, index, middle, ring, pinky]
# Each finger is defined as a sequence of joint offsets relative to palm center (in hand-radius units),
# allowing anatomically faithful 5-finger articulated rendering and smooth phase interpolation.


def _polar(angle_deg: float, length: float) -> Tuple[float, float]:
    rad = math.radians(angle_deg)
    return (math.cos(rad) * length, -math.sin(rad) * length)


def _finger_chain(
    base: Tuple[float, float],
    angles: Tuple[float, float, float],
    lengths: Tuple[float, float, float],
) -> List[Tuple[float, float]]:
    pts = [base]
    x, y = base
    for ang, seg in zip(angles, lengths):
        dx, dy = _polar(ang, seg)
        x += dx
        y += dy
        pts.append((x, y))
    return pts


def _build_hand_skeleton(
    cx: float,
    cy: float,
    scale: float,
    finger_states: Dict[str, Tuple[float, float, float]],
    mirror_x: bool = False,
    rotation_deg: float = 0.0,
) -> Dict[str, object]:
    """Build anatomically grounded 5-finger articulated coordinates for one hand."""
    # Base attachment points around palm rim (normalized to 1.0 palm radius)
    bases = {
        "thumb": (-0.62, 0.25),
        "index": (-0.42, -0.58),
        "middle": (-0.12, -0.66),
        "ring": (0.18, -0.60),
        "pinky": (0.46, -0.46),
    }
    default_lengths = {
        "thumb": (0.38, 0.32, 0.24),
        "index": (0.48, 0.34, 0.24),
        "middle": (0.54, 0.38, 0.25),
        "ring": (0.48, 0.34, 0.23),
        "pinky": (0.38, 0.28, 0.20),
    }

    rad = math.radians(rotation_deg)
    cos_r, sin_r = math.cos(rad), math.sin(rad)

    def transform(pt: Tuple[float, float]) -> Tuple[float, float]:
        px, py = pt
        if mirror_x:
            px = -px
        rx = px * cos_r - py * sin_r
        ry = px * sin_r + py * cos_r
        return (cx + rx * scale, cy + ry * scale)

    palm_poly_norm = [
        (-0.56, -0.46),
        (-0.42, -0.62),
        (-0.12, -0.68),
        (0.18, -0.62),
        (0.50, -0.46),
        (0.58, 0.16),
        (0.42, 0.62),
        (-0.42, 0.62),
        (-0.66, 0.22),
    ]
    wrist_norm = [(-0.34, 0.60), (0.34, 0.60), (0.38, 1.08), (-0.38, 1.08)]

    fingers_out: Dict[str, List[Tuple[float, float]]] = {}
    for name in ("thumb", "index", "middle", "ring", "pinky"):
        angle_main, curl, spread = finger_states[name]
        # curl in [0.0 (straight), 1.0 (folded into palm)]
        l0, l1, l2 = default_lengths[name]
        shrink = 1.0 - 0.58 * curl
        a0 = angle_main + spread
        if name == "thumb":
            a1 = a0 - 18.0 * curl
            a2 = a1 - 24.0 * curl
        else:
            a1 = a0 - 14.0 * curl
            a2 = a1 - 22.0 * curl
        chain = _finger_chain(
            bases[name],
            (a0, a1, a2),
            (l0 * shrink, l1 * shrink * (1.0 - 0.18 * curl), l2 * shrink * (1.0 - 0.25 * curl)),
        )
        fingers_out[name] = [transform(p) for p in chain]

    return {
        "palm": [transform(p) for p in palm_poly_norm],
        "wrist": [transform(p) for p in wrist_norm],
        "fingers": fingers_out,
        "center": (cx, cy),
        "scale": scale,
    }


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _pose_spec(slug: str, phase: float) -> Tuple[List[Dict[str, object]], List[Tuple[str, Tuple[float, float], Tuple[float, float]]]]:
    """Return hand skeleton specs + motion cue vectors in normalized [0..1] canvas space."""
    # Smooth ease in/out oscillation centered on peak posture around phase=0.55
    p = max(0.0, min(1.0, phase))
    osc = math.sin(p * math.pi)  # 0 -> 1 -> 0
    wave = math.sin(p * 2.0 * math.pi)
    motions: List[Tuple[str, Tuple[float, float], Tuple[float, float]]] = []

    open_hand = {
        "thumb": (146, 0.0, 6),
        "index": (102, 0.0, 4),
        "middle": (90, 0.0, 0),
        "ring": (78, 0.0, -4),
        "pinky": (64, 0.0, -8),
    }
    flat_joined = {
        "thumb": (118, 0.15, 0),
        "index": (94, 0.0, 0),
        "middle": (90, 0.0, 0),
        "ring": (86, 0.0, 0),
        "pinky": (82, 0.0, 0),
    }
    closed_fist = {
        "thumb": (42, 0.85, 0),
        "index": (85, 0.92, 0),
        "middle": (90, 0.94, 0),
        "ring": (94, 0.94, 0),
        "pinky": (98, 0.92, 0),
    }

    hands: List[Dict[str, object]] = []

    if slug == "namaste":
        gap = _lerp(0.11, 0.045, osc)
        tilt = _lerp(12.0, 4.0, osc)
        hands.append(_build_hand_skeleton(0.5 - gap, 0.56, 0.175, flat_joined, mirror_x=True, rotation_deg=tilt))
        hands.append(_build_hand_skeleton(0.5 + gap, 0.56, 0.175, flat_joined, mirror_x=False, rotation_deg=-tilt))
        motions.append(("arrow", (0.28, 0.56), (0.41, 0.56)))
        motions.append(("arrow", (0.72, 0.56), (0.59, 0.56)))

    elif slug == "hello":
        rot = 10.0 * wave
        dx = 0.035 * wave
        hands.append(_build_hand_skeleton(0.50 + dx, 0.56, 0.215, open_hand, mirror_x=False, rotation_deg=rot))
        motions.append(("arc", (0.30, 0.22), (0.70, 0.22)))

    elif slug == "thank-you":
        dy = _lerp(-0.05, 0.06, p)
        rot = _lerp(42.0, 58.0, p)
        hands.append(_build_hand_skeleton(0.46 + 0.06 * p, 0.52 + dy, 0.205, flat_joined, mirror_x=False, rotation_deg=rot))
        motions.append(("arrow", (0.42, 0.34), (0.70, 0.60)))

    elif slug == "please":
        ang = p * 2.0 * math.pi
        cx = 0.52 + 0.045 * math.cos(ang)
        cy = 0.55 + 0.045 * math.sin(ang)
        hands.append(_build_hand_skeleton(cx, cy, 0.20, flat_joined, mirror_x=False, rotation_deg=-88.0))
        motions.append(("circle", (0.52, 0.55), (0.14, 0.14)))

    elif slug == "yes":
        nod = 10.0 * math.sin(p * 4.0 * math.pi)
        hands.append(_build_hand_skeleton(0.50, 0.56 + 0.025 * math.sin(p * 4.0 * math.pi), 0.22, closed_fist, rotation_deg=nod))
        motions.append(("arrow", (0.74, 0.38), (0.74, 0.64)))

    elif slug == "no":
        pinch = 0.35 * (0.5 + 0.5 * math.sin(p * 4.0 * math.pi))
        no_hand = {
            "thumb": (146 - 34 * pinch, 0.12 + 0.22 * pinch, 0),
            "index": (118 - 16 * pinch, 0.08 + 0.24 * pinch, 0),
            "middle": (104 - 14 * pinch, 0.08 + 0.24 * pinch, 0),
            "ring": (84, 0.94, 0),
            "pinky": (78, 0.94, 0),
        }
        hands.append(_build_hand_skeleton(0.50, 0.58, 0.215, no_hand, rotation_deg=-40.0))
        motions.append(("arrow", (0.34, 0.34), (0.45, 0.44)))

    elif slug == "help":
        lift = _lerp(0.05, -0.06, osc)
        base_palm = {
            "thumb": (140, 0.1, 0),
            "index": (96, 0.05, 0),
            "middle": (90, 0.05, 0),
            "ring": (84, 0.05, 0),
            "pinky": (78, 0.05, 0),
        }
        thumbs_up = {
            "thumb": (108, 0.0, 0),
            "index": (85, 0.92, 0),
            "middle": (90, 0.94, 0),
            "ring": (94, 0.94, 0),
            "pinky": (98, 0.92, 0),
        }
        hands.append(_build_hand_skeleton(0.50, 0.70 + lift, 0.165, base_palm, mirror_x=True, rotation_deg=-86.0))
        hands.append(_build_hand_skeleton(0.49, 0.52 + lift, 0.17, thumbs_up, mirror_x=False, rotation_deg=6.0))
        motions.append(("arrow", (0.78, 0.66), (0.78, 0.36)))

    elif slug == "letter-a":
        # Two-handed ISL Letter A: right index taps left extended thumb tip
        reach = _lerp(0.05, 0.0, osc)
        left_open = {
            "thumb": (132, 0.0, 4),
            "index": (102, 0.18, 2),
            "middle": (90, 0.22, 0),
            "ring": (78, 0.25, -2),
            "pinky": (66, 0.28, -4),
        }
        right_point = {
            "thumb": (55, 0.85, 0),
            "index": (155, 0.0, 0),
            "middle": (90, 0.94, 0),
            "ring": (92, 0.94, 0),
            "pinky": (96, 0.94, 0),
        }
        hands.append(_build_hand_skeleton(0.35, 0.60, 0.165, left_open, mirror_x=True, rotation_deg=-10.0))
        hands.append(_build_hand_skeleton(0.67 + reach, 0.54, 0.165, right_point, mirror_x=False, rotation_deg=12.0))
        motions.append(("arrow", (0.70, 0.34), (0.50, 0.38)))

    elif slug == "letter-b":
        # Two-handed ISL Letter B: dual curved rings touching at center
        gap = _lerp(0.165, 0.118, osc)
        ring_hand = {
            "thumb": (132, 0.32, 0),
            "index": (122, 0.42, 0),
            "middle": (115, 0.45, 0),
            "ring": (108, 0.46, 0),
            "pinky": (102, 0.48, 0),
        }
        hands.append(_build_hand_skeleton(0.50 - gap, 0.58, 0.17, ring_hand, mirror_x=True, rotation_deg=14.0))
        hands.append(_build_hand_skeleton(0.50 + gap, 0.58, 0.17, ring_hand, mirror_x=False, rotation_deg=-14.0))
        motions.append(("arrow", (0.30, 0.58), (0.40, 0.58)))
        motions.append(("arrow", (0.70, 0.58), (0.60, 0.58)))

    elif slug == "letter-c":
        c_curl = _lerp(0.28, 0.36, osc)
        c_hand = {
            "thumb": (200, 0.18, 0),
            "index": (140, c_curl, 0),
            "middle": (136, c_curl, 0),
            "ring": (132, c_curl + 0.04, 0),
            "pinky": (126, c_curl + 0.08, 0),
        }
        hands.append(_build_hand_skeleton(0.54, 0.58, 0.22, c_hand, rotation_deg=12.0))

    elif slug == "letter-l":
        l_hand = {
            "thumb": (178, 0.0, 0),
            "index": (92, 0.0, 0),
            "middle": (88, 0.94, 0),
            "ring": (86, 0.94, 0),
            "pinky": (84, 0.94, 0),
        }
        hands.append(_build_hand_skeleton(0.54, 0.60, 0.22, l_hand, rotation_deg=_lerp(-3.0, 3.0, osc)))

    elif slug == "letter-v":
        v_spread = _lerp(12.0, 18.0, osc)
        v_hand = {
            "thumb": (58, 0.85, 0),
            "index": (94, 0.0, v_spread),
            "middle": (88, 0.0, -v_spread),
            "ring": (84, 0.94, 0),
            "pinky": (80, 0.94, 0),
        }
        hands.append(_build_hand_skeleton(0.50, 0.60, 0.22, v_hand, rotation_deg=0.0))

    elif slug == "letter-y":
        y_hand = {
            "thumb": (166, 0.0, 4),
            "index": (94, 0.94, 0),
            "middle": (90, 0.94, 0),
            "ring": (86, 0.94, 0),
            "pinky": (26, 0.0, -4),
        }
        hands.append(_build_hand_skeleton(0.50, 0.58, 0.22, y_hand, rotation_deg=_lerp(-6.0, 6.0, wave)))

    elif slug == "number-1":
        n1_hand = {
            "thumb": (55, 0.88, 0),
            "index": (90, 0.0, 0),
            "middle": (88, 0.94, 0),
            "ring": (84, 0.94, 0),
            "pinky": (80, 0.94, 0),
        }
        hands.append(_build_hand_skeleton(0.50, 0.61, 0.225, n1_hand, rotation_deg=0.0))

    elif slug == "number-2":
        n2_hand = {
            "thumb": (56, 0.86, 0),
            "index": (96, 0.0, 6),
            "middle": (86, 0.0, -6),
            "ring": (82, 0.94, 0),
            "pinky": (78, 0.94, 0),
        }
        hands.append(_build_hand_skeleton(0.50, 0.61, 0.22, n2_hand, rotation_deg=-4.0))

    elif slug == "number-3":
        n3_hand = {
            "thumb": (48, 0.86, 0),
            "index": (106, 0.0, 4),
            "middle": (90, 0.0, 0),
            "ring": (74, 0.0, -4),
            "pinky": (74, 0.94, 0),
        }
        hands.append(_build_hand_skeleton(0.50, 0.61, 0.22, n3_hand, rotation_deg=0.0))

    elif slug == "number-4":
        n4_hand = {
            "thumb": (38, 0.90, 0),
            "index": (106, 0.0, 4),
            "middle": (94, 0.0, 2),
            "ring": (82, 0.0, -2),
            "pinky": (68, 0.0, -6),
        }
        hands.append(_build_hand_skeleton(0.50, 0.61, 0.215, n4_hand, rotation_deg=0.0))

    elif slug == "number-5":
        n5_hand = {
            "thumb": (152, 0.0, 8),
            "index": (108, 0.0, 6),
            "middle": (90, 0.0, 0),
            "ring": (72, 0.0, -6),
            "pinky": (54, 0.0, -8),
        }
        hands.append(_build_hand_skeleton(0.50, 0.61, 0.215, n5_hand, rotation_deg=0.0))

    elif slug == "good-morning":
        rise = _lerp(0.10, -0.10, osc)
        base_arm = {
            "thumb": (140, 0.15, 0),
            "index": (94, 0.05, 0),
            "middle": (90, 0.05, 0),
            "ring": (86, 0.05, 0),
            "pinky": (82, 0.05, 0),
        }
        hands.append(_build_hand_skeleton(0.46, 0.72, 0.16, base_arm, mirror_x=True, rotation_deg=-84.0))
        hands.append(_build_hand_skeleton(0.54, 0.56 + rise, 0.185, open_hand, mirror_x=False, rotation_deg=_lerp(-14.0, 8.0, osc)))
        motions.append(("arrow", (0.76, 0.68), (0.76, 0.34)))

    elif slug == "sorry":
        ang = p * 2.0 * math.pi
        cx = 0.54 + 0.045 * math.cos(ang)
        cy = 0.56 + 0.045 * math.sin(ang)
        sorry_fist = {
            "thumb": (132, 0.25, 0),
            "index": (86, 0.92, 0),
            "middle": (90, 0.94, 0),
            "ring": (94, 0.94, 0),
            "pinky": (98, 0.92, 0),
        }
        hands.append(_build_hand_skeleton(cx, cy, 0.21, sorry_fist, rotation_deg=-84.0))
        motions.append(("circle", (0.54, 0.56), (0.14, 0.14)))

    elif slug == "water":
        tilt = _lerp(-12.0, 22.0, osc)
        cup_hand = {
            "thumb": (182, 0.22, 0),
            "index": (132, 0.36, 0),
            "middle": (128, 0.38, 0),
            "ring": (124, 0.40, 0),
            "pinky": (118, 0.42, 0),
        }
        hands.append(_build_hand_skeleton(0.52, 0.58 - 0.03 * osc, 0.215, cup_hand, rotation_deg=tilt))
        motions.append(("arc", (0.34, 0.30), (0.64, 0.30)))

    elif slug == "food":
        tap = 0.055 * osc
        pinch_hand = {
            "thumb": (124, 0.34, 0),
            "index": (110, 0.42, 0),
            "middle": (98, 0.44, 0),
            "ring": (86, 0.46, 0),
            "pinky": (74, 0.48, 0),
        }
        hands.append(_build_hand_skeleton(0.50, 0.62 - tap, 0.205, pinch_hand, rotation_deg=-18.0))
        motions.append(("arrow", (0.68, 0.62), (0.58, 0.44)))

    elif slug == "family":
        spread = _lerp(0.09, 0.17, osc)
        f_ring = {
            "thumb": (138, 0.35, 0),
            "index": (124, 0.42, 0),
            "middle": (96, 0.08, 2),
            "ring": (84, 0.08, -2),
            "pinky": (70, 0.10, -5),
        }
        hands.append(_build_hand_skeleton(0.50 - spread, 0.58, 0.165, f_ring, mirror_x=True, rotation_deg=18.0 * osc))
        hands.append(_build_hand_skeleton(0.50 + spread, 0.58, 0.165, f_ring, mirror_x=False, rotation_deg=-18.0 * osc))
        motions.append(("circle", (0.50, 0.56), (0.20, 0.12)))

    elif slug == "friend":
        flip = 18.0 * wave
        hook_idx = {
            "thumb": (55, 0.86, 0),
            "index": (118, 0.36, 0),
            "middle": (90, 0.94, 0),
            "ring": (86, 0.94, 0),
            "pinky": (82, 0.94, 0),
        }
        hands.append(_build_hand_skeleton(0.41, 0.58, 0.165, hook_idx, mirror_x=True, rotation_deg=24.0 + flip))
        hands.append(_build_hand_skeleton(0.59, 0.56, 0.165, hook_idx, mirror_x=False, rotation_deg=-24.0 - flip))
        motions.append(("arc", (0.34, 0.32), (0.66, 0.32)))

    elif slug == "number-6":
        n6_hand = {
            "thumb": (48, 0.84, 0),
            "index": (92, 0.94, 0),
            "middle": (88, 0.94, 0),
            "ring": (84, 0.94, 0),
            "pinky": (72, 0.0, -4),
        }
        hands.append(_build_hand_skeleton(0.50, 0.61, 0.22, n6_hand, rotation_deg=0.0))

    elif slug == "number-7":
        n7_hand = {
            "thumb": (112, 0.34, 0),
            "index": (104, 0.0, 4),
            "middle": (90, 0.0, 0),
            "ring": (84, 0.52, 0),
            "pinky": (68, 0.0, -6),
        }
        hands.append(_build_hand_skeleton(0.50, 0.61, 0.22, n7_hand, rotation_deg=0.0))

    elif slug == "number-8":
        n8_hand = {
            "thumb": (108, 0.36, 0),
            "index": (106, 0.0, 4),
            "middle": (90, 0.54, 0),
            "ring": (78, 0.0, -2),
            "pinky": (64, 0.0, -6),
        }
        hands.append(_build_hand_skeleton(0.50, 0.61, 0.22, n8_hand, rotation_deg=0.0))

    elif slug == "number-9":
        n9_hand = {
            "thumb": (120, 0.36, 0),
            "index": (104, 0.54, 0),
            "middle": (92, 0.0, 2),
            "ring": (80, 0.0, -2),
            "pinky": (66, 0.0, -6),
        }
        hands.append(_build_hand_skeleton(0.50, 0.61, 0.22, n9_hand, rotation_deg=0.0))

    else:
        hands.append(_build_hand_skeleton(0.50, 0.60, 0.21, open_hand))

    return hands, motions


def render_hand_pose(
    slug: str,
    phase: float = 0.55,
    size: int = 320,
    rng: Optional[np.random.Generator] = None,
    style: str = "tutorial",
) -> np.ndarray:
    """Render an RGB image (H, W, 3) uint8 of an ISL hand sign posture.

    style='tutorial' draws crisp high-contrast educational illustration frames with joint markers and motion arrows.
    style='ml' draws clean studio hand silhouettes with diverse natural lighting & background jitter for training.
    """
    hands, motions = _pose_spec(slug, phase)

    dx, dy, scale_mul, angle_jitter = 0.0, 0.0, 1.0, 0.0
    bg_color = (244, 246, 250)
    skin_fill = (214, 157, 118)
    skin_outline = (118, 76, 52)
    joint_color = (29, 78, 216)

    if rng is not None:
        dx = float(rng.uniform(-0.075, 0.075))
        dy = float(rng.uniform(-0.075, 0.075))
        scale_mul = float(rng.uniform(0.84, 1.16))
        angle_jitter = float(rng.uniform(-12.0, 12.0))
        # Vary room/background tones (light walls, warm indoor, cool studio, darker backdrop)
        bg_mode = int(rng.integers(0, 4))
        if bg_mode == 0:
            bg_base = int(rng.integers(215, 250))
            bg_color = (bg_base, bg_base + int(rng.integers(-5, 5)), min(255, bg_base + int(rng.integers(-4, 8))))
        elif bg_mode == 1:
            bg_color = (int(rng.integers(180, 230)), int(rng.integers(170, 220)), int(rng.integers(155, 205)))
        elif bg_mode == 2:
            bg_color = (int(rng.integers(60, 130)), int(rng.integers(70, 135)), int(rng.integers(80, 145)))
        else:
            bg_color = (int(rng.integers(195, 240)), int(rng.integers(205, 245)), int(rng.integers(215, 252)))

        tone = float(rng.uniform(0.68, 1.15))
        skin_fill = (
            int(np.clip(210 * tone, 108, 242)),
            int(np.clip(152 * tone, 72, 198)),
            int(np.clip(112 * tone, 52, 165)),
        )
        skin_outline = (max(30, skin_fill[0] - 78), max(24, skin_fill[1] - 66), max(20, skin_fill[2] - 54))

    img = Image.new("RGB", (size, size), bg_color)
    draw = ImageDraw.Draw(img)

    if style == "tutorial":
        step = max(24, size // 10)
        for g in range(step, size, step):
            draw.line([(g, 0), (g, size)], fill=(234, 238, 245), width=1)
            draw.line([(0, g), (size, g)], fill=(234, 238, 245), width=1)
        margin = int(size * 0.08)
        corner = int(size * 0.06)
        c_col = (203, 213, 225)
        for cx0, cy0, sx, sy in [
            (margin, margin, 1, 1),
            (size - margin, margin, -1, 1),
            (margin, size - margin, 1, -1),
            (size - margin, size - margin, -1, -1),
        ]:
            draw.line([(cx0, cy0), (cx0 + sx * corner, cy0)], fill=c_col, width=2)
            draw.line([(cx0, cy0), (cx0, cy0 + sy * corner)], fill=c_col, width=2)

    rad_j = math.radians(angle_jitter)
    cos_j, sin_j = math.cos(rad_j), math.sin(rad_j)

    def to_px(pt: Tuple[float, float]) -> Tuple[float, float]:
        x, y = pt[0] - 0.5, pt[1] - 0.5
        rx = (x * cos_j - y * sin_j) * scale_mul + 0.5 + dx
        ry = (x * sin_j + y * cos_j) * scale_mul + 0.5 + dy
        return (rx * size, ry * size)

    if style == "tutorial":
        cue_col = (29, 78, 216)
        for kind, p0, p1 in motions:
            x0, y0 = to_px(p0)
            x1, y1 = to_px(p1)
            if kind == "arrow":
                draw.line([(x0, y0), (x1, y1)], fill=cue_col, width=max(2, size // 110))
                ang = math.atan2(y1 - y0, x1 - x0)
                head = max(7, size // 34)
                left_pt = (x1 - head * math.cos(ang - 0.5), y1 - head * math.sin(ang - 0.5))
                right_pt = (x1 - head * math.cos(ang + 0.5), y1 - head * math.sin(ang + 0.5))
                draw.polygon([(x1, y1), left_pt, right_pt], fill=cue_col)
            elif kind == "arc":
                bbox = [min(x0, x1), y0 - size * 0.08, max(x0, x1), y0 + size * 0.14]
                draw.arc(bbox, start=200, end=340, fill=cue_col, width=max(2, size // 110))
            elif kind == "circle":
                r = p1[0] * size
                draw.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], outline=cue_col, width=max(2, size // 115))

    for hand in hands:
        scale_px = float(hand["scale"]) * size * scale_mul
        wrist_pts = [to_px(p) for p in hand["wrist"]]
        palm_pts = [to_px(p) for p in hand["palm"]]
        if style == "tutorial":
            sh_off = max(2, size // 90)
            draw.polygon([(x + sh_off, y + sh_off) for x, y in wrist_pts], fill=(220, 226, 236))
            draw.polygon([(x + sh_off, y + sh_off) for x, y in palm_pts], fill=(220, 226, 236))

        draw.polygon(wrist_pts, fill=skin_fill, outline=skin_outline)
        draw.polygon(palm_pts, fill=skin_fill, outline=skin_outline)

        fingers: Dict[str, List[Tuple[float, float]]] = hand["fingers"]
        widths = {"thumb": 0.25, "index": 0.21, "middle": 0.22, "ring": 0.20, "pinky": 0.17}

        for fname, pts in fingers.items():
            px_pts = [to_px(p) for p in pts]
            seg_w = max(3, int(scale_px * widths[fname]))
            outline_pad = max(2, int(round(size / 85.0)))
            for a, b in zip(px_pts[:-1], px_pts[1:]):
                draw.line([a, b], fill=skin_outline, width=seg_w + outline_pad)
            for a, b in zip(px_pts[:-1], px_pts[1:]):
                draw.line([a, b], fill=skin_fill, width=seg_w)
            for idx, (jx, jy) in enumerate(px_pts):
                r = max(2, seg_w // 2)
                draw.ellipse([jx - r - 1, jy - r - 1, jx + r + 1, jy + r + 1], fill=skin_outline)
                draw.ellipse([jx - r, jy - r, jx + r, jy + r], fill=skin_fill)
                if style == "tutorial" and idx in (1, 3):
                    kr = max(2, size // 95)
                    col = joint_color if idx == 3 else (180, 83, 9)
                    draw.ellipse([jx - kr, jy - kr, jx + kr, jy + kr], fill=col)

        draw.polygon(palm_pts, fill=skin_fill, outline=skin_outline)
        if style == "tutorial":
            cx_px, cy_px = to_px(hand["center"])
            pr = max(3, size // 75)
            draw.ellipse([cx_px - pr, cy_px - pr, cx_px + pr, cy_px + pr], fill=joint_color, outline=(255, 255, 255))

    arr = np.asarray(img, dtype=np.uint8)
    if rng is not None:
        noise = rng.normal(0.0, 5.5, size=arr.shape)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return arr


def _center_square_rgb(rgb_image: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Center-crop any RGB image to a square and resize cleanly to (size, size, 3) uint8."""
    if rgb_image.ndim != 3 or rgb_image.shape[2] < 3:
        raise ValueError("Input image must be an RGB array with shape (H, W, 3).")
    rgb = rgb_image[:, :, :3].astype(np.uint8)
    h, w = rgb.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    square = rgb[y0 : y0 + side, x0 : x0 + side]
    if side == size:
        return square.copy()
    return np.asarray(
        Image.fromarray(square).resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )


def _otsu_threshold(gray: np.ndarray) -> int:
    """Compute classic Otsu's global threshold on a uint8 grayscale image in pure NumPy."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 128
    bins = np.arange(256, dtype=np.float64)
    weight1 = np.cumsum(hist)
    weight2 = total - weight1
    mean1 = np.cumsum(hist * bins) / np.maximum(weight1, 1e-12)
    mean2 = (np.sum(hist * bins) - np.cumsum(hist * bins)) / np.maximum(weight2, 1e-12)
    between = weight1[:-1] * weight2[:-1] * (mean1[:-1] - mean2[:-1]) ** 2
    return int(np.argmax(between))


def _binary_dilate_3x3(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
        | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
        | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
    )


def _binary_erode_3x3(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2] & p[:-2, 1:-1] & p[:-2, 2:]
        & p[1:-1, :-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
        & p[2:, :-2] & p[2:, 1:-1] & p[2:, 2:]
    )


def _sobel_edges_norm(gray_u8: np.ndarray) -> np.ndarray:
    """Compute normalized [0, 1] edge map from a uint8 grayscale array using 3x3 Sobel kernels."""
    g = gray_u8.astype(np.float32)
    p = np.pad(g, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    mag = np.hypot(gx, gy)
    return (mag >= 95.0).astype(np.float32)


def compute_hand_diagnostics(resized_rgb: np.ndarray) -> Tuple[Dict[str, object], np.ndarray]:
    """Compute foreground hand framing diagnostics and edge overlay from a resized RGB square."""
    sz = resized_rgb.shape[0]
    r = resized_rgb[:, :, 0].astype(np.float32)
    g = resized_rgb[:, :, 1].astype(np.float32)
    b = resized_rgb[:, :, 2].astype(np.float32)

    gray_f = 0.299 * r + 0.587 * g + 0.114 * b
    gray = np.clip(gray_f, 0, 255).astype(np.uint8)
    blurred = np.asarray(
        Image.fromarray(gray).filter(ImageFilter.GaussianBlur(radius=1.0)),
        dtype=np.uint8,
    )

    # ITU-R BT.601 YCrCb conversion for skin-tone foreground detection
    cr = np.clip((r - gray_f) * 0.713 + 128.0, 0, 255)
    cb = np.clip((b - gray_f) * 0.564 + 128.0, 0, 255)
    skin_mask = (cr >= 130.0) & (cr <= 185.0) & (cb >= 75.0) & (cb <= 135.0)

    thresh = _otsu_threshold(blurred)
    otsu_mask = blurred <= thresh
    skin_ratio = float(np.count_nonzero(skin_mask)) / float(sz * sz)

    if 0.03 <= skin_ratio <= 0.78:
        fg_mask = skin_mask | (otsu_mask & skin_mask)
        if skin_ratio < 0.08:
            fg_mask = fg_mask | otsu_mask
    else:
        fg_mask = otsu_mask

    # Morphological open (erode -> dilate) then close (dilate -> erode)
    fg_mask = _binary_dilate_3x3(_binary_erode_3x3(fg_mask))
    fg_mask = _binary_erode_3x3(_binary_dilate_3x3(fg_mask))

    edges = _sobel_edges_norm(blurred)
    hand_area_ratio = float(np.count_nonzero(fg_mask)) / float(sz * sz)
    bbox = [sz // 8, sz // 8, sz - sz // 4, sz - sz // 4]
    coords = np.argwhere(fg_mask)
    if coords.size > 0:
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        bbox = [int(x_min), int(y_min), max(1, int(x_max - x_min + 1)), max(1, int(y_max - y_min + 1))]

    diagnostics: Dict[str, object] = {
        "hand_detected": bool(0.015 <= hand_area_ratio <= 0.92),
        "hand_area_ratio": round(hand_area_ratio, 4),
        "bbox_norm": [
            round(bbox[0] / sz, 3),
            round(bbox[1] / sz, 3),
            round(bbox[2] / sz, 3),
            round(bbox[3] / sz, 3),
        ],
        "edge_density": round(float(edges.mean()), 4),
    }
    return diagnostics, edges


def extract_gesture_tensor(rgb_image: np.ndarray, size: int = IMAGE_SIZE) -> Tuple[np.ndarray, Dict[str, object]]:
    """Convert any RGB image into the normalized (IMAGE_SIZE, IMAGE_SIZE, 3) float32 [0, 1] RGB tensor
    expected by our MobileNetV2 transfer-learning classifier, plus hand-framing diagnostics.
    """
    resized = _center_square_rgb(rgb_image, size=size)
    diagnostics, _ = compute_hand_diagnostics(resized)
    tensor = resized.astype(np.float32) / 255.0
    return tensor, diagnostics


def render_annotated_preview_b64(rgb_image: np.ndarray, tensor: np.ndarray, bbox_norm: List[float], label: str) -> str:
    """Create a crisp annotated framing preview PNG encoded as a base64 data URI."""
    square = _center_square_rgb(rgb_image, size=224)
    pil_img = Image.fromarray(square.copy())

    # Subtle edge-clarity corner inset
    gray = np.asarray(pil_img.convert("L").filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=np.uint8)
    edges = _sobel_edges_norm(gray)
    edge_rgb = np.where(
        edges[:, :, None] > 0.5,
        np.array([29, 78, 216], dtype=np.uint8),
        np.array([241, 245, 249], dtype=np.uint8),
    )
    inset_pil = Image.fromarray(edge_rgb).resize((64, 64), Image.Resampling.NEAREST)
    pil_img.paste(inset_pil, (152, 8))

    draw = ImageDraw.Draw(pil_img)
    bx = int(bbox_norm[0] * 224)
    by = int(bbox_norm[1] * 224)
    bw = max(12, int(bbox_norm[2] * 224))
    bh = max(12, int(bbox_norm[3] * 224))
    draw.rectangle([bx, by, min(223, bx + bw), min(223, by + bh)], outline=(29, 78, 216), width=2)
    draw.rectangle([152, 8, 216, 72], outline=(148, 163, 184), width=1)

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode JPEG/PNG/WebP bytes into an RGB uint8 NumPy array."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def get_sign_spec(slug: str):
    return SIGN_BY_SLUG.get(slug)
