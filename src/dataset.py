"""Unified multi-source ISL dataset builder (real Kaggle photos + everyday word gestures) and tutorial media builder."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from src.config import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    DATASET_PATH,
    IMAGE_SIZE,
    ISL_SIGNS,
    PROCESSED_DATA_DIR,
    SAMPLES_DIR,
    SLUG_TO_KAGGLE_CODE,
    TUTORIAL_FRAME_COUNT,
    TUTORIALS_DIR,
)
from src.features import _center_square_rgb, render_hand_pose
from src.kaggle_isl import (
    collect_combined_static_sources,
    get_curated_real_image_paths,
    sync_kaggle_isl_dataset,
)


def _evenly_spaced_indices(n: int, k: int) -> List[int]:
    if n <= 0 or k <= 0:
        return []
    if n <= k:
        return list(range(n))
    if k == 1:
        return [n // 2]
    step = (n - 1) / float(k - 1)
    return [int(round(i * step)) for i in range(k)]


def _load_rgb_square(path: Path, size: int = IMAGE_SIZE) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return _center_square_rgb(arr, size=size)


def build_gesture_dataset(
    samples_per_class: int = 100,
    seed: int = 42,
    force: bool = False,
    download_secondary: bool = False,
) -> Tuple[Path, Dict[str, object]]:
    """Build a unified stratified RGB dataset combining real Kaggle ISL photos (1-9, A-Z)
    and diverse multi-lighting everyday word signs, saved compactly as uint8 .npz.
    """
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATASET_PATH.exists() and not force:
        with np.load(DATASET_PATH, allow_pickle=False) as existing:
            if (
                "X_train" in existing
                and existing["X_train"].shape[1:] == (IMAGE_SIZE, IMAGE_SIZE, 3)
                and "class_names" in existing
                and list(existing["class_names"].tolist()) == CLASS_NAMES
            ):
                return DATASET_PATH, {"reused_cached": True}

    rng = np.random.default_rng(seed)

    # Ensure curated real Kaggle photos are synced & discover all available cached Kaggle sources
    try:
        static_sources = collect_combined_static_sources(
            download_missing_primary=True,
            download_secondary=download_secondary,
        )
    except Exception:
        static_sources = {}

    x_train_list: List[np.ndarray] = []
    y_train_list: List[int] = []
    x_val_list: List[np.ndarray] = []
    y_val_list: List[int] = []
    x_test_list: List[np.ndarray] = []
    y_test_list: List[int] = []

    real_photo_count = 0
    rendered_photo_count = 0
    sources_used = sorted(static_sources.keys())

    for slug in CLASS_NAMES:
        cls_idx = CLASS_TO_INDEX[slug]
        kaggle_code = SLUG_TO_KAGGLE_CODE.get(slug)

        # Gather real image paths grouped by dataset source for clean block-aware splitting
        per_source_paths: List[List[Path]] = []
        if kaggle_code:
            for handle, cls_map in static_sources.items():
                paths = cls_map.get(kaggle_code, [])
                if paths:
                    per_source_paths.append(paths)

        # Fallback to curated on-disk real photos if full Kaggle cache is unavailable
        if not per_source_paths:
            curated_paths = get_curated_real_image_paths(slug)
            if curated_paths:
                per_source_paths.append(curated_paths)

        cls_train: List[np.ndarray] = []
        cls_val: List[np.ndarray] = []
        cls_test: List[np.ndarray] = []

        if per_source_paths:
            per_src_quota = max(12, samples_per_class // len(per_source_paths))
            for src_paths in per_source_paths:
                # Contiguous block split (70% train / 15% val / 15% test) prevents near-duplicate frame leakage
                n_all = len(src_paths)
                if n_all >= 10:
                    cut_train = int(n_all * 0.70)
                    cut_val = int(n_all * 0.85)
                    train_pool = src_paths[:cut_train]
                    val_pool = src_paths[cut_train:cut_val]
                    test_pool = src_paths[cut_val:]
                else:
                    train_pool = src_paths
                    val_pool = src_paths[: max(1, n_all // 3)]
                    test_pool = src_paths[-max(1, n_all // 3) :]

                q_train = max(8, int(round(per_src_quota * 0.70)))
                q_val = max(2, int(round(per_src_quota * 0.15)))
                q_test = max(2, per_src_quota - q_train - q_val)

                for pool, target_list, q in (
                    (train_pool, cls_train, q_train),
                    (val_pool, cls_val, q_val),
                    (test_pool, cls_test, q_test),
                ):
                    for idx in _evenly_spaced_indices(len(pool), q):
                        try:
                            target_list.append(_load_rgb_square(pool[idx], size=IMAGE_SIZE))
                            real_photo_count += 1
                        except Exception:
                            continue

        # Ensure every class (including everyday conversational words) has balanced train/val/test samples
        need_train = max(0, int(round(samples_per_class * 0.70)) - len(cls_train))
        need_val = max(0, int(round(samples_per_class * 0.15)) - len(cls_val))
        need_test = max(0, samples_per_class - int(round(samples_per_class * 0.85)) - len(cls_test))

        for target_list, needed in ((cls_train, need_train), (cls_val, need_val), (cls_test, need_test)):
            for i in range(needed):
                phase = float(rng.uniform(0.32, 0.78))
                render_sz = 224 if (i % 2 == 0) else 160
                rgb = render_hand_pose(slug, phase=phase, size=render_sz, rng=rng, style="ml")
                resized_rgb = np.asarray(
                    Image.fromarray(rgb).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
                target_list.append(resized_rgb)
                rendered_photo_count += 1

        x_train_list.extend(cls_train)
        y_train_list.extend([cls_idx] * len(cls_train))
        x_val_list.extend(cls_val)
        y_val_list.extend([cls_idx] * len(cls_val))
        x_test_list.extend(cls_test)
        y_test_list.extend([cls_idx] * len(cls_test))

    X_train = np.asarray(x_train_list, dtype=np.uint8)
    y_train = np.asarray(y_train_list, dtype=np.int32)
    X_val = np.asarray(x_val_list, dtype=np.uint8)
    y_val = np.asarray(y_val_list, dtype=np.int32)
    X_test = np.asarray(x_test_list, dtype=np.uint8)
    y_test = np.asarray(y_test_list, dtype=np.int32)

    # Deterministically shuffle each split independently
    for X_arr, y_arr in ((X_train, y_train), (X_val, y_val), (X_test, y_test)):
        perm = rng.permutation(len(y_arr))
        X_arr[:] = X_arr[perm]
        y_arr[:] = y_arr[perm]

    np.savez_compressed(
        DATASET_PATH,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        class_names=np.asarray(CLASS_NAMES),
    )
    meta = {
        "reused_cached": False,
        "sources_used": sources_used,
        "real_photo_count": real_photo_count,
        "rendered_photo_count": rendered_photo_count,
        "total_images": int(len(y_train) + len(y_val) + len(y_test)),
    }
    return DATASET_PATH, meta


def load_gesture_dataset() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not DATASET_PATH.exists():
        build_gesture_dataset()
    data = np.load(DATASET_PATH)
    X_train = data["X_train"].astype(np.float32) / 255.0
    X_val = data["X_val"].astype(np.float32) / 255.0
    X_test = data["X_test"].astype(np.float32) / 255.0
    return (
        X_train,
        data["y_train"],
        X_val,
        data["y_val"],
        X_test,
        data["y_test"],
    )


def build_tutorial_media_assets(force: bool = False, sync_kaggle: bool = False) -> None:
    """Build tutorial media for all 48 lessons:
    - All 35 static lessons (A-Z, 1-9) use curated multi-angle real Kaggle photo sequences for .webp thumbnails & samples.
    - Everyday conversational word lessons use curated INCLUDE real frames when available, or crisp 16-frame animated guides.
    """
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    TUTORIALS_DIR.mkdir(parents=True, exist_ok=True)

    if sync_kaggle:
        try:
            sync_kaggle_isl_dataset(samples_per_class=TUTORIAL_FRAME_COUNT)
        except Exception:
            pass

    for sign in ISL_SIGNS:
        slug = sign.slug
        sample_path = SAMPLES_DIR / f"{slug}.png"
        anim_path = TUTORIALS_DIR / f"{slug}.webp"
        frames_dir = TUTORIALS_DIR / slug
        frames_dir.mkdir(parents=True, exist_ok=True)

        real_paths = get_curated_real_image_paths(slug)
        if real_paths:
            # Build crisp real-photo animated WebP thumbnail & center sample PNG
            if not anim_path.exists() or not sample_path.exists() or force:
                pil_frames: List[Image.Image] = []
                for p in real_paths[:TUTORIAL_FRAME_COUNT]:
                    try:
                        with Image.open(p) as im:
                            sq = Image.fromarray(_center_square_rgb(np.asarray(im.convert("RGB")), size=320))
                            pil_frames.append(sq)
                    except Exception:
                        continue
                if pil_frames:
                    center_im = pil_frames[len(pil_frames) // 2]
                    center_im.resize((256, 256), Image.Resampling.LANCZOS).save(sample_path, format="PNG", optimize=True)
                    pil_frames[0].save(
                        anim_path,
                        format="WEBP",
                        save_all=True,
                        append_images=pil_frames[1:],
                        duration=420,
                        loop=0,
                        quality=86,
                    )
            continue

        # Everyday conversational word without external video keyframes: render crisp 16-frame motion guide
        if not sample_path.exists() or force:
            sample_rgb = render_hand_pose(slug, phase=0.55, size=256, rng=None, style="ml")
            Image.fromarray(sample_rgb).save(sample_path, format="PNG", optimize=True)

        existing_frames = list(frames_dir.glob("frame_*.png"))
        if len(existing_frames) < TUTORIAL_FRAME_COUNT or not anim_path.exists() or force:
            pil_frames = []
            for idx in range(TUTORIAL_FRAME_COUNT):
                phase = idx / float(TUTORIAL_FRAME_COUNT - 1)
                frame_rgb = render_hand_pose(slug, phase=phase, size=360, rng=None, style="tutorial")
                pil_img = Image.fromarray(frame_rgb)
                pil_img.save(frames_dir / f"frame_{idx:02d}.png", format="PNG", optimize=True)
                pil_frames.append(pil_img)
            pil_frames[0].save(
                anim_path,
                format="WEBP",
                save_all=True,
                append_images=pil_frames[1:],
                duration=125,
                loop=0,
                quality=88,
            )


if __name__ == "__main__":
    path, meta = build_gesture_dataset(force=True)
    build_tutorial_media_assets(force=True, sync_kaggle=True)
    print(
        f"Built unified ISL dataset at {path} ({meta.get('total_images', 0)} images; "
        f"real={meta.get('real_photo_count', 0)}, rendered={meta.get('rendered_photo_count', 0)}) "
        f"and tutorial assets for {len(ISL_SIGNS)} lessons."
    )
