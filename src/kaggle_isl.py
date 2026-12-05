"""Multi-dataset Kaggle Indian Sign Language (ISL) ingestion, curation, and catalog module.

Supports combining:
  1. prathumarikeri/indian-sign-language-isl (35 static classes: 1-9, A-Z)
  2. prekshapalva/indian-sign-language (additional real ISL photos across 1-9, A-Z)
  3. daskoushik/include (optional INCLUDE ISL video dataset keyframe extractor for everyday words)
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image

from src.config import (
    DATA_DIR,
    KAGGLE_CODE_TO_SLUG,
    SIGN_BY_SLUG,
    SLUG_TO_KAGGLE_CODE,
    TUTORIAL_FRAME_COUNT,
)

PRIMARY_KAGGLE_HANDLE = "prathumarikeri/indian-sign-language-isl"
SECONDARY_KAGGLE_HANDLE = "prekshapalva/indian-sign-language"
INCLUDE_KAGGLE_HANDLE = "daskoushik/include"
KAGGLE_DATASET_HANDLE = PRIMARY_KAGGLE_HANDLE

EXTERNAL_DATA_DIR = DATA_DIR / "external"
KAGGLE_ISL_DIR = EXTERNAL_DATA_DIR / "kaggle_isl"
INCLUDE_WORDS_DIR = EXTERNAL_DATA_DIR / "include_words"
KAGGLE_MANIFEST_PATH = KAGGLE_ISL_DIR / "manifest.json"
INCLUDE_MANIFEST_PATH = INCLUDE_WORDS_DIR / "manifest.json"

NUMBER_SIGNS = [str(i) for i in range(1, 10)]
ALPHABET_SIGNS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
ALL_KAGGLE_SIGNS = NUMBER_SIGNS + ALPHABET_SIGNS
ALLOWED_SIGN_SET = set(ALL_KAGGLE_SIGNS)

# 1-to-1 mapping for all 35 static ISL signs (1-9, A-Z) to their interactive curriculum lessons
SIGN_TO_LESSON_SLUG: Dict[str, str] = dict(KAGGLE_CODE_TO_SLUG)
LESSON_SLUG_TO_SIGN: Dict[str, str] = dict(SLUG_TO_KAGGLE_CODE)

DEVANAGARI_LABELS: Dict[str, str] = {
    "1": "एक (1)",
    "2": "दो (2)",
    "3": "तीन (3)",
    "4": "चार (4)",
    "5": "पाँच (5)",
    "6": "छह (6)",
    "7": "सात (7)",
    "8": "आठ (8)",
    "9": "नौ (9)",
}

ONE_HANDED_ALPHABET = {"C", "I", "L", "O", "U", "V"}

# Mapping of MudraLab everyday word slugs to candidate INCLUDE dataset class folder tokens
INCLUDE_WORD_ALIASES: Dict[str, Tuple[str, ...]] = {
    "namaste": ("namaste", "hello", "greet"),
    "hello": ("hello", "hi"),
    "good-morning": ("good morning", "morning"),
    "thank-you": ("thank you", "thank", "thanks"),
    "please": ("please",),
    "sorry": ("sorry",),
    "yes": ("yes",),
    "no": ("no",),
    "help": ("help",),
    "water": ("water",),
    "food": ("food", "eat"),
    "family": ("family",),
    "friend": ("friend",),
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@dataclass(frozen=True)
class KaggleSignRecord:
    code: str
    title: str
    category: str  # "number" | "alphabet"
    category_label: str
    devanagari: str
    handedness: str
    note: str
    total_dataset_images: int
    sample_urls: List[str]
    cover_url: str
    lesson_slug: Optional[str]
    sources: Tuple[str, ...] = ()


def _numeric_sort_key(path: Path) -> tuple[int, str]:
    stem = path.stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    return (int(digits) if digits else 0, path.name.lower())


def _normalize_class_code(dir_name: str) -> Optional[str]:
    token = dir_name.strip().upper()
    if token in ALLOWED_SIGN_SET:
        return token
    # Handle names like "Letter_A", "Number_3", "ISL_B"
    for sep in ("_", "-", " "):
        if sep in token:
            last = token.rsplit(sep, 1)[-1].strip()
            if last in ALLOWED_SIGN_SET:
                return last
    return None


def discover_class_image_dirs(root: Path) -> Dict[str, List[Path]]:
    """Recursively locate all image files grouped by normalized ISL sign code (1-9, A-Z)."""
    grouped: Dict[str, List[Path]] = {}
    if not root.exists():
        return grouped

    for candidate in sorted(root.rglob("*")):
        if not candidate.is_dir():
            continue
        code = _normalize_class_code(candidate.name)
        if not code:
            continue
        imgs = sorted(
            [p for p in candidate.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
            key=_numeric_sort_key,
        )
        if imgs:
            grouped.setdefault(code, []).extend(imgs)
    return grouped


def find_cached_kaggle_root(handle: str) -> Optional[Path]:
    """Return local kagglehub cache version directory if already downloaded on disk."""
    cache_base = Path.home() / ".cache" / "kagglehub" / "datasets" / handle / "versions"
    if not cache_base.is_dir():
        return None
    versions = sorted([d for d in cache_base.iterdir() if d.is_dir()], key=lambda p: p.name)
    for ver_dir in reversed(versions):
        # Verify it actually has extracted contents (not just an empty placeholder)
        if any(ver_dir.iterdir()):
            return ver_dir
    return None


def collect_combined_static_sources(
    download_missing_primary: bool = False,
    download_secondary: bool = False,
    extra_roots: Optional[Sequence[Path]] = None,
) -> Dict[str, Dict[str, List[Path]]]:
    """Gather image file paths per class across all available static Kaggle ISL datasets.

    Returns:
        mapping[dataset_handle][sign_code] -> list[Path]
    """
    sources: Dict[str, Dict[str, List[Path]]] = {}

    # 1. Primary dataset: prathumarikeri/indian-sign-language-isl
    primary_root = find_cached_kaggle_root(PRIMARY_KAGGLE_HANDLE)
    if primary_root is None and download_missing_primary:
        import kagglehub

        primary_root = Path(kagglehub.dataset_download(PRIMARY_KAGGLE_HANDLE))
    if primary_root is not None:
        discovered = discover_class_image_dirs(primary_root)
        if discovered:
            sources[PRIMARY_KAGGLE_HANDLE] = discovered

    # 2. Secondary dataset: prekshapalva/indian-sign-language
    secondary_root = find_cached_kaggle_root(SECONDARY_KAGGLE_HANDLE)
    if secondary_root is None and download_secondary:
        import kagglehub

        secondary_root = Path(kagglehub.dataset_download(SECONDARY_KAGGLE_HANDLE))
    if secondary_root is not None:
        discovered = discover_class_image_dirs(secondary_root)
        if discovered:
            sources[SECONDARY_KAGGLE_HANDLE] = discovered

    # 3. Any explicit extra local roots supplied by CLI/tests
    if extra_roots:
        for idx, extra in enumerate(extra_roots, start=1):
            discovered = discover_class_image_dirs(Path(extra))
            if discovered:
                sources[f"local_source_{idx}"] = discovered

    return sources


def _evenly_spaced_pick(paths: Sequence[Path], count: int) -> List[Path]:
    if not paths or count <= 0:
        return []
    n = len(paths)
    if n <= count:
        return list(paths)
    if count == 1:
        return [paths[n // 2]]
    step = (n - 1) / float(count - 1)
    return [paths[int(round(i * step))] for i in range(count)]


def _save_normalized_jpeg(src_path: Path, dst_path: Path, max_side: int = 420) -> None:
    """Save a crisp, web-optimized RGB JPEG copy for fast multi-angle sequence playback."""
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        rgb.save(dst_path, format="JPEG", quality=88, optimize=True)


def sync_kaggle_isl_dataset(
    samples_per_class: int = TUTORIAL_FRAME_COUNT,
    source_path: Optional[Path] = None,
    download_secondary: bool = False,
) -> dict:
    """Curate evenly-spaced multi-angle real ISL photos from one or more Kaggle datasets."""
    if source_path is not None:
        sources = {PRIMARY_KAGGLE_HANDLE: discover_class_image_dirs(Path(source_path))}
    else:
        sources = collect_combined_static_sources(
            download_missing_primary=True,
            download_secondary=download_secondary,
        )

    if not sources:
        raise FileNotFoundError("No Kaggle ISL image datasets could be located or downloaded.")

    KAGGLE_ISL_DIR.mkdir(parents=True, exist_ok=True)
    classes_meta: Dict[str, dict] = {}
    total_original = 0
    total_curated = 0
    source_handles = list(sources.keys())

    for code in ALL_KAGGLE_SIGNS:
        per_source_lists: List[Tuple[str, List[Path]]] = []
        for handle, cls_map in sources.items():
            imgs = cls_map.get(code, [])
            if imgs:
                per_source_lists.append((handle, imgs))
        if not per_source_lists:
            continue

        code_original_total = sum(len(imgs) for _, imgs in per_source_lists)
        total_original += code_original_total

        # Interleave evenly-spaced picks across all available datasets for maximum signer & angle diversity
        per_src_quota = max(1, (samples_per_class + len(per_source_lists) - 1) // len(per_source_lists))
        buckets = [_evenly_spaced_pick(imgs, per_src_quota) for _, imgs in per_source_lists]
        interleaved: List[Path] = []
        max_b = max(len(b) for b in buckets)
        for i in range(max_b):
            for b in buckets:
                if i < len(b) and len(interleaved) < samples_per_class:
                    interleaved.append(b[i])

        dest_dir = KAGGLE_ISL_DIR / code
        dest_dir.mkdir(parents=True, exist_ok=True)
        # Remove stale samples beyond current count
        for old_f in dest_dir.glob("sample_*.jpg"):
            old_f.unlink(missing_ok=True)

        saved_files: List[str] = []
        for idx_num, src_img in enumerate(interleaved, start=1):
            dst_name = f"sample_{idx_num:02d}.jpg"
            dst_path = dest_dir / dst_name
            _save_normalized_jpeg(src_img, dst_path)
            saved_files.append(f"{code}/{dst_name}")

        total_curated += len(saved_files)
        classes_meta[code] = {
            "code": code,
            "category": "number" if code.isdigit() else "alphabet",
            "total_dataset_images": code_original_total,
            "sources": [h for h, _ in per_source_lists],
            "samples": saved_files,
        }

    manifest = {
        "dataset_handle": " + ".join(source_handles),
        "dataset_handles": source_handles,
        "dataset_title": "Combined Indian Sign Language (ISL) Real Photo Dataset",
        "total_classes": len(classes_meta),
        "total_original_images": total_original,
        "total_curated_samples": total_curated,
        "samples_per_class": samples_per_class,
        "classes": classes_meta,
    }
    KAGGLE_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def sync_include_word_frames(
    source_path: Optional[Path] = None,
    frames_per_word: int = TUTORIAL_FRAME_COUNT,
) -> dict:
    """Optional pipeline for daskoushik/include: extract balanced real keyframes for everyday word lessons."""
    import cv2

    if source_path is None:
        cached = find_cached_kaggle_root(INCLUDE_KAGGLE_HANDLE)
        if cached is not None:
            include_root = cached
        else:
            import kagglehub

            include_root = Path(kagglehub.dataset_download(INCLUDE_KAGGLE_HANDLE))
    else:
        include_root = Path(source_path)

    INCLUDE_WORDS_DIR.mkdir(parents=True, exist_ok=True)
    word_meta: Dict[str, dict] = {}

    # Scan directories matching any everyday word alias
    all_dirs = [d for d in include_root.rglob("*") if d.is_dir()]
    for slug, aliases in INCLUDE_WORD_ALIASES.items():
        matched_videos: List[Path] = []
        matched_images: List[Path] = []
        for d in all_dirs:
            norm_name = d.name.lower().replace("_", " ").replace("-", " ").strip()
            if any(norm_name == a or norm_name.endswith(f" {a}") for a in aliases):
                matched_videos.extend(sorted([p for p in d.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS]))
                matched_images.extend(sorted([p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]))

        dest_dir = INCLUDE_WORDS_DIR / slug
        saved: List[str] = []

        if matched_images:
            dest_dir.mkdir(parents=True, exist_ok=True)
            for idx_num, src_img in enumerate(_evenly_spaced_pick(matched_images, frames_per_word), start=1):
                dst_name = f"frame_{idx_num:02d}.jpg"
                _save_normalized_jpeg(src_img, dest_dir / dst_name)
                saved.append(f"{slug}/{dst_name}")
        elif matched_videos:
            dest_dir.mkdir(parents=True, exist_ok=True)
            # Sample balanced keyframes across up to 4 videos for the word
            chosen_vids = _evenly_spaced_pick(matched_videos, min(4, len(matched_videos)))
            extracted_frames = []
            for vid_path in chosen_vids:
                cap = cv2.VideoCapture(str(vid_path))
                total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if total_f >= 4:
                    # Focus on active signing window [15%, 85%]
                    start_f = int(total_f * 0.15)
                    end_f = max(start_f + 1, int(total_f * 0.85))
                    take = max(2, frames_per_word // len(chosen_vids))
                    step = (end_f - start_f) / float(max(1, take - 1))
                    for k in range(take):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start_f + k * step)))
                        ok, bgr = cap.read()
                        if ok and bgr is not None:
                            extracted_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                cap.release()

            for idx_num, rgb_arr in enumerate(extracted_frames[:frames_per_word], start=1):
                dst_name = f"frame_{idx_num:02d}.jpg"
                im = Image.fromarray(rgb_arr)
                im.thumbnail((420, 420), Image.Resampling.LANCZOS)
                im.save(dest_dir / dst_name, format="JPEG", quality=88, optimize=True)
                saved.append(f"{slug}/{dst_name}")

        if saved:
            word_meta[slug] = {
                "slug": slug,
                "source": INCLUDE_KAGGLE_HANDLE,
                "videos_scanned": len(matched_videos),
                "frames": saved,
            }

    manifest = {
        "dataset_handle": INCLUDE_KAGGLE_HANDLE,
        "words_extracted": len(word_meta),
        "words": word_meta,
    }
    INCLUDE_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_kaggle_manifest(auto_sync: bool = False) -> Optional[dict]:
    """Load curated Kaggle ISL dataset manifest from disk (optionally syncing via kagglehub if absent)."""
    if KAGGLE_MANIFEST_PATH.is_file():
        try:
            return json.loads(KAGGLE_MANIFEST_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    if auto_sync:
        return sync_kaggle_isl_dataset()
    return None


def load_include_manifest() -> Optional[dict]:
    if INCLUDE_MANIFEST_PATH.is_file():
        try:
            return json.loads(INCLUDE_MANIFEST_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return None


def _build_record(code: str, entry: dict) -> KaggleSignRecord:
    is_num = code.isdigit()
    category = "number" if is_num else "alphabet"
    category_label = "ISL Number" if is_num else "ISL Alphabet"
    title = f"Number {code}" if is_num else f"Letter {code}"
    lesson_slug = SIGN_TO_LESSON_SLUG.get(code)
    lesson_spec = SIGN_BY_SLUG.get(lesson_slug) if lesson_slug else None

    handedness = (
        lesson_spec.handedness
        if lesson_spec
        else ("One-handed" if is_num or code in ONE_HANDED_ALPHABET else "Two-handed")
    )
    devanagari = (
        lesson_spec.devanagari
        if lesson_spec
        else DEVANAGARI_LABELS.get(code, f"अक्षर {code}")
    )
    note = lesson_spec.summary if lesson_spec else f"Indian Sign Language sign for {code}."
    sample_urls = [f"/media-assets/kaggle_isl/{rel}" for rel in entry.get("samples", [])]
    cover_url = sample_urls[0] if sample_urls else ""

    return KaggleSignRecord(
        code=code,
        title=title,
        category=category,
        category_label=category_label,
        devanagari=devanagari,
        handedness=handedness,
        note=note,
        total_dataset_images=int(entry.get("total_dataset_images", len(sample_urls))),
        sample_urls=sample_urls,
        cover_url=cover_url,
        lesson_slug=lesson_slug,
        sources=tuple(entry.get("sources", [PRIMARY_KAGGLE_HANDLE])),
    )


def get_kaggle_isl_catalog(category: str = "all", query: str = "") -> dict:
    """Return filtered catalog + summary metrics for the combined Kaggle ISL photo catalog."""
    manifest = load_kaggle_manifest(auto_sync=False)
    if not manifest:
        return {
            "ready": False,
            "dataset_handle": KAGGLE_DATASET_HANDLE,
            "total_classes": 0,
            "total_original_images": 0,
            "total_curated_samples": 0,
            "number_count": 0,
            "alphabet_count": 0,
            "all_codes": [],
            "signs": [],
        }

    classes = manifest.get("classes", {})
    all_records: List[KaggleSignRecord] = []
    for code in ALL_KAGGLE_SIGNS:
        if code in classes:
            all_records.append(_build_record(code, classes[code]))

    q = query.strip().lower()
    filtered: List[KaggleSignRecord] = []
    for rec in all_records:
        if category in ("number", "alphabet") and rec.category != category:
            continue
        if q:
            haystack = f"{rec.code} {rec.title} {rec.category_label} {rec.handedness} {rec.devanagari} {rec.note}".lower()
            if q not in haystack:
                continue
        filtered.append(rec)

    return {
        "ready": True,
        "dataset_handle": manifest.get("dataset_handle", KAGGLE_DATASET_HANDLE),
        "total_classes": manifest.get("total_classes", len(all_records)),
        "total_original_images": manifest.get("total_original_images", 0),
        "total_original_images_fmt": f"{int(manifest.get('total_original_images', 0)):,}",
        "total_curated_samples": manifest.get("total_curated_samples", 0),
        "samples_per_class": manifest.get("samples_per_class", TUTORIAL_FRAME_COUNT),
        "number_count": sum(1 for r in all_records if r.category == "number"),
        "alphabet_count": sum(1 for r in all_records if r.category == "alphabet"),
        "all_codes": [r.code for r in all_records],
        "number_codes": [r.code for r in all_records if r.category == "number"],
        "alphabet_codes": [r.code for r in all_records if r.category == "alphabet"],
        "signs": filtered,
    }


def get_kaggle_sign_detail(sign_code: str) -> Optional[dict]:
    """Return full real-photo record and adjacent navigation for a single ISL sign code (1-9, A-Z)."""
    code = str(sign_code or "").strip().upper()
    if code not in ALLOWED_SIGN_SET:
        return None
    manifest = load_kaggle_manifest(auto_sync=False)
    if not manifest:
        return None
    classes = manifest.get("classes", {})
    if code not in classes:
        return None

    ordered_codes = [c for c in ALL_KAGGLE_SIGNS if c in classes]
    idx = ordered_codes.index(code)
    prev_code = ordered_codes[idx - 1] if idx > 0 else ordered_codes[-1]
    next_code = ordered_codes[idx + 1] if idx < len(ordered_codes) - 1 else ordered_codes[0]

    rec = _build_record(code, classes[code])
    return {
        "code": rec.code,
        "title": rec.title,
        "category": rec.category,
        "category_label": rec.category_label,
        "devanagari": rec.devanagari,
        "handedness": rec.handedness,
        "note": rec.note,
        "total_dataset_images": rec.total_dataset_images,
        "total_dataset_images_fmt": f"{rec.total_dataset_images:,}",
        "sample_urls": rec.sample_urls,
        "sample_count": len(rec.sample_urls),
        "cover_url": rec.cover_url,
        "lesson_slug": rec.lesson_slug,
        "prev_code": prev_code,
        "next_code": next_code,
    }


def get_kaggle_samples_for_lesson(lesson_slug: str, limit: int = 8) -> Optional[dict]:
    """Return real ISL photo samples matching any curriculum lesson slug (1-9, A-Z)."""
    code = LESSON_SLUG_TO_SIGN.get(lesson_slug)
    if not code:
        return None
    detail = get_kaggle_sign_detail(code)
    if not detail:
        return None
    detail["sample_urls"] = detail["sample_urls"][:limit]
    return detail


def get_lesson_real_photo_sequence(lesson_slug: str) -> List[str]:
    """Return ordered multi-angle real photo URLs for a lesson's interactive video sequence player.

    - All 35 A-Z & 1-9 lessons use curated multi-angle real photos from the combined Kaggle datasets.
    - Everyday word lessons automatically upgrade to real keyframes if INCLUDE word frames were synced.
    """
    code = LESSON_SLUG_TO_SIGN.get(lesson_slug)
    if code:
        detail = get_kaggle_sign_detail(code)
        if detail and detail["sample_urls"]:
            return list(detail["sample_urls"])

    inc = load_include_manifest()
    if inc and lesson_slug in inc.get("words", {}):
        rels = inc["words"][lesson_slug].get("frames", [])
        if rels:
            return [f"/media-assets/include_words/{rel}" for rel in rels]

    return []


def get_curated_real_image_paths(lesson_slug: str) -> List[Path]:
    """Return on-disk Paths of curated real photos for a lesson slug (used by dataset builder & sample tester)."""
    code = LESSON_SLUG_TO_SIGN.get(lesson_slug)
    if code:
        code_dir = KAGGLE_ISL_DIR / code
        if code_dir.is_dir():
            return sorted(code_dir.glob("sample_*.jpg"), key=_numeric_sort_key)

    inc_dir = INCLUDE_WORDS_DIR / lesson_slug
    if inc_dir.is_dir():
        return sorted(inc_dir.glob("frame_*.jpg"), key=_numeric_sort_key)
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync & curate Kaggle Indian Sign Language datasets for MudraLab.")
    parser.add_argument("--samples-per-class", type=int, default=TUTORIAL_FRAME_COUNT, help="Curated real photos per sign.")
    parser.add_argument("--download-secondary", action="store_true", help="Also download prekshapalva/indian-sign-language.")
    parser.add_argument("--include-words", action="store_true", help="Download daskoushik/include and extract everyday word keyframes.")
    args = parser.parse_args()

    manifest = sync_kaggle_isl_dataset(
        samples_per_class=args.samples_per_class,
        download_secondary=args.download_secondary,
    )
    print(
        f"Curated {manifest['total_curated_samples']} multi-angle real photos across "
        f"{manifest['total_classes']} static ISL signs from {manifest['dataset_handle']} "
        f"({manifest['total_original_images']:,} source photos)."
    )
    if args.include_words:
        inc = sync_include_word_frames(frames_per_word=args.samples_per_class)
        print(f"Extracted INCLUDE word frames for {inc['words_extracted']} everyday signs.")


if __name__ == "__main__":
    main()
