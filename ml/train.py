"""Train the 126-feature ISL landmark classifier from data/landmarks.csv with signer-level holdout validation.

CSV format: label,f0,f1,...,f125 (2 hands x 21 points x xyz, sorted left-to-right, wrist-relative, scaled).
Usage:
    python ml/train.py data/landmarks.csv

Outputs:
    models/isl_model.npz
    models/labels.json
    models/landmark_metrics.json
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from src.landmarks import (
    DEFAULT_CSV_PATH,
    DEFAULT_META_PATH,
    FEATURE_DIM,
    LANDMARK_LABELS_PATH,
    LANDMARK_METRICS_PATH,
    LANDMARK_MODEL_PATH,
)


def load_landmarks_csv(
    csv_path: Path,
    meta_path: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Load label + 126 numeric features from CSV plus optional signer_id metadata for person-level splits."""
    raw_labels: List[str] = []
    rows: List[List[float]] = []

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise ValueError(f"Empty CSV file: {csv_path}")
        has_inline_signer = len(header) >= 2 and header[1].strip().lower() == "signer_id"
        inline_signers: List[str] = []
        feat_start = 2 if has_inline_signer else 1

        for row in reader:
            if len(row) < feat_start + FEATURE_DIM:
                continue
            raw_labels.append(row[0].strip())
            if has_inline_signer:
                inline_signers.append(row[1].strip() or "unknown")
            rows.append([float(v) for v in row[feat_start : feat_start + FEATURE_DIM]])

    if len(rows) < 10:
        raise ValueError(f"Need at least 10 landmark rows to train; found {len(rows)}.")

    labels = sorted(set(raw_labels))
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    X = np.asarray(rows, dtype=np.float32)
    y = np.asarray([label_to_idx[lbl] for lbl in raw_labels], dtype=np.int32)

    signers: List[str] = []
    if has_inline_signer:
        signers = inline_signers
    elif meta_path and meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as mf:
            mreader = csv.DictReader(mf)
            signers = [(r.get("signer_id") or "unknown").strip() for r in mreader]
    if len(signers) != len(rows):
        signers = ["default_signer"] * len(rows)

    return X, y, labels, signers


def split_train_test_by_signer(
    X: np.ndarray,
    y: np.ndarray,
    signers: List[str],
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, List[str]]:
    """Hold out entire signers when >= 3 distinct signers exist so train/test never mix the same person."""
    unique_signers = sorted(set(signers))
    rng = np.random.default_rng(seed)

    if len(unique_signers) >= 3:
        shuffled = list(unique_signers)
        rng.shuffle(shuffled)
        n_test_signers = max(1, int(round(len(shuffled) * 0.25)))
        test_signers = set(shuffled[:n_test_signers])
        test_mask = np.asarray([s in test_signers for s in signers], dtype=bool)
        if test_mask.any() and (~test_mask).any():
            return (
                X[~test_mask],
                X[test_mask],
                y[~test_mask],
                y[test_mask],
                "person_holdout",
                sorted(test_signers),
            )

    # Stratified fallback when fewer than 3 distinct signers are available
    train_idx: List[int] = []
    test_idx: List[int] = []
    for cls_id in np.unique(y):
        cls_indices = np.where(y == cls_id)[0]
        rng.shuffle(cls_indices)
        n_te = max(1, int(round(len(cls_indices) * 0.2)))
        test_idx.extend(cls_indices[:n_te].tolist())
        train_idx.extend(cls_indices[n_te:].tolist())
    return (
        X[train_idx],
        X[test_idx],
        y[train_idx],
        y[test_idx],
        "stratified_fallback",
        [],
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def _forward_eval(X: np.ndarray, params: Dict[str, np.ndarray]) -> np.ndarray:
    h1 = np.maximum(X @ params["W0"] + params["b0"], 0.0)
    h2 = np.maximum(h1 @ params["W1"] + params["b1"], 0.0)
    return _softmax(h2 @ params["W2"] + params["b2"])


def _cross_entropy(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0)
    return float(-np.mean(np.log(p)))


def train_landmark_model(
    csv_path: Path = DEFAULT_CSV_PATH,
    meta_path: Optional[Path] = DEFAULT_META_PATH,
    epochs: int = 45,
) -> Dict[str, object]:
    """Train the 126-feature pure-NumPy MLP (256 -> 128 -> C) with Adam and save compact .npz weights."""
    rng = np.random.default_rng(42)
    X, y, labels, signers = load_landmarks_csv(csv_path, meta_path=meta_path)
    Xtr, Xte, ytr, yte, split_strategy, held_out_signers = split_train_test_by_signer(X, y, signers)

    num_classes = len(labels)
    params: Dict[str, np.ndarray] = {
        "W0": (rng.normal(0.0, np.sqrt(2.0 / FEATURE_DIM), size=(FEATURE_DIM, 256))).astype(np.float32),
        "b0": np.zeros(256, dtype=np.float32),
        "W1": (rng.normal(0.0, np.sqrt(2.0 / 256), size=(256, 128))).astype(np.float32),
        "b1": np.zeros(128, dtype=np.float32),
        "W2": (rng.normal(0.0, np.sqrt(2.0 / 128), size=(128, num_classes))).astype(np.float32),
        "b2": np.zeros(num_classes, dtype=np.float32),
    }

    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    lr = 2.0e-3
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    weight_decay = 1e-4
    batch_size = min(64, max(8, len(Xtr) // 4))
    step = 0

    best_val_loss = float("inf")
    best_params = {k: val.copy() for k, val in params.items()}
    patience = 8
    no_improve = 0
    epochs_trained = 0

    for _epoch in range(max(1, epochs)):
        epochs_trained += 1
        perm = rng.permutation(len(Xtr))
        for start in range(0, len(Xtr), batch_size):
            idx = perm[start : start + batch_size]
            xb = Xtr[idx] + rng.normal(0.0, 0.02, size=Xtr[idx].shape).astype(np.float32)
            yb = ytr[idx]
            bsz = len(yb)

            z1 = xb @ params["W0"] + params["b0"]
            h1 = np.maximum(z1, 0.0)
            drop1 = (rng.random(h1.shape) >= 0.25).astype(np.float32) / 0.75
            h1d = h1 * drop1

            z2 = h1d @ params["W1"] + params["b1"]
            h2 = np.maximum(z2, 0.0)
            drop2 = (rng.random(h2.shape) >= 0.25).astype(np.float32) / 0.75
            h2d = h2 * drop2

            probs = _softmax(h2d @ params["W2"] + params["b2"])
            dz3 = probs
            dz3[np.arange(bsz), yb] -= 1.0
            dz3 /= float(bsz)

            grads: Dict[str, np.ndarray] = {}
            grads["W2"] = h2d.T @ dz3 + weight_decay * params["W2"]
            grads["b2"] = np.sum(dz3, axis=0)

            dh2 = (dz3 @ params["W2"].T) * drop2
            dz2 = dh2 * (z2 > 0.0)
            grads["W1"] = h1d.T @ dz2 + weight_decay * params["W1"]
            grads["b1"] = np.sum(dz2, axis=0)

            dh1 = (dz2 @ params["W1"].T) * drop1
            dz1 = dh1 * (z1 > 0.0)
            grads["W0"] = xb.T @ dz1 + weight_decay * params["W0"]
            grads["b0"] = np.sum(dz1, axis=0)

            step += 1
            for k in params:
                m[k] = beta1 * m[k] + (1.0 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1.0 - beta2) * (grads[k] ** 2)
                m_hat = m[k] / (1.0 - beta1**step)
                v_hat = v[k] / (1.0 - beta2**step)
                params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

        val_probs = _forward_eval(Xte, params)
        val_loss = _cross_entropy(val_probs, yte)
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_params = {k: val.copy() for k, val in params.items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    params = best_params
    te_probs = _forward_eval(Xte, params)
    test_loss = _cross_entropy(te_probs, yte)
    preds = np.argmax(te_probs, axis=1)
    test_acc = float(np.mean(preds == yte))

    # Identify top confused sign pairs for curriculum/collection guidance
    confusion_pairs: Dict[Tuple[str, str], int] = {}
    for truth_i, pred_i in zip(yte.tolist(), preds.tolist()):
        if truth_i != pred_i:
            pair = (labels[truth_i], labels[pred_i])
            confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1
    top_confusions = [
        {"expected": a, "predicted": b, "count": cnt}
        for (a, b), cnt in sorted(confusion_pairs.items(), key=lambda kv: -kv[1])[:5]
    ]

    LANDMARK_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(LANDMARK_MODEL_PATH, **params)
    LANDMARK_LABELS_PATH.write_text(json.dumps(labels, indent=2), encoding="utf-8")

    metrics = {
        "total_samples": int(len(X)),
        "train_samples": int(len(Xtr)),
        "test_samples": int(len(Xte)),
        "num_classes": len(labels),
        "unique_signers": len(set(signers)),
        "split_strategy": split_strategy,
        "held_out_signers": held_out_signers,
        "held_out_accuracy_pct": round(test_acc * 100.0, 2),
        "test_loss": round(float(test_loss), 4),
        "epochs_trained": epochs_trained,
        "top_confusions": top_confusions,
    }
    LANDMARK_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    csv_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV_PATH
    if not csv_arg.exists():
        print(f"Error: landmark CSV not found at {csv_arg}")
        sys.exit(1)
    metrics = train_landmark_model(csv_arg)
    print(f"Split strategy: {metrics['split_strategy']} (held-out signers: {metrics['held_out_signers']})")
    print(f"Held-out accuracy: {metrics['held_out_accuracy_pct']:.2f}% across {metrics['num_classes']} signs")
    print(f"Saved model to {LANDMARK_MODEL_PATH} and labels to {LANDMARK_LABELS_PATH}")


if __name__ == "__main__":
    main()
