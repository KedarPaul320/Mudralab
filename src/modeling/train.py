"""MobileNetV2 transfer-learning training pipeline for 48-sign Indian Sign Language recognition."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

from src.config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    ISL_SIGNS,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    NUM_CHANNELS,
)
from src.dataset import build_gesture_dataset, build_tutorial_media_assets, load_gesture_dataset
from src.kaggle_isl import sync_kaggle_isl_dataset
from src.plots import generate_training_plots


def build_isl_mobilenet_model(
    num_classes: int = len(CLASS_NAMES),
    alpha: float = 0.75,
    use_imagenet_weights: bool = True,
) -> Tuple[tf.keras.Model, tf.keras.Model, bool]:
    """Build a MobileNetV2 transfer-learning classifier with Keras 3-safe built-in rescaling & augmentation.

    Augmentation strategy draws from ISL Kaggle classification pipelines
    (brsdincer/indian-sign-language-isl-prediction-creation and
    muhammadfaizan65/indian-sign-language-classification): gentle rotation, zoom,
    shift, and contrast jitter to bridge real-world webcam lighting changes.
    """
    inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, NUM_CHANNELS), name="rgb_gesture_image")

    # Training-only geometric and photometric augmentation
    x = tf.keras.layers.RandomRotation(0.05, fill_mode="nearest", name="aug_rotation")(inputs)
    x = tf.keras.layers.RandomZoom(0.08, fill_mode="nearest", name="aug_zoom")(x)
    x = tf.keras.layers.RandomTranslation(0.06, 0.06, fill_mode="nearest", name="aug_shift")(x)
    x = tf.keras.layers.RandomContrast(0.14, name="aug_contrast")(x)

    # Map [0.0, 1.0] RGB input to MobileNetV2's expected [-1.0, 1.0] range cleanly without Lambda layers
    x = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenet_rescale")(x)

    loaded_imagenet = False
    weights_arg = "imagenet" if use_imagenet_weights else None
    try:
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(IMAGE_SIZE, IMAGE_SIZE, NUM_CHANNELS),
            include_top=False,
            weights=weights_arg,
            alpha=alpha,
        )
        loaded_imagenet = weights_arg == "imagenet"
    except Exception:
        # Graceful offline fallback if ImageNet weights cannot be downloaded
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(IMAGE_SIZE, IMAGE_SIZE, NUM_CHANNELS),
            include_top=False,
            weights=None,
            alpha=alpha,
        )
        loaded_imagenet = False

    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.BatchNormalization(name="head_bn")(x)
    x = tf.keras.layers.Dropout(0.30, name="head_dropout_1")(x)
    x = tf.keras.layers.Dense(192, activation="relu", name="dense_features")(x)
    x = tf.keras.layers.Dropout(0.20, name="head_dropout_2")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="isl_predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="MudraLab_ISL_MobileNetV2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2.5e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, backbone, loaded_imagenet


# Backward-compatible alias
def build_isl_cnn_model(num_classes: int = len(CLASS_NAMES)) -> tf.keras.Model:
    model, _, _ = build_isl_mobilenet_model(num_classes=num_classes)
    return model


def train_and_evaluate(
    warmup_epochs: int = 5,
    finetune_epochs: int = 8,
    batch_size: int = 32,
    samples_per_class: int = 120,
    force_dataset: bool = False,
    download_secondary: bool = False,
) -> Dict[str, object]:
    """Sync curated real Kaggle photos, train two-stage MobileNetV2 transfer-learning model, evaluate & save."""
    tf.keras.utils.set_random_seed(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Curate 16 multi-angle real photos per static sign from all cached/available Kaggle sources
    try:
        sync_kaggle_isl_dataset(samples_per_class=16, download_secondary=download_secondary)
    except Exception:
        pass

    _, dataset_meta = build_gesture_dataset(
        samples_per_class=samples_per_class,
        force=force_dataset,
        download_secondary=download_secondary,
    )
    build_tutorial_media_assets(force=force_dataset, sync_kaggle=False)
    X_train, y_train, X_val, y_val, X_test, y_test = load_gesture_dataset()

    model, backbone, loaded_imagenet = build_isl_mobilenet_model(num_classes=len(CLASS_NAMES))

    t0 = time.perf_counter()

    # Stage 1: Frozen-backbone feature extraction warmup (if pretrained ImageNet weights loaded)
    hist_acc: List[float] = []
    hist_val_acc: List[float] = []
    hist_loss: List[float] = []
    hist_val_loss: List[float] = []

    if loaded_imagenet and warmup_epochs > 0:
        warmup_cb = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=3, restore_best_weights=True, verbose=0
            )
        ]
        h1 = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=warmup_epochs,
            batch_size=batch_size,
            callbacks=warmup_cb,
            verbose=2,
        )
        hist_acc.extend(float(v) for v in h1.history["accuracy"])
        hist_val_acc.extend(float(v) for v in h1.history["val_accuracy"])
        hist_loss.extend(float(v) for v in h1.history["loss"])
        hist_val_loss.extend(float(v) for v in h1.history["val_loss"])

    # Stage 2: Fine-tune top MobileNetV2 blocks (keeping BatchNorm frozen for stability)
    backbone.trainable = True
    if loaded_imagenet:
        fine_tune_from = max(0, len(backbone.layers) - 48)
        for layer in backbone.layers[:fine_tune_from]:
            layer.trainable = False
        for layer in backbone.layers[fine_tune_from:]:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        ft_lr = 3.5e-4
        ft_epochs = finetune_epochs
    else:
        ft_lr = 1.5e-3
        ft_epochs = max(10, warmup_epochs + finetune_epochs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=ft_lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    ft_callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=2e-5, verbose=0
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
            verbose=0,
        ),
    ]

    h2 = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=ft_epochs,
        batch_size=batch_size,
        callbacks=ft_callbacks,
        verbose=2,
    )
    hist_acc.extend(float(v) for v in h2.history["accuracy"])
    hist_val_acc.extend(float(v) for v in h2.history["val_accuracy"])
    hist_loss.extend(float(v) for v in h2.history["loss"])
    hist_val_loss.extend(float(v) for v in h2.history["val_loss"])

    train_seconds = round(time.perf_counter() - t0, 2)

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    num_classes = len(CLASS_NAMES)
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for true_i, pred_i in zip(y_test, y_pred):
        cm[int(true_i), int(pred_i)] += 1

    per_class: List[Dict[str, object]] = []
    f1_scores = []
    for idx, sign in enumerate(ISL_SIGNS):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
        per_class.append(
            {
                "slug": sign.slug,
                "label": sign.label,
                "category": sign.category,
                "precision": round(precision * 100, 1),
                "recall": round(recall * 100, 1),
                "f1": round(f1 * 100, 1),
                "support": support,
            }
        )

    layers_summary = []
    for layer in model.layers:
        out_shape = getattr(layer, "output_shape", None)
        if out_shape is None and hasattr(layer, "output") and hasattr(layer.output, "shape"):
            out_shape = tuple(layer.output.shape)
        layers_summary.append(
            {
                "name": layer.name,
                "type": layer.__class__.__name__,
                "output_shape": str(out_shape),
                "params": int(layer.count_params()),
            }
        )

    model.save(MODEL_PATH)

    metrics: Dict[str, object] = {
        "model_name": model.name,
        "architecture": "MobileNetV2 Transfer Learning (ImageNet)" if loaded_imagenet else "MobileNetV2",
        "pretrained_imagenet": loaded_imagenet,
        "tensorflow_version": tf.__version__,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "train_seconds": train_seconds,
        "epochs_completed": len(hist_acc),
        "total_params": int(model.count_params()),
        "input_shape": [IMAGE_SIZE, IMAGE_SIZE, NUM_CHANNELS],
        "num_classes": num_classes,
        "dataset_sources": dataset_meta.get("sources_used", []),
        "dataset_split": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
            "total": int(len(X_train) + len(X_val) + len(X_test)),
            "real_photos": int(dataset_meta.get("real_photo_count", 0)),
        },
        "test_accuracy": round(float(test_acc) * 100, 2),
        "test_loss": round(float(test_loss), 4),
        "macro_f1": round(float(np.mean(f1_scores)) * 100, 2),
        "history": {
            "accuracy": [round(v, 4) for v in hist_acc],
            "val_accuracy": [round(v, 4) for v in hist_val_acc],
            "loss": [round(v, 4) for v in hist_loss],
            "val_loss": [round(v, 4) for v in hist_val_loss],
        },
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "layers": layers_summary,
    }

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    generate_training_plots(metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MudraLab MobileNetV2 Indian Sign Language model.")
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--samples-per-class", type=int, default=120)
    parser.add_argument("--force-dataset", action="store_true")
    parser.add_argument("--download-secondary", action="store_true")
    args = parser.parse_args()

    results = train_and_evaluate(
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        samples_per_class=args.samples_per_class,
        force_dataset=args.force_dataset,
        download_secondary=args.download_secondary,
    )
    print(
        f"Saved {results['architecture']} model to {MODEL_PATH} | "
        f"Classes: {results['num_classes']} | Test Accuracy: {results['test_accuracy']}% | "
        f"Macro F1: {results['macro_f1']}% | Params: {results['total_params']:,} | "
        f"Train time: {results['train_seconds']}s"
    )


if __name__ == "__main__":
    main()
