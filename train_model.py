"""
train_model.py
==============
Trains a 3-class face mask classifier using MobileNetV2 transfer learning.
Classes: With Mask / Without Mask / Incorrect Mask

Usage:
    python train_model.py
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D, Input,
)
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
STATIC_DIR = os.path.join(BASE_DIR, "static", "images")

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.0001
VALIDATION_SPLIT = 0.2

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load Dataset with Augmentation
# ---------------------------------------------------------------------------

def load_data():
    print("\n[INFO] Loading dataset from:", DATASET_DIR)

    # Use ImageDataGenerator for better augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0/255.0,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        validation_split=VALIDATION_SPLIT,
    )

    train_gen = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        seed=42,
    )

    val_gen = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        seed=42,
        shuffle=False,
    )

    class_names = list(train_gen.class_indices.keys())
    print(f"   Classes detected: {class_names}")
    print(f"   Class indices: {train_gen.class_indices}")

    # Count images per class
    class_counts = {}
    for cls in class_names:
        cls_path = os.path.join(DATASET_DIR, cls)
        count = len([f for f in os.listdir(cls_path)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        class_counts[cls] = count
        print(f"   - {cls}: {count} images")

    return train_gen, val_gen, class_names, class_counts


# ---------------------------------------------------------------------------
# 2. Build Model with MobileNetV2 Transfer Learning
# ---------------------------------------------------------------------------

def build_model(num_classes=3):
    print("\n[INFO] Building MobileNetV2 transfer learning model ...")

    # Load pre-trained MobileNetV2 (without top classification layer)
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    )

    # Freeze base model layers
    base_model.trainable = False

    # Add custom classification head
    inputs = Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print(f"   Total params: {model.count_params():,}")
    trainable = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    print(f"   Trainable params: {trainable:,}")
    return model


# ---------------------------------------------------------------------------
# 3. Train
# ---------------------------------------------------------------------------

def train(model, train_gen, val_gen):
    print("\n[INFO] Starting training ...")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
    )
    return history


# ---------------------------------------------------------------------------
# 4. Evaluate & Save Artifacts
# ---------------------------------------------------------------------------

def save_plots(history, class_names, val_gen, model):
    hist = history.history

    # --- Accuracy & Loss curves ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0a0e27")

    for ax in (ax1, ax2):
        ax.set_facecolor("#111638")
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for spine in ax.spines.values():
            spine.set_color("#333")

    ax1.plot(hist["accuracy"], color="#7c3aed", linewidth=2, label="Train Accuracy")
    ax1.plot(hist["val_accuracy"], color="#06b6d4", linewidth=2, label="Val Accuracy")
    ax1.set_title("Model Accuracy", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend(facecolor="#1a1f4e", edgecolor="#333", labelcolor="white")

    ax2.plot(hist["loss"], color="#ef4444", linewidth=2, label="Train Loss")
    ax2.plot(hist["val_loss"], color="#f59e0b", linewidth=2, label="Val Loss")
    ax2.set_title("Model Loss", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend(facecolor="#1a1f4e", edgecolor="#333", labelcolor="white")

    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, "training_curves.png"), dpi=150,
                facecolor="#0a0e27", bbox_inches="tight")
    plt.close()
    print("   [OK] Training curves saved.")

    # --- Confusion Matrix ---
    val_gen.reset()
    y_pred_probs = model.predict(val_gen, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_gen.classes

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("#0a0e27")
    ax.set_facecolor("#111638")

    im = ax.imshow(cm, interpolation="nearest", cmap="BuPu")
    ax.set_title("Confusion Matrix", color="white", fontsize=14, fontweight="bold")
    plt.colorbar(im, ax=ax)

    tick_marks = np.arange(len(class_names))
    display_names = [c.replace("_", " ").title() for c in class_names]
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(display_names, rotation=45, ha="right", color="white")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(display_names, color="white")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center", color="white", fontsize=14, fontweight="bold")

    ax.set_xlabel("Predicted", color="white")
    ax.set_ylabel("Actual", color="white")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, "confusion_matrix.png"), dpi=150,
                facecolor="#0a0e27", bbox_inches="tight")
    plt.close()
    print("   [OK] Confusion matrix saved.")

    # --- Classification Report ---
    report = classification_report(y_true, y_pred, target_names=display_names, output_dict=True)
    print("\n[INFO] Classification Report:")
    print(classification_report(y_true, y_pred, target_names=display_names))

    return report


def save_history(history, class_names, class_counts, report):
    data = {
        "accuracy": history.history["accuracy"],
        "val_accuracy": history.history["val_accuracy"],
        "loss": history.history["loss"],
        "val_loss": history.history["val_loss"],
        "epochs": len(history.history["accuracy"]),
        "class_names": class_names,
        "class_counts": class_counts,
        "classification_report": report,
    }
    def convert(obj):
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    path = os.path.join(MODELS_DIR, "training_history.json")
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=convert)
    print(f"   [OK] Training history saved to {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  Face Mask Detection - Model Training (MobileNetV2)")
    print("=" * 60)

    if not os.path.isdir(DATASET_DIR):
        print("\n[ERROR] Dataset not found! Run generate_dataset.py first.")
        print(f"   Expected path: {DATASET_DIR}")
        return

    train_gen, val_gen, class_names, class_counts = load_data()
    model = build_model(num_classes=len(class_names))
    history = train(model, train_gen, val_gen)

    # Evaluate
    print("\n[INFO] Evaluating model ...")
    val_gen.reset()
    loss, acc = model.evaluate(val_gen, verbose=0)
    print(f"   Validation Accuracy: {acc:.4f}")
    print(f"   Validation Loss:     {loss:.4f}")

    # Save model
    model_path = os.path.join(MODELS_DIR, "mask_detector.h5")
    model.save(model_path)
    print(f"\n[SAVED] Model saved to: {model_path}")

    # Save plots & metrics
    report = save_plots(history, class_names, val_gen, model)
    save_history(history, class_names, class_counts, report)

    print("\n" + "=" * 60)
    print("  Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
