import argparse
import contextlib
import io
import os
from pathlib import Path

import numpy as np
import tensorflow as tf


CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def load_data(validation_split: float = 0.1):
    # Suppress Keras download progress output to avoid stdout flush issues in some terminals.
    with contextlib.redirect_stdout(io.StringIO()):
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    y_train = y_train.flatten()
    y_test = y_test.flatten()

    val_size = int(len(x_train) * validation_split)
    x_val, y_val = x_train[:val_size], y_train[:val_size]
    x_train, y_train = x_train[val_size:], y_train[val_size:]

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def build_model(input_shape=(32, 32, 3), num_classes=10):
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomTranslation(0.1, 0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="augmentation",
    )

    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            data_augmentation,
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.2),

            tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.3),

            tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.4),

            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )


def compute_precision_recall(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        cm[true_label, pred_label] += 1

    tp = np.diag(cm)
    fp = np.sum(cm, axis=0) - tp
    fn = np.sum(cm, axis=1) - tp

    precision_per_class = tp / np.maximum(tp + fp, 1)
    recall_per_class = tp / np.maximum(tp + fn, 1)

    precision_macro = float(np.mean(precision_per_class))
    recall_macro = float(np.mean(recall_per_class))

    return precision_macro, recall_macro


def train(args):
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_data(validation_split=args.validation_split)

    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1
        )
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    _, test_acc = model.evaluate(x_test, y_test, verbose=0)
    probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    precision_macro, recall_macro = compute_precision_recall(y_test, y_pred)

    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.artifacts_dir, exist_ok=True)

    model_path = Path(args.model_dir) / "cifar10_cnn.keras"
    history_path = Path(args.artifacts_dir) / "history.npz"

    model.save(model_path)
    np.savez(
        history_path,
        loss=np.array(history.history.get("loss", [])),
        accuracy=np.array(history.history.get("accuracy", [])),
        val_loss=np.array(history.history.get("val_loss", [])),
        val_accuracy=np.array(history.history.get("val_accuracy", [])),
    )

    print("\nEvaluation Metrics")
    print(f"Test Accuracy:  {test_acc:.4f}")
    print(f"Macro Precision: {precision_macro:.4f}")
    print(f"Macro Recall:    {recall_macro:.4f}")
    print(f"Model saved to:  {model_path}")
    print(f"History saved to: {history_path}")


def predict_single_image(image_path: str, model_path: str):
    model = tf.keras.models.load_model(model_path)

    image_bytes = tf.io.read_file(image_path)
    image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
    image = tf.image.resize(image, [32, 32])
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.expand_dims(image, axis=0)

    probs = model.predict(image, verbose=0)[0]
    class_id = int(np.argmax(probs))

    print(f"Predicted class: {CLASS_NAMES[class_id]} ({class_id})")
    print(f"Confidence: {float(probs[class_id]):.4f}")
    top_indices = np.argsort(-probs)[:3]
    print("Top-3 predictions:")
    for idx in top_indices:
        print(f"  - {CLASS_NAMES[int(idx)]}: {float(probs[int(idx)]):.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Simple CIFAR-10 image classifier with TensorFlow/Keras")

    parser.add_argument("--mode", choices=["train", "predict"], default="train")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-split", type=float, default=0.1)
    parser.add_argument("--model-dir", type=str, default="models")
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")

    parser.add_argument("--image-path", type=str, default=None)
    parser.add_argument("--model-path", type=str, default="models/cifar10_cnn.keras")

    return parser.parse_args()


def main():
    args = parse_args()

    if args.mode == "train":
        train(args)
    else:
        if not args.image_path:
            raise ValueError("--image-path is required in predict mode")
        predict_single_image(args.image_path, args.model_path)


if __name__ == "__main__":
    main()
