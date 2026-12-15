"""Train the first-stage leaf vs. non-leaf gate for Fieldwise."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = (160, 160)
CLASS_NAMES = ["leaf", "not_leaf"]


def train(args: argparse.Namespace) -> None:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)
    train_ds, validation_ds = tf.keras.utils.image_dataset_from_directory(
        args.data_dir,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        subset="both",
        seed=args.seed,
    )
    for dataset_name, dataset in (("training", train_ds), ("validation", validation_ds)):
        for class_name in CLASS_NAMES:
            if not any(Path(path).parent.name == class_name for path in dataset.file_paths):
                raise ValueError(f"No {dataset_name} images found for {class_name} in {args.data_dir}")

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    validation_ds = validation_ds.prefetch(tf.data.AUTOTUNE)
    if not args.source_model.is_file():
        raise FileNotFoundError(f"EfficientNet source model not found: {args.source_model}")
    source = tf.keras.models.load_model(args.source_model, compile=False)
    try:
        backbone = source.get_layer("efficientnetb4")
    except ValueError as exc:
        raise ValueError("The source model must contain an 'efficientnetb4' layer.") from exc

    backbone.trainable = False
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    features = backbone(inputs, training=False)
    if isinstance(features, (list, tuple)):
        if len(features) != 1:
            raise ValueError(f"Expected one feature map, got {len(features)}.")
        features = features[0]
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.Dropout(0.35)(features)
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="leaf_gate")(features)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.model_path.with_name(args.model_path.stem + ".training.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
    ]
    model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        shuffle=False,
    )

    if args.fine_tune_epochs:
        backbone.trainable = True
        for layer in backbone.layers[:-30]:
            layer.trainable = False
        for layer in backbone.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            train_ds,
            validation_data=validation_ds,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks,
            shuffle=False,
        )

    if not checkpoint.is_file():
        raise RuntimeError("Training did not produce a validation checkpoint.")
    os.replace(checkpoint, args.model_path)
    print(f"Saved two-class leaf detector to {args.model_path}", flush=True)
    print("Review validation results and test with separate field images before deployment.", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "leaf_gate")
    parser.add_argument(
        "--source-model",
        type=Path,
        default=ROOT / "models" / "plant_disease_recog_model_pwp.keras",
    )
    parser.add_argument("--model-path", type=Path, default=ROOT / "models" / "leaf_detector.keras")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--fine-tune-epochs", type=int, default=2)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.fine_tune_epochs < 0:
        parser.error("Batch size and epochs must be positive; fine-tune epochs cannot be negative.")
    if not 0.05 <= args.validation_split <= 0.5:
        parser.error("Validation split must be between 0.05 and 0.5.")
    if not all((args.data_dir / name).is_dir() for name in CLASS_NAMES):
        parser.error(
            f"Create {args.data_dir / 'leaf'} and {args.data_dir / 'not_leaf'} "
            "and add labelled images."
        )
    return args


if __name__ == "__main__":
    train(parse_args())
