"""Download AJLCD-2025 and fine-tune the project's EfficientNetB4 for Jasmine."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_ID = "nwdzwk89zs"
METADATA_URL = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"
FILE_URL = f"https://data.mendeley.com/public-files/datasets/{DATASET_ID}/files/{{file_id}}/file_downloaded"
CLASSES = [
    "Anthracnose", "Chlorosis", "Dried Leaf", "Healthy",
    "Initial Stage", "Leaf Blight", "Leaf Spot", "Pest Damage",
]
CLASS_BY_PREFIX = {label.casefold(): label for label in CLASSES}
CLASS_BY_PREFIX["cholorosis"] = "Chlorosis"
IMAGE_SIZE = (160, 160)


def class_for_filename(filename: str) -> str:
    stem = Path(filename).stem
    prefix, separator, number = stem.rpartition("_")
    if not separator or not number.isdigit():
        raise ValueError(f"Unexpected AJLCD-2025 filename: {filename}")
    try:
        return CLASS_BY_PREFIX[prefix.casefold()]
    except KeyError as exc:
        raise ValueError(f"Unknown AJLCD-2025 class in filename: {filename}") from exc


def download_file(file_info: dict, data_dir: Path) -> bool:
    filename = Path(file_info["filename"]).name
    label = class_for_filename(filename)
    target = data_dir / label / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size == file_info["size"]:
        return False

    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(
        FILE_URL.format(file_id=file_info["id"]),
        headers={"User-Agent": "Fieldwise-AJLCD-2025-training/1.0"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=90) as response, partial.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            if partial.stat().st_size != file_info["size"]:
                raise OSError(
                    f"Downloaded size mismatch for {filename}: "
                    f"expected {file_info['size']}, got {partial.stat().st_size}"
                )
            os.replace(partial, target)
            return True
        except urllib.error.HTTPError as exc:
            if (exc.code not in {408, 429} and exc.code < 500) or attempt == 2:
                raise
        except (OSError, urllib.error.URLError):
            if attempt == 2:
                raise
        finally:
            partial.unlink(missing_ok=True)
        time.sleep(2 ** attempt)
    raise OSError(f"Could not download dataset file {filename} after three attempts.")


def download_dataset(data_dir: Path, workers: int) -> None:
    request = urllib.request.Request(
        METADATA_URL,
        headers={"User-Agent": "Fieldwise-AJLCD-2025-training/1.0"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        metadata = json.load(response)

    files = metadata.get("files", [])
    if not files:
        raise RuntimeError(f"No downloadable files found for Mendeley dataset {DATASET_ID}.")
    seen_classes = {class_for_filename(item["filename"]) for item in files}
    if seen_classes != set(CLASSES):
        raise ValueError(f"Dataset classes do not match expected labels: {sorted(seen_classes)}")

    missing = [
        item for item in files
        if not (
            (data_dir / class_for_filename(item["filename"]) / Path(item["filename"]).name).is_file()
            and (data_dir / class_for_filename(item["filename"]) / Path(item["filename"]).name).stat().st_size
            == item["size"]
        )
    ]
    print(
        f"AJLCD-2025: {len(files)} images, "
        f"{sum(item['size'] for item in files) / (1024 ** 3):.2f} GiB total; "
        f"{len(missing)} files to download.",
        flush=True,
    )
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(download_file, item, data_dir): item for item in missing}
        for completed, future in enumerate(as_completed(futures), start=1):
            item = futures[future]
            try:
                future.result()
            except (OSError, urllib.error.URLError, ValueError) as exc:
                failures.append(f"{item['filename']}: {exc}")
            if completed % 100 == 0 or completed == len(futures):
                print(f"Downloaded {completed}/{len(futures)} missing files.", flush=True)
    if failures:
        sample = "\n".join(failures[:10])
        raise RuntimeError(
            f"{len(failures)} dataset files failed to download. "
            f"Rerun the command to retry missing files.\n{sample}"
        )


def train(args: argparse.Namespace) -> None:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)
    train_ds, validation_ds = tf.keras.utils.image_dataset_from_directory(
        args.data_dir,
        labels="inferred",
        label_mode="int",
        class_names=CLASSES,
        image_size=IMAGE_SIZE,
        batch_size=args.batch_size,
        validation_split=0.2,
        subset="both",
        seed=42,
    )
    training_image_count = len(train_ds.file_paths)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    validation_ds = validation_ds.prefetch(tf.data.AUTOTUNE)

    source_path = args.source_model
    if not source_path.is_file():
        raise FileNotFoundError(
            f"Transfer-learning source model not found: {source_path}. "
            "Install Git LFS and run `git lfs pull` first."
        )
    source_model = tf.keras.models.load_model(source_path, compile=False)
    try:
        backbone = source_model.get_layer("efficientnetb4")
    except ValueError as exc:
        raise ValueError(f"{source_path} does not contain the expected EfficientNetB4 backbone.") from exc

    backbone.trainable = False
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    features = backbone(inputs, training=False)
    if isinstance(features, (list, tuple)):
        if len(features) != 1:
            raise ValueError(f"Expected one EfficientNet feature map, received {len(features)}.")
        features = features[0]
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.Dropout(0.35)(features)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(features)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.model_path.with_name(f"{args.model_path.stem}.training.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
    ]
    print(f"Training 8-class Jasmine classifier on {training_image_count} training images.", flush=True)
    model.fit(train_ds, validation_data=validation_ds, epochs=args.epochs, callbacks=callbacks, shuffle=False)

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
        print("Fine-tuning the last EfficientNetB4 layers.", flush=True)
        model.fit(
            train_ds,
            validation_data=validation_ds,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks,
            shuffle=False,
        )

    if not checkpoint_path.is_file():
        raise RuntimeError("Training did not produce a best-validation model checkpoint.")
    os.replace(checkpoint_path, args.model_path)
    print(f"Saved Jasmine model to {args.model_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "arabian_jasmine")
    parser.add_argument("--source-model", type=Path, default=ROOT / "models" / "plant_disease_recog_model_pwp.keras")
    parser.add_argument("--model-path", type=Path, default=ROOT / "models" / "arabian_jasmine_model.keras")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--fine-tune-epochs", type=int, default=2)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.fine_tune_epochs < 0 or args.workers < 1:
        parser.error("batch size, epochs, and workers must be positive; fine-tune epochs cannot be negative.")
    return args


if __name__ == "__main__":
    options = parse_args()
    download_dataset(options.data_dir, options.workers)
    if options.download_only:
        print(f"Dataset downloaded to {options.data_dir}")
    else:
        train(options)
