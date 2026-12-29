"""Train one experiment or all three. Only train and validation images are used here."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import tensorflow as tf
import keras
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import features as feat
from scripts.prepare_dataset import CLASSES, SEED


RUNS = ("baseline", "augmented", "mobilenetv2")
C_GRID = (1.0, 5.0, 20.0)
GAMMA = 2.0
LR = 0.001
BATCH_SIZE = 64
MAX_EPOCHS = 30
PATIENCE = 5


def validation_metrics(truth, predicted):
    return {
        "accuracy": accuracy_score(truth, predicted),
        "macro_f1": f1_score(truth, predicted, labels=CLASSES, average="macro", zero_division=0),
    }


def model_path(name):
    return feat.MODELS / (name + (".keras" if name == "mobilenetv2" else ".joblib"))


def read_run(name, data):
    record = feat.MODELS / f"{name}.json"
    if not record.exists() or not model_path(name).exists():
        raise FileNotFoundError(f"Train {name} first with python scripts/train_models.py --model {name}")
    settings = json.loads(record.read_text(encoding="utf-8"))
    if settings["split_sha256"] != feat.split_id(data) or settings["labels"] != list(CLASSES):
        raise ValueError(f"The current manifest differs from the one used for {name}. Retrain this model.")
    return settings


def save_run(name, data, model, metrics, parameters):
    """Keep each fitted model independent so other experiments can be skipped."""
    feat.MODELS.mkdir(exist_ok=True)
    feat.RESULTS.mkdir(exist_ok=True)
    run = {
        "model": name, "seed": SEED, "labels": list(CLASSES),
        "split_sha256": feat.split_id(data), "parameters": parameters, "validation": metrics,
        "split_counts": data["split"].value_counts().to_dict(),
        "python": sys.version.split()[0],
        "packages": {key: version(key) for key in ("numpy", "Pillow", "scipy", "scikit-learn", "joblib")},
    }
    if name != "baseline":
        run["training_augmentation"] = {
            "rotation_degrees": [-feat.ROTATION, feat.ROTATION],
            "brightness_range": feat.LIGHT_RANGE, "contrast_range": feat.LIGHT_RANGE,
            "views_per_image": 2, "weight_per_view": 0.5,
        }
    path = model_path(name)
    with TemporaryDirectory(dir=feat.MODELS) as folder:
        checkpoint = Path(folder) / path.name
        if name == "mobilenetv2":
            model.save(checkpoint)
        else:
            joblib.dump(model, checkpoint, compress=3)
        details = checkpoint.with_suffix(".json")
        details.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        checkpoint.replace(path)
        details.replace(path.with_suffix(".json"))
    print(f"{name} | validation accuracy {metrics['accuracy']:.4f} | macro-F1 {metrics['macro_f1']:.4f}")


def svm_inputs(data):
    """Reuse these two matrices when debugging both SVMs in one session."""
    train = data.loc[data.split == "train"]
    val = data.loc[data.split == "val"]
    return feat.svm_features(train), feat.svm_features(val)


def svm(c):
    return SVC(kernel="rbf", C=c, gamma=GAMMA, class_weight="balanced", cache_size=512)


def svm_parameters(model):
    return {
        "kernel": model.kernel, "C": model.C, "gamma": model.gamma, "class_weight": model.class_weight,
        "input_width_height": feat.SVM_SIZE, "feature_count": model.n_features_in_,
        "hog_cell": feat.CELL, "hog_bins": feat.HOG_BINS, "hsv_bins": feat.HSV_BINS,
        "pretrained_weights": None,
    }


def train_svm_baseline(data, inputs=None):
    x_train, x_val = svm_inputs(data) if inputs is None else inputs
    y_train = data.loc[data.split == "train", "label"]
    y_val = data.loc[data.split == "val", "label"]
    trials = []
    best_score = -1
    for c in sorted(C_GRID):
        candidate = svm(c).fit(x_train, y_train)
        scores = validation_metrics(y_val, candidate.predict(x_val))
        trials.append({"C": c, **scores})
        if scores["macro_f1"] > best_score:
            best_model, best_metrics = candidate, scores
            best_score = scores["macro_f1"]
    save_run("baseline", data, best_model, best_metrics, svm_parameters(best_model))
    search = pd.DataFrame(trials)
    search.to_csv(feat.RESULTS / "svm_c_search.csv", index=False)
    return search


def train_svm_augmented(data, inputs=None):
    baseline = read_run("baseline", data)
    model = svm(baseline["parameters"]["C"])
    if model.gamma != baseline["parameters"]["gamma"]:
        raise ValueError("Rerun the baseline before changing the shared kernel settings.")
    x_train, x_val = svm_inputs(data) if inputs is None else inputs
    train = data.loc[data.split == "train"]
    x_aug = feat.svm_features(train, augmented=True)
    x_both = np.concatenate([x_train, x_aug])
    y_both = np.tile(train.label.to_numpy(), 2)
    # One original and one transformed view share the weight of one sample.
    model.fit(x_both, y_both, sample_weight=np.full(len(y_both), 0.5))
    scores = validation_metrics(data.loc[data.split == "val", "label"], model.predict(x_val))
    save_run("augmented", data, model, scores, svm_parameters(model))


def mobile_inputs(data):
    """Extract features once, before the first epoch of head training."""


    width, height = feat.MOBILE_SIZE
    backbone = keras.applications.MobileNetV2(
        input_shape=(width, width, 3), weights="imagenet", include_top=False, pooling="avg")
    backbone.trainable = False
    pixels = keras.Input(shape=(height, width, 3), dtype="uint8", name="rgb_image")
    x = keras.layers.Rescaling(1 / 127.5, offset=-1)(pixels)
    pad = (width - height) // 2
    x = keras.layers.ZeroPadding2D(padding=((pad, pad), (0, 0)))(x)
    encoder = keras.Model(pixels, backbone(x, training=False), name="frozen_encoder")

    @tf.function(input_signature=[tf.TensorSpec((None, height, width, 3), tf.uint8)])
    def encode(batch):
        return encoder(batch, training=False)

    def embeddings(rows, augmented=False):
        return np.concatenate([encode(batch).numpy() for batch in feat.mobile_batches(rows, augmented)])

    train = data.loc[data.split == "train"]
    val = data.loc[data.split == "val"]
    x_train = np.concatenate([embeddings(train), embeddings(train, augmented=True)])
    return encoder, x_train, embeddings(val)


def train_mobilenet(data):

    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    encoder, x_train, x_val = mobile_inputs(data)
    train = data.loc[data.split == "train"]
    val = data.loc[data.split == "val"]
    label_id = {label: i for i, label in enumerate(CLASSES)}
    train_ids = np.tile(train.label.map(label_id).to_numpy(), 2)
    val_ids = val.label.map(label_id).to_numpy()
    y_train = keras.utils.to_categorical(train_ids, len(CLASSES))
    y_val = keras.utils.to_categorical(val_ids, len(CLASSES))
    counts = train.label.value_counts().reindex(CLASSES).to_numpy()
    weights = len(train) / (len(CLASSES) * counts)
    sample_weights = (0.5 * weights[train_ids]).astype("float32")

    # --- Stage 1: Train classification head on frozen features ---
    head = keras.Sequential([
        keras.Input(shape=(x_train.shape[1],)),
        keras.layers.Dense(len(CLASSES), activation="softmax"),
    ], name="material_head")
    head.compile(optimizer=keras.optimizers.Adam(LR), loss="categorical_crossentropy",
                 metrics=["accuracy", keras.metrics.F1Score(average="macro", name="macro_f1")])
    stop = keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max",
                                         patience=PATIENCE, restore_best_weights=True)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    batches = tf.data.Dataset.from_tensor_slices((x_train, y_train, sample_weights))
    batches = batches.shuffle(len(y_train), seed=SEED).batch(BATCH_SIZE).with_options(options)
    validation = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(BATCH_SIZE).with_options(options)
    fit = head.fit(batches, validation_data=validation, epochs=MAX_EPOCHS,
                   shuffle=False, callbacks=[stop], verbose=0)
    history = pd.DataFrame(fit.history)
    history.index = pd.RangeIndex(1, len(history) + 1, name="epoch")

    # --- Stage 2: Fine-tune top 30 layers of MobileNetV2 ---
    model = keras.Model(encoder.input, head(encoder.output), name="trashnet_mobilenetv2")
    backbone = encoder.layers[-1]  # MobileNetV2 inside the encoder
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False

    # Build image-level datasets for fine-tuning
    def make_image_ds(rows, is_train=False):
        imgs = np.concatenate([b for b in feat.mobile_batches(rows, augmented=False)])
        ids = rows.label.map(label_id).to_numpy()
        if is_train:
            imgs_aug = np.concatenate([b for b in feat.mobile_batches(rows, augmented=True)])
            imgs = np.concatenate([imgs, imgs_aug])
            ids = np.tile(ids, 2)
            sw = (0.5 * weights[ids]).astype("float32")
            ds = tf.data.Dataset.from_tensor_slices((imgs, keras.utils.to_categorical(ids, len(CLASSES)), sw))
            return ds.shuffle(len(ids), seed=SEED).batch(BATCH_SIZE).with_options(options)
        ds = tf.data.Dataset.from_tensor_slices((imgs, keras.utils.to_categorical(ids, len(CLASSES))))
        return ds.batch(BATCH_SIZE).with_options(options)

    ft_train = make_image_ds(train, is_train=True)
    ft_val = make_image_ds(val, is_train=False)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.F1Score(average="macro", name="macro_f1")],
    )
    ft_stop = keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max",
                                            patience=3, restore_best_weights=True)
    ft_fit = model.fit(ft_train, validation_data=ft_val, epochs=10,
                       callbacks=[ft_stop], verbose=1)

    ft_history = pd.DataFrame(ft_fit.history)
    ft_history.index = pd.RangeIndex(len(history) + 1, len(history) + len(ft_history) + 1, name="epoch")
    history = pd.concat([history, ft_history])

    # Evaluate final fine-tuned model
    val_probs = model.predict(ft_val, verbose=0)
    ids = val_probs.argmax(axis=1)
    scores = validation_metrics(val.label, np.asarray(CLASSES)[ids])

    params = {
        "backbone": "MobileNetV2", "pretrained_weights": "ImageNet", "backbone_trainable": "top_30_layers",
        "input_width_height": feat.MOBILE_SIZE, "padding_top_bottom": [28, 28],
        "classifier": f"Dense({len(CLASSES)}, softmax)", "optimizer": "Adam", "loss": "categorical_crossentropy",
        "learning_rate": LR, "fine_tune_lr": 1e-5, "batch_size": BATCH_SIZE, "class_weight": "balanced",
        "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "epochs_run": len(history),
        "best_epoch": int(history["val_macro_f1"].idxmax()), "tensorflow": tf.__version__,
    }
    save_run("mobilenetv2", data, model, scores, params)
    history.to_csv(feat.RESULTS / "mobilenetv2_history.csv")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("all", *RUNS), default="all")
    choice = parser.parse_args().model
    data = feat.load_data()
    if choice in ("all", "baseline", "augmented"):
        inputs = svm_inputs(data)
        if choice in ("all", "baseline"):
            train_svm_baseline(data, inputs)
        if choice in ("all", "augmented"):
            train_svm_augmented(data, inputs)
    if choice in ("all", "mobilenetv2"):
        train_mobilenet(data)


if __name__ == "__main__":
    main()
