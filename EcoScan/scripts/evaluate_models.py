"""Compare the fitted models on the same test set or predict one image."""

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import features as feat
from scripts.prepare_dataset import CLASSES
from scripts.train_models import RUNS, model_path, read_run


def validation_table(data):
    runs = {name: read_run(name, data) for name in RUNS}
    if runs["baseline"]["parameters"] != runs["augmented"]["parameters"]:
        raise ValueError("Retrain the augmented SVM using the current baseline settings.")
    scores = {name: run["validation"] for name, run in runs.items()}
    return pd.DataFrame.from_dict(scores, orient="index").rename_axis("model")


def load_model(name):
    if name == "mobilenetv2":
        from tensorflow import keras

        return keras.models.load_model(model_path(name), compile=False)
    return joblib.load(model_path(name))


def predict_image(path, model, name):
    """Use the same RGB conversion, resizing and class order as training."""
    photo = feat.read_rgb(path)
    if name == "mobilenetv2":
        pixels = np.asarray(feat.resize(photo, feat.MOBILE_SIZE))[None, ...]
        probabilities = model(pixels, training=False).numpy()[0]
        return CLASSES[int(probabilities.argmax())]
    vector = feat.describe(feat.resize(photo, feat.SVM_SIZE))
    return str(model.predict(vector[None, :])[0])


def test_predictions(test):
    import tensorflow as tf

    table = test[["image_path", "label"]].rename(columns={"label": "true_label"}).copy()
    features = feat.svm_features(test)
    for name in ("baseline", "augmented"):
        table[name] = load_model(name).predict(features)
    mobile = load_model("mobilenetv2")

    @tf.function(reduce_retracing=True)
    def predict_batch(images):
        return mobile(images, training=False)

    probabilities = np.concatenate([predict_batch(batch).numpy() for batch in feat.mobile_batches(test)])
    table["mobilenetv2"] = np.asarray(CLASSES)[probabilities.argmax(axis=1)]
    return table


def compute_metrics(predictions):
    actual = predictions.true_label
    summary, by_class, errors = [], [], []
    for name in RUNS:
        predicted = predictions[name]
        p, r, f1, n = precision_recall_fscore_support(actual, predicted, labels=CLASSES, zero_division=0)
        summary.append({"model": name, "correct": int((actual == predicted).sum()),
                        "accuracy": accuracy_score(actual, predicted), "macro_precision": p.mean(),
                        "macro_recall": r.mean(), "macro_f1": f1.mean()})
        by_class.append(pd.DataFrame({"model": name, "label": CLASSES, "precision": p,
                                      "recall": r, "f1": f1, "support": n}))
        wrong = predictions.loc[actual != predicted, ["true_label", name, "image_path"]]
        pairs = (wrong.rename(columns={name: "predicted_label"})
                 .groupby(["true_label", "predicted_label"])["image_path"]
                 .agg(count="size", example_path="first").reset_index()
                 .sort_values("count", ascending=False, kind="stable"))
        pairs.insert(0, "model", name)
        errors.append(pairs)
    return (pd.DataFrame(summary).set_index("model"),
            pd.concat(by_class, ignore_index=True), pd.concat(errors, ignore_index=True))


def save_figures(predictions, errors):
    matrices = [confusion_matrix(predictions.true_label, predictions[name], labels=CLASSES)
                for name in RUNS]
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4), layout="constrained")
    titles = ["Baseline SVM", "Augmented SVM", "MobileNetV2"]
    for ax, title, matrix in zip(axes, titles, matrices):
        ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d", xticks_rotation=35,
            im_kw={"vmin": 0, "vmax": np.max(matrices)})
        ax.set_title(title)
    fig.savefig(feat.RESULTS / "confusion_matrices.png", dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(10, 5.8), layout="constrained")
    for column, name, title in zip(axes.T, RUNS, titles):
        column[0].set_title(title)
        for ax in column:
            ax.set_xticks([])
            ax.set_yticks([])
        examples = errors.loc[errors.model == name].head(2)
        for ax, row in zip(column, examples.itertuples()):
            ax.imshow(feat.read_rgb(feat.IMAGE_ROOT / row.example_path))
            ax.set_xlabel(f"{row.true_label} → {row.predicted_label} ({row.count} cases)\n{row.example_path}",
                          fontsize=9)
        for ax in column[len(examples):]:
            ax.axis("off")
    fig.suptitle("Most frequent errors · true → predicted")
    fig.savefig(feat.RESULTS / "error_examples.jpg", dpi=140)
    plt.close(fig)


def evaluate(data):
    validation = validation_table(data)
    selected = validation.macro_f1.idxmax()
    print("Selected on validation macro-F1:", selected)
    predictions = test_predictions(data.loc[data.split == "test"])
    scores, per_class, errors = compute_metrics(predictions)
    comparison = scores.drop(columns="correct").T.rename_axis("metric")
    comparison["highest"] = [" / ".join(row.index[row == row.max()]) for _, row in comparison.iterrows()]
    feat.RESULTS.mkdir(exist_ok=True)
    validation.to_csv(feat.RESULTS / "validation_scores.csv", float_format="%.6f")
    comparison.to_csv(feat.RESULTS / "test_comparison.csv", float_format="%.6f")
    per_class.to_csv(feat.RESULTS / "per_class_scores.csv", index=False, float_format="%.6f")
    predictions.to_csv(feat.RESULTS / "test_predictions.csv", index=False)
    errors.to_csv(feat.RESULTS / "error_pairs.csv", index=False)
    save_figures(predictions, errors)
    return scores, per_class, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Classify a single photo instead of running evaluation.")
    parser.add_argument("--model", choices=RUNS, help="Override validation selection for --image.")
    args = parser.parse_args()
    if args.image:
        name = args.model or validation_table(feat.load_data()).macro_f1.idxmax()
        print(f"{name}: {predict_image(args.image, load_model(name), name)}")
    else:
        if args.model:
            parser.error("--model requires --image")
        scores, _, _ = evaluate(feat.load_data())
        print(scores.round(4).to_string())


if __name__ == "__main__":
    main()
