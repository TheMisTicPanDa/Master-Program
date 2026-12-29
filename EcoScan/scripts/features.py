"""Shared TrashNet inputs, training augmentation and SVM descriptors."""

from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps
from scipy.ndimage import rotate

from .prepare_dataset import CLASSES, PROJECT_DIR, SEED, prepare

DATA = PROJECT_DIR / "data"
IMAGE_ROOT = DATA / "raw" / "trashnet"
MODELS = PROJECT_DIR / "models"
RESULTS = PROJECT_DIR / "results"
SVM_SIZE = (128, 96)  # width, height
MOBILE_SIZE = (224, 168)
CELL, HOG_BINS, HSV_BINS = 16, 9, 16
ROTATION = 10
LIGHT_RANGE = (0.85, 1.15)


def load_data(manifest=DATA / "dataset_manifest.csv"):
    """Read Guan's split. Sorting only fixes the order of the augmentation draws."""
    frame = pd.read_csv(manifest, usecols=["image_path", "label", "split"])
    if frame.isna().any().any() or frame["image_path"].duplicated().any():
        raise ValueError("The manifest contains missing values or repeated image paths.")
    counts = pd.crosstab(frame["label"], frame["split"])
    if set(counts.index) != set(CLASSES) or set(counts.columns) != {"train", "val", "test"}:
        raise ValueError("Expected six TrashNet labels and train, val and test splits.")
    if (counts == 0).any().any():
        raise ValueError("Every split must include all six classes.")
    for name, label in zip(frame["image_path"], frame["label"]):
        path = Path(name)
        if path.parent != Path(label) or not (IMAGE_ROOT / path).is_file():
            raise ValueError(f"Missing image or incorrect label for {name}")
    return frame.sort_values("image_path").reset_index(drop=True)


def split_id(data):
    csv = data[["image_path", "label", "split"]].to_csv(index=False, lineterminator="\n")
    return sha256(csv.encode()).hexdigest()


def verify_split(data):
    """Rebuild the manifest in a temporary folder and check every assignment."""
    with TemporaryDirectory() as folder:
        rebuilt = Path(folder) / "dataset_manifest.csv"
        prepare(IMAGE_ROOT, rebuilt)
        pd.testing.assert_frame_equal(load_data(rebuilt), data)


def read_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def resize(image, size):
    return ImageOps.fit(image, size, method=Image.Resampling.BILINEAR)


def augment(image, rng):
    angle = rng.uniform(-ROTATION, ROTATION)
    pixels = rotate(np.asarray(image), angle, axes=(0, 1), reshape=False,
                    order=1, mode="nearest", prefilter=False)
    image = ImageEnhance.Brightness(Image.fromarray(pixels)).enhance(rng.uniform(*LIGHT_RANGE))
    return ImageEnhance.Contrast(image).enhance(rng.uniform(*LIGHT_RANGE))


def images(rows, size, augmented=False):
    """Apply the same ordered random draws in both augmented experiments."""
    rng = np.random.default_rng(SEED)
    for name in rows["image_path"]:
        image = resize(read_rgb(IMAGE_ROOT / name), size)
        yield augment(image, rng) if augmented else image


def mobile_batches(rows, augmented=False, batch_size=32):
    photos = images(rows, MOBILE_SIZE, augmented)
    while batch := list(islice(photos, batch_size)):
        yield np.stack([np.asarray(image) for image in batch])


def unit_length(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-8)


def hog_features(image):
    grey = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    dy, dx = np.gradient(grey)
    magnitude = np.hypot(dx, dy)
    angle = (np.arctan2(dy, dx) % np.pi) * (HOG_BINS / np.pi)
    lower = np.floor(angle).astype(int)
    fraction = angle - lower

    height, width = grey.shape
    y, x = np.indices(grey.shape)
    cell_id = (y // CELL) * (width // CELL) + x // CELL
    cells = np.zeros((height // CELL * (width // CELL), HOG_BINS))
    for offset, weight in ((0, 1 - fraction), (1, fraction)):
        bins = cell_id * HOG_BINS + (lower + offset) % HOG_BINS
        votes = np.bincount(bins.ravel(), weights=(magnitude * weight).ravel(),
                            minlength=cells.size)
        cells += votes.reshape(cells.shape)
    cells = cells.reshape(height // CELL, width // CELL, HOG_BINS)

    # L2-Hys normalization over overlapping 2 by 2 cell blocks.
    blocks = np.concatenate([cells[:-1, :-1], cells[:-1, 1:],
                             cells[1:, :-1], cells[1:, 1:]], axis=-1)
    blocks = unit_length(np.minimum(unit_length(blocks), 0.2))
    return unit_length(blocks.ravel())


def colour_features(image):
    hsv = np.asarray(image.convert("HSV"))
    mid_y, mid_x = hsv.shape[0] // 2, hsv.shape[1] // 2
    regions = (hsv, hsv[:mid_y, :mid_x], hsv[:mid_y, mid_x:],
               hsv[mid_y:, :mid_x], hsv[mid_y:, mid_x:])
    features = []
    for region in regions:
        for channel in range(3):
            bins = region[..., channel].ravel() // (256 // HSV_BINS)
            counts = np.bincount(bins, minlength=HSV_BINS)
            features.extend(np.sqrt(counts / counts.sum()))
    return unit_length(np.asarray(features))


def describe(image):
    return np.concatenate([hog_features(image), colour_features(image)]).astype(np.float32)


def svm_features(rows, augmented=False):
    return np.stack([describe(image) for image in images(rows, SVM_SIZE, augmented)])


def preview(data):
    """Show one training example at each processing stage."""
    import matplotlib.pyplot as plt

    item = data.loc[(data["split"] == "train") & (data["label"] == "plastic")].iloc[0]
    photo = read_rgb(IMAGE_ROOT / item.image_path)
    small = resize(photo, SVM_SIZE)
    dy, dx = np.gradient(np.asarray(small.convert("L"), dtype=np.float32))
    views = [photo, small, np.hypot(dx, dy), augment(small, np.random.default_rng(SEED))]
    titles = ["Original", "SVM input", "Edge strength", "Training augmentation"]
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.6), layout="constrained")
    for ax, view, title in zip(axes, views, titles):
        ax.imshow(view, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(item.image_path)
    return fig
