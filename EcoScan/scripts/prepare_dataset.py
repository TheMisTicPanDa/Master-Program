"""Validate the six TrashNet classes and write a stratified CSV manifest."""

import argparse
import csv
import random
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageOps


PROJECT_DIR = Path(__file__).resolve().parents[1]
CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash", "clothes", "others")
SPLIT_WEIGHTS = (("train", 70), ("val", 15), ("test", 15))
SEED = 42


def image_digest(path):
    with Image.open(path) as image:
        if image.format != "JPEG":
            raise ValueError("expected a JPEG image")
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        return rgb.size, sha256(rgb.tobytes()).digest()


def allocate_counts(size):
    quotas = [divmod(size * weight, 100) for _, weight in SPLIT_WEIGHTS]
    counts = [whole for whole, _ in quotas]
    by_remainder = sorted(range(len(quotas)), key=lambda index: -quotas[index][1])
    for index in by_remainder[: size - sum(counts)]:
        counts[index] += 1
    return counts


def prepare(image_root, output):
    rng = random.Random(SEED)
    seen = {}
    issues = []
    rows = []
    summary = []

    for label in CLASSES:
        files = sorted(path for path in (image_root / label).glob("*.jpg") if path.is_file())
        counts = allocate_counts(len(files))
        if min(counts) == 0:
            issues.append(f"{label}: needs enough JPEGs for all three splits")
        for path in files:
            relative_path = path.relative_to(image_root).as_posix()
            try:
                digest = image_digest(path)
            except (OSError, ValueError) as error:
                issues.append(f"{relative_path}: {error}")
                continue
            if digest in seen:
                issues.append(f"Exact duplicate: {relative_path} and {seen[digest]}")
            else:
                seen[digest] = relative_path

        rng.shuffle(files)
        offset = 0
        for (split, _), count in zip(SPLIT_WEIGHTS, counts):
            for path in files[offset : offset + count]:
                rows.append((path.relative_to(image_root).as_posix(), label, split, "TrashNet"))
            offset += count
        summary.append((label, *counts))

    if issues:
        raise SystemExit("Resolve these dataset issues before splitting:\n" + "\n".join(issues))

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_path", "label", "split", "source"))
        writer.writerows(rows)
    temporary.replace(output)

    print("class,train,val,test")
    for row in summary:
        print(",".join(map(str, row)))
    totals = [sum(row[column] for row in summary) for column in range(1, 4)]
    print("total," + ",".join(map(str, totals)))
    print(f"Wrote {len(rows)} rows to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, default=PROJECT_DIR / "data" / "raw" / "trashnet")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "data" / "dataset_manifest.csv")
    args = parser.parse_args()
    prepare(args.image_root.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
