import sys
from pathlib import Path
import numpy as np
import tensorflow as tf

# Reuse exact project helpers so preprocessing & class order match evaluate_models.py
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import features as feat
from scripts.prepare_dataset import CLASSES
from scripts.evaluate_models import load_model

# 1. Load data & test split
data = feat.load_data()
test_df = data.loc[data.split == "test"].reset_index(drop=True)

# 2. Load MobileNetV2 exactly like evaluate_models.py
mobile = load_model("mobilenetv2")

@tf.function(reduce_retracing=True)
def predict_batch(images):
    return mobile(images, training=False)

# 3. Run inference using the exact same feat.mobile_batches() pipeline
probabilities = np.concatenate(
    [predict_batch(batch).numpy() for batch in feat.mobile_batches(test_df)]
)
confs = probabilities.max(axis=1)
preds = np.asarray(CLASSES)[probabilities.argmax(axis=1)]
actual = test_df["label"].to_numpy()
correct = (actual == preds)

# Save full table for reference
out = test_df[["image_path", "label"]].copy()
out["mobilenetv2_pred"] = preds
out["mobilenetv2_conf"] = confs
out["correct"] = correct
out.to_csv(feat.RESULTS / "test_confidence.csv", index=False)

# 4. Print confidence summary & threshold rejection table
total = len(correct)
total_wrong = int((~correct).sum())
total_right = int(correct.sum())

print(f"\nTotal test images: {total} | Correct: {total_right} | Wrong: {total_wrong}")
print(f"Accuracy: {correct.mean() * 100:.2f}%")
print(f"Mean confidence (correct):   {confs[correct].mean():.4f}")
print(f"Mean confidence (incorrect): {confs[~correct].mean():.4f}\n")

print(
    f"{'Threshold':<10} | {'Flagged':<8} | {'Coverage':<9} | "
    f"{'Acc(Accepted)':<13} | {'Errors Caught':<14} | {'Correct Flagged'}"
)
print("-" * 80)
for t in [0.60, 0.70, 0.80]:
    accepted = confs >= t
    flagged = ~accepted
    n_flagged = int(flagged.sum())
    coverage = accepted.mean() * 100
    acc_accepted = correct[accepted].mean() * 100 if accepted.any() else 0.0
    errors_caught = int((flagged & ~correct).sum())
    right_flagged = int((flagged & correct).sum())
    print(
        f"< {t:<8.2f} | {n_flagged:<8} | {coverage:>7.1f}%  | "
        f"{acc_accepted:>11.2f}%  | {errors_caught:>4} / {total_wrong:<7} | "
        f"{right_flagged} / {total_right}"
    )