# Campus Waste Classification and Recycling

**WQF7006 · Group 8**

The model classifies one waste item per photo as **cardboard, glass, metal, paper, plastic or other waste** (`trash`). Students can match the material to campus bin labels.

**Project structure**

```text
WQF7006_Waste_Classification/
  main.ipynb                   Step-by-step experiments and predictions
  data/
    raw/trashnet/              Images grouped by class
    dataset_manifest.csv       Image paths, labels, splits and source
  scripts/
    __init__.py                Python package marker
    prepare_dataset.py         Image checks and dataset split
    features.py                Image loading, augmentation and SVM features
    train_models.py            Model training and validation
    evaluate_models.py         Test metrics, error examples and single-image prediction
  models/                      Trained models and settings
  results/                     Predictions, scores and figures
  requirements.txt
  README.md
```

**Quick start**

- **Colab(recommend)** — Open `main.ipynb`, run the first code cell and upload the complete `WQF7006_Waste_Modular_v2.zip` when prompted.
- **Local Jupyter** — Extract the ZIP and open `main.ipynb` in the project folder. Run the cells in order.

**Run controls**

By default, training replaces all three saved models. Set `TRAIN = set()` to reuse them or `TRAIN = {"mobilenetv2"}` to retrain just MobileNetV2. Set `CHECK_IMAGES = True` to verify the split.

**Local Python** — Run these commands from the extracted project folder. Skip training to reuse the saved models.

```bash
python -m pip install -r requirements.txt
python scripts/train_models.py  # Optional: retrain all three models
python scripts/evaluate_models.py
python scripts/evaluate_models.py --image data/raw/trashnet/plastic/plastic100.jpg
```

To train one model, append `--model baseline`, `--model augmented` or `--model mobilenetv2` to the training command. Rerun evaluation to refresh the results.

## 1. Dataset and Preprocessing

### 1.1 Dataset

The images come from [TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang. We excluded three pixel-identical duplicates found across classes (`plastic152.jpg`, `plastic332.jpg` and `metal91.jpg`).

All runs use the same stratified split of **2,524 photos** (seed 42). Each class contributes roughly 70% to training (1,767 total), 15% to validation (380) and 15% to testing (377).

Run `python scripts/prepare_dataset.py` to check JPEG files and exact duplicates, then rebuild `data/dataset_manifest.csv`. Paths are relative to `data/raw/trashnet/`. When adding photos, keep all views of the same physical item in one split.

### 1.2 Image Preprocessing and Augmentation

| Model | Input preparation |
|---|---|
| Both SVMs | Resize each RGB image to 128 × 96 pixels before extracting shape and colour features. |
| MobileNetV2 | Resize to 224 × 168, scale pixels to [−1, 1] and pad to 224 × 224 to preserve the image proportions. |

**Augmentation** adds one copy per training photo in runs 2 and 3. After resizing, rotate the copy by −10° to +10° and adjust brightness and contrast independently by factors of 0.85–1.15. Both runs use the same random settings per photo and **3,534 training inputs** each. Validation and test photos stay unaugmented.

## 2. Model Development

### 2.1 Model Selection and Experimental Design

With 1,767 training photos, an SVM provides a baseline using shape and colour features that require no training. The next two runs address different questions.

- **Does augmentation help?** Keep the SVM features, kernel and regularisation fixed and vary the training images.
- **How does transfer learning compare?** Freeze MobileNetV2 to limit the number of trainable parameters. This run also uses a higher resolution, so the comparison with the augmented SVM measures both changes together.

### 2.2 Baseline SVM

The RBF-SVM uses **1,500 features** per image (1,260 HOG edge features and 240 HSV colour features), balanced class weights and `gamma = 2`. We compare C values of 1, 5 and 20 by validation macro-F1. Ties favour the smaller C. The [parameter search](results/svm_c_search.csv) selected **C = 5**.

### 2.3 Augmented SVM

The second SVM reuses the baseline’s C. The original and its augmented copy each receive half the sample weight, keeping the total weight per photo unchanged.

### 2.4 MobileNetV2 Transfer Learning

The frozen [MobileNetV2](https://keras.io/api/applications/mobilenet/#mobilenetv2-function) backbone uses ImageNet weights and returns 1,280 features per image after global average pooling. Only the six-class softmax layer is trained.

We use Adam (learning rate 0.001, batch size 64) for up to 30 epochs. After five epochs without improvement in validation macro-F1, training stops and restores the best weights. In the saved run, the best epoch was **23**. Initial training downloads the ImageNet weights.

## 3. Validation and Model Selection

The training set contains 416 paper photos but only 96 labelled `trash`. **Macro-F1** gives all six classes equal weight by averaging their individual F1 scores. The model with the highest validation macro-F1 is selected before testing.

| Model | Validation accuracy | Validation macro-F1 |
|---|---:|---:|
| Baseline SVM | 82.11% | 0.8065 |
| Augmented SVM | 82.37% | 0.8157 |
| MobileNetV2 | 85.79% | 0.8443 |

**MobileNetV2** was selected for single-image prediction.

## 4. Performance Evaluation

### 4.1 Test Results

All models use the same 377 test photos. Accuracy is the share classified correctly. Macro scores average the six class scores equally.

| Model | Correct | Accuracy | Macro precision | Macro recall | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Baseline SVM | 301/377 | 79.84% | 0.8138 | 0.7607 | 0.7767 |
| Augmented SVM | 303/377 | 80.37% | 0.8186 | 0.7652 | 0.7814 |
| MobileNetV2 | 312/377 | 82.76% | 0.8102 | 0.8071 | 0.8074 |

Augmentation improved the SVM score by two correct predictions. The augmented SVM led on macro precision. MobileNetV2 led on accuracy, macro recall and macro-F1. See [per-class scores](results/per_class_scores.csv) and [predictions](results/test_predictions.csv).

### 4.2 Confusion Matrices and Error Analysis

Rows show true labels and columns show predictions. Entries on the diagonal are correct. The example images show the two most frequent errors for each model.

MobileNetV2 misclassified **12 of 75 glass items as metal** and 3 of 61 metal items as glass. See [confusion matrices](results/confusion_matrices.png) and [example images](results/error_examples.jpg).

## 5. Single-image Prediction

Leave `PHOTO = ""` to classify a plastic item from the test set. To try your own photo, upload it to Colab, set `PHOTO` to its path (for example, `"/content/bottle.jpg"`) and run the last code cell. The model selected in Section 3 returns one label.

Locally, replace the path after `--image` in Quick Start. Append a model flag such as `--model baseline` to override the selection.

**Scope and limitations.** TrashNet has mostly uniform backgrounds. Testing under campus lighting and clutter requires a separate set of photos collected with permission. Locating several items per photo would require an object detector trained with bounding boxes.

[TrashNet dataset](https://github.com/garythung/trashnet) · [MobileNetV2](https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2) · [Keras transfer learning guide](https://keras.io/guides/transfer_learning/)
