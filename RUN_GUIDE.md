# Execution Guide

This document describes how to reproduce the experiments. Commands are run from the repository
root. Reported durations are approximate and refer to a dual-core laptop CPU without a GPU.

## 1. Requirements

```
pip install -r requirements.txt
```

The FakeAVCeleb v1.2 dataset must be obtained separately. The ImageNet ResNet-18 weights
(`resnet18-f37072fd.pth`) are downloaded automatically if no local copy is found. The locations of
the dataset and the weights are configured as described in `README.md`.

The frame bank used for backbone fine-tuning requires approximately 3.4 GB of disk space.

## 2. Experimental procedure

| Step | Description | Duration |
|:---:|---|:---:|
| 1 | Feature extraction with the ImageNet backbone | 4-7 h |
| 2 | Baseline training and evaluation | 30 min |
| 3 | Backbone fine-tuning | 2.5-4.5 h |
| 4 | Feature extraction with the fine-tuned backbone | 5-5.5 h |
| 5 | Final training and evaluation | 30 min |

**Step 1: feature extraction with the ImageNet backbone**
```
python audio_visual_detector.py --mode extract
```
The features are stored in `features_v3/`. This cache is required by the subsequent steps.

**Step 2: baseline training and evaluation**
```
python audio_visual_detector.py --mode train --folds 1 --out_dir results_v31_fold1
```

**Step 3: backbone fine-tuning**
```
python finetune_backbone.py
```
The checkpoint is written to `backbone_ft/resnet18_ft_fold1.pth`. The script also reports the
validation performance of the fine-tuned backbone and of a linear probe on ImageNet features.

**Step 4: feature extraction with the fine-tuned backbone**
```
python audio_visual_detector.py --mode extract --backbone_ckpt backbone_ft/resnet18_ft_fold1.pth --audio_from features_v3 --cache_dir features_ft
```
Audio features are copied from `features_v3/`, since they do not depend on the visual backbone.

**Step 5: final training and evaluation**
```
python audio_visual_detector.py --mode train --folds 1 --backbone_ckpt backbone_ft/resnet18_ft_fold1.pth --cache_dir features_ft --out_dir results_ft
```

Steps 2 and 5 use the same data split and training configuration and differ only in the visual
features. Their comparison therefore measures the effect of backbone fine-tuning.

Feature extraction and backbone fine-tuning can be resumed after an interruption by repeating the
same command. Training with `--mode train` restarts from the beginning.

## 3. Output files

Each training run writes the following files to the directory given by `--out_dir`.

| File | Content |
|---|---|
| `results.json` | Metrics, selected thresholds and configuration |
| `test_predictions.csv` | Predicted probability and class for each test video |
| `test_split.json` | Paths of the test videos |
| `train_log.txt` | Training and evaluation log |
| `detector_fold*.pth` | Model checkpoints (not included in the repository) |

## 4. Evaluation protocol

| Stage | Data |
|---|---|
| Identity-grouped split | 80% development, 20% test |
| Backbone fine-tuning | Training identities of fold 1; epoch selected on the validation split |
| Stage 1 (self-supervised) | Real videos of the training split |
| Stage 2 (supervised) | Training split |
| Early stopping and threshold selection | Validation split |
| Final evaluation | Held-out test identities, with the threshold fixed |

**Threshold selection.** A threshold is feasible if accuracy, macro-precision, macro-recall and
macro-F1 are all at least 0.80 on the validation split. The feasible threshold with the highest
macro-F1 is selected. If no threshold is feasible, the one that maximises the smallest of the four
metrics is used, and this is recorded in the log.

**Leakage prevention.** The backbone checkpoint stores the identities used for fine-tuning.
`audio_visual_detector.py` terminates with an error if any of them occurs in the validation or test set of a
selected fold. The backbone fine-tuned on fold 1 can therefore only be used with `--folds 1`.

**Cross-validation.** Fine-tuning was performed for a single fold because of computational
constraints. With ImageNet features, all five folds can be trained by omitting `--folds`. The test
predictions are then combined by averaging the logit margins of the fold models relative to their
respective thresholds.

## 5. Reported metrics

Metrics are reported for two views of the same test predictions:

- **Natural:** the original class distribution of approximately 1:42. Accuracy and fake-class
  metrics are dominated by the majority class, so macro and real-class metrics are more informative.
- **Class-balanced:** both classes have equal total weight, which estimates the performance on a
  balanced test set.

AUC and average precision are reported in addition, as they do not depend on the threshold.

## 6. Configuration options

| Option | Description |
|---|---|
| `--folds` | Folds to run, for example `1` or `1,3` (default: all) |
| `--img_size`, `--n_frames`, `--face_crop` | Extraction settings; a change requires a new `--cache_dir` |
| `--thr_objective min_metric` | Select the threshold by the smallest of the four metrics |
| `--thr_view class_balanced` | Select the threshold under equal class weights |
| `--max_samples` | Use a random subset of the videos for testing the installation |

The complete list of options is available through `python audio_visual_detector.py --help` and
`python finetune_backbone.py --help`.

The installation can be verified with a reduced configuration. Its results are not meaningful:
```
python audio_visual_detector.py --mode all --max_samples 600 --epochs_s1 2 --epochs_s2 2 --cache_dir features_debug --out_dir results_debug
```
