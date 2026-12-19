# Code Reference

This document summarises the source files and the purpose of their classes and functions.

The following abbreviations denote the FakeAVCeleb categories: RVRA (RealVideo-RealAudio), RVFA
(RealVideo-FakeAudio), FVRA (FakeVideo-RealAudio) and FVFA (FakeVideo-FakeAudio).

## 1. Overview

| File | Role |
|---|---|
| `finetune_backbone.py` | Adapts the ImageNet ResNet-18 to face frames of genuine and manipulated video |
| `audio_visual_detector.py` | Extracts features, trains the two-stage model and evaluates it |
| `eval_utils.py` | Provides data splits, threshold selection and metrics for both scripts |

## 2. `audio_visual_detector.py`

### Dataset and feature extraction

| Function or class | Purpose |
|---|---|
| `first_existing` | Selects the first available path from a list of candidates |
| `get_ffmpeg` | Locates the FFmpeg executable |
| `discover_dataset` | Lists all videos with their category label and identity |
| `face_detector`, `face_box` | Detect the largest face and return an enlarged crop region |
| `read_frames` | Samples, crops and resizes a fixed number of frames per video |
| `load_audio` | Loads the audio track as a mono 16 kHz waveform |
| `audio_features` | Computes MFCC statistics and log-RMS energy for each audio slice (121-d) |
| `load_one` | Loads the frames and audio features of one video |
| `ResNet18Features` | Encodes each frame with a frozen ResNet-18 (1280-d, or 1281-d if fine-tuned) |
| `extract_features` | Extracts the features of all videos and stores them in a resumable cache |
| `shard_files`, `load_cache` | Locate and load the cached features |
| `file_sha1` | Computes a file digest that links a feature cache to its backbone |
| `load_backbone_ckpt` | Loads and validates a fine-tuned backbone checkpoint |
| `check_backbone_leakage` | Verifies that no evaluation identity was used to train the backbone |

### Model

| Class or method | Purpose |
|---|---|
| `TemporalEncoder` | Transformer encoder for a sequence of frame or audio features |
| `CrossModalTranslator` | Predicts the features of one modality from the other |
| `AudioVisualDetector` | Complete model with encoders, translators, fusion layer and classification heads |
| `AudioVisualDetector.set_norm`, `AudioVisualDetector.normalise` | Store and apply the feature normalisation |
| `AudioVisualDetector.encode` | Encodes both modalities, including temporal differences of the video features |
| `AudioVisualDetector.forward_stage1` | Computes the masked translation and contrastive losses on real videos |
| `AudioVisualDetector.forward_stage2` | Computes the real/fake and auxiliary logits from inconsistency and fused features |

### Training and evaluation

| Function | Purpose |
|---|---|
| `take_windows` | Selects temporal windows from the cached features |
| `sampler_weights` | Computes sampling weights for category-balanced batches |
| `lr_lambda` | Defines the learning rate schedule with warm-up and cosine decay |
| `fit_norm`, `_mean_std` | Estimate the normalisation statistics on the training split |
| `train_stage1` | Performs self-supervised pre-training on real videos |
| `train_stage2` | Performs supervised training with weight averaging and early stopping |
| `predict` | Computes the fake probability averaged over all temporal windows |
| `main` | Runs extraction, training, threshold selection and test evaluation |

## 3. `finetune_backbone.py`

| Function or class | Purpose |
|---|---|
| `usable_samples` | Returns the decodable videos in the order required to reproduce the split |
| `spread_over_identities` | Selects videos evenly across identities |
| `pick_frames` | Selects uniformly spaced frame indices |
| `FrameBank` | Stores decoded frames on disk for efficient random access during training |
| `to_tensor`, `augment` | Convert frames to tensors and apply data augmentation |
| `FTNet` | ResNet-18 with trainable layer3 and layer4 and a two-class head |
| `frame_margins` | Computes the logit margin between fake and real for each frame |
| `video_report`, `fmt` | Compute and format the frame-level and video-level AUC |
| `imagenet_probe` | Evaluates a linear probe on frozen ImageNet features as a baseline |
| `main` | Builds the frame bank, trains the backbone and saves the best checkpoint |

## 4. `eval_utils.py`

| Function | Purpose |
|---|---|
| `parse_identity` | Extracts the identity of a video from its path |
| `make_grouped_splits` | Creates the test set and cross-validation folds without identity overlap |
| `metrics_from_preds` | Computes accuracy, macro and per-class metrics from binary predictions |
| `full_report` | Computes all metrics for the natural and class-balanced views |
| `format_report` | Formats the metrics as text |
| `candidate_thresholds` | Generates the thresholds considered during selection |
| `select_threshold` | Selects the decision threshold from validation predictions |
| `_counts`, `_safe` | Compute weighted confusion counts and guarded divisions |
