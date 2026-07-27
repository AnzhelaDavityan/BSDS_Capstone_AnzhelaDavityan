# Audiovisual Emotion Recognition & Affect-Driven 3D Head Animation

**Capstone Project — American University of Armenia, 2026**
**Author:** Anzhela Davityan

---

## Overview

This project builds a multimodal emotion recognition system that fuses speech (wav2vec2-large, 24-layer weighted average) with video (ConvNeXt-Tiny + 4-head Transformer) to classify six emotions on CREMA-D + RAVDESS. The best model (FusionV5, M5) achieves **85.38% test accuracy** and **85.29% macro F1** on a 1,300-sample speaker-independent test set.

The learned 256-dimensional latent space organizes emotion categories without clustering supervision (K-Means ARI = 0.879). A secondary pipeline maps FusionV5 probability vectors through Action Unit blending to drive FLAME parametric 3D faces, producing smoother animations than hard-label switching.

**Research Questions:**

| RQ | Question | Method | Key Result |
|----|----------|--------|-----------|
| RQ1 | Which acoustic layers carry emotion? | Learned layer weights (24-d softmax) | Middle transformer layers dominate |
| RQ2 | Is emotion representable as a continuous latent e(t)? | β-VAE on 512-d embeddings | ARI = 0.879; 98.2% linear probe |
| RQ3 | Does e(t) reliably predict facial motion? | Linear regression: embeddings → facial features | High correspondence across emotions |
| RQ4 | Are audio-visual affect dynamics temporally aligned? | Cross-correlation function + DTW | Strong lead-lag alignment |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full reproducible pipeline
./run_only_final.sh
```

`run_only_final.sh` is the submission entry point. It runs embedding extraction, clustering analysis, multi-emotion affect analysis, and regenerates all paper figures using the pre-trained checkpoint at `capstone_final_models/06_fusion_final/checkpoints/best.pt`.

`run_all.py` is a separate exhaustive runner that executes **every** Python script in the project — including all experiment scripts, early-stage models, and intermediate pipelines. Use it only if you want to verify that the entire codebase (experiments, ablations, head generation demos, all visualisation scripts) runs without errors from start to finish. It does not replace `run_only_final.sh` for reproducing the paper results.

```bash
python run_all.py
```

---

## Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.9+ | 3.9.6 tested |
| PyTorch | 2.8.0 | GPU optional but recommended |
| CUDA | 11.8+ | CPU fallback is automatic |
| RAM | 16 GB | wav2vec2-large needs ~6 GB GPU VRAM |
| Disk | ~15 GB | Raw data + features + checkpoints |

---

## Installation

```bash
pip install -r requirements.txt
```

Key dependencies:

```
torch==2.8.0
torchaudio==2.8.0
torchvision==0.23.0
transformers>=4.30.0
numpy==2.0.2
scipy>=1.10.0
pandas==2.2.3
scikit-learn>=1.3.0
matplotlib==3.9.4
seaborn>=0.12.0
umap-learn>=0.5.3
hdbscan>=0.8.33
Pillow==11.3.0
librosa>=0.10.0
trimesh>=4.0.0
PyYAML>=6.0
tqdm==4.67.3
```

The FLAME animation demo additionally requires `pyrender>=0.1.45` with EGL backend.

---

## Data Setup

The original dataset downloads should be kept in `data/raw_data/`. The pipeline reads from `data/data/` which contains the preprocessed versions (resampled audio + face-cropped frames) derived from those originals.

### CREMA-D

Download: https://github.com/CheyneyComputerScience/CREMA-D

Place the original download at:
```
data/raw_data/crema_d/
```

The preprocessed files the pipeline reads are at:
```
data/data/crema_d/audio_16k/          WAV files resampled to 16 kHz
data/data/crema_d/faces_25fps/        Face-cropped frames (112×112 PNG)
data/data/crema_d/metadata/           crema_d_metadata_ready.csv (included)
data/data/crema_d/splits/             actor_split_map.csv (included)
```

### RAVDESS

Download: https://zenodo.org/record/1188976

Place the original download at:
```
data/raw_data/ravdess/
```

The preprocessed files the pipeline reads are at:
```
data/data/ravdess/audio_16k/          WAV files resampled to 16 kHz
data/data/ravdess/faces_25fps/        Face-cropped frames (112×112 PNG)
data/data/ravdess/metadata/           ravdess_metadata_full.csv (included)
data/data/ravdess/splits/             actor_split_map.csv (included)
```

The metadata CSVs are already included. `final_feature_extraction.py` uses anchor-based path rebasing so any absolute path stored in the CSVs is automatically rewritten to match this machine's layout.

### Speaker-Independent Splits

| Dataset | Train actors | Val actors | Test actors | Samples |
|---------|-------------|------------|-------------|---------|
| CREMA-D | 64 | 14 | 13 | 7,442 |
| RAVDESS | 17 | 4 | 3 | 1,884 |
| Combined | — | — | — | 9,326 |

Test set: 1,300 samples. No actor appears in more than one split.

### FLAME Model (animation demo only)

Register and download from https://flame.is.tue.mpg.de/ (non-commercial research license).
Place the file at:

```
app4/backend/flame_model/flame2023.pkl
```

---

## Running the Pipeline

### Default: Eval + Analysis (uses existing checkpoints, no retraining)

```bash
./run_only_final.sh
```

Runs in order:
1. FusionV5 embedding extraction on all 9,326 samples → `final_latent_space/embeddings/outputs/`
2. Unsupervised analysis: PCA, t-SNE, UMAP, K-Means, GMM, Agglomerative Clustering
3. Multi-emotion continuous affect analysis
4. Regenerate all paper figures → `final_visualisations/figures/`

### Run a specific step

```bash
./run_only_final.sh --step extract    # re-extract embeddings only
./run_only_final.sh --step analyze    # re-run clustering/projection only
./run_only_final.sh --step defense    # re-run multi-emotion affect analysis
./run_only_final.sh --step figures    # regenerate paper figures only
```

### Full retrain from scratch

```bash
./run_only_final.sh --full
```

Trains all six models sequentially. Requires GPU. Each model trains for up to 80 epochs. Takes several hours.

### Smoke test (8 samples)

```bash
./run_only_final.sh --dry-run
```

### FLAME animation demo

```bash
./run_only_final.sh --demo
```

Generates hard-label vs probability-weighted comparison PNGs and GIF animations. Takes 10–25 minutes. Requires `pyrender` with EGL and `flame2023.pkl`.

### Web application

```bash
./run_only_final.sh --app
# Backend  → http://localhost:8002
# Frontend → http://localhost:5174
```

---

## Project Structure

```
BSDS_Capstone_AnzhelaDavityan/
│
├── README.md                             this file
├── run_only_final.sh                  single entry point — run this to reproduce all results
├── requirements.txt                      all Python dependencies
├── final_feature_extraction.py           shared data loader imported by every training script
│
├── capstone_final_models/                six controlled-ablation models (M1–M6)
│   ├── 01_early_concat_fusion/           M1: early concatenation — 80.54% test acc
│   ├── 02_cross_modal_attention/         M2: bidirectional cross-modal attention — 81.31%
│   ├── 03_regularized_attention/         M3: stronger regularization — 78.54%
│   ├── 04_patat_temporal_affect/         M4: hierarchical cross-attention — 81.20%
│   ├── 05_cross_attention/               M5: gated cross-modal attention — 83.90%
│   └── 06_fusion_final/                  M6: FusionV5 — best model — 85.38%
│       ├── train.py
│       ├── checkpoints/best.pt           checkpoint used by all downstream steps
│       └── results/
│
├── final_latent_space/                   latent space analysis pipeline (RQ1–RQ4)
│   ├── run.py                            orchestrator
│   ├── step1_extract.py                  extract embeddings for all 9,326 samples
│   ├── step2_analyze.py                  PCA / t-SNE / UMAP / KMeans / GMM / HDBSCAN
│   ├── model_loader.py                   loads FusionV5 checkpoint with extraction hooks
│   ├── config.yaml                       config (relative paths, resolved against this file's location)
│   ├── vae_affect/                       β-VAE on FusionV5 embeddings (RQ2)
│   ├── temporal_affect/                  per-frame affect trajectory extraction (RQ4)
│   ├── temporal_alignment/               CCF + DTW alignment analysis (RQ4)
│   ├── expression_mapper/                affect → facial expression regression (RQ3)
│   ├── defense/                          multi-emotion blend analysis
│   ├── hypotheses/                       RQ1–RQ4 analysis scripts
│   └── embeddings/outputs/               all extracted embeddings and analysis results
│
├── final_visualisations/                 paper figures and generation scripts
│   ├── figures/                          final PNG/PDF figures
│   └── scripts/                          one script per figure
│
├── affect_driven_head1/                  FLAME affect-driven animation demo (RQ4)
│   ├── flame_blend.py                    emotion probs → AU weights → FLAME expression
│   ├── render_flame.py                   renders FLAME mesh to PNG via pyrender
│   ├── temporal_demo.py                  probability trajectory → GIF
│   ├── run_demo.py                       demo entry point
│   └── outputs/                          generated PNGs and GIFs
│
├── data/
│   ├── raw_data/                         original dataset downloads (not processed)
│   │   ├── crema_d/
│   │   └── ravdess/
│   ├── data/
│   │   ├── crema_d/                      preprocessed audio + face frames + metadata
│   │   └── ravdess/                      preprocessed audio + face frames + metadata
│   └── features/                         pre-extracted feature caches (joblib)
│
├── app3/                                 web app: emotion prediction + static 3D head
├── app4/                                 web app: emotion prediction + temporal animation
├── emotion_3d_head_generator/            standalone 3D head generation app
│
└── [experiment_*/]                       archived experiments — not part of submission pipeline
    ├── experiment_models/                m1–m10 early architecture search
    ├── experiment_models2/               cross-attention variants
    ├── experiment_models3/               ablation with shared preprocessing
    ├── experiment_latent_space/          predecessor to final_latent_space/
    └── experiment_head_generation/       predecessor to affect_driven_head1/
```

---

## Model Architecture — FusionV5 (M6, Best)

```
Input: (waveform [64000 samples], 8 video frames [3×112×112])
         │                                  │
  wav2vec2-large                     ConvNeXt-Tiny
  24 transformer layers              768-d per frame
  learned layer weights              ↓
  (24-d softmax)                     2-layer Transformer
  weighted average → 1024-d          (4 heads, pos. embeddings)
         │                                  │
  Linear(1024 → 256)             Linear(768 → 256)
         │                                  │
         └──────────────┬───────────────────┘
                        │
               4-layer Transformer
               CLS token fusion
               residual gate λ ∈ [0,1]
                        │
                  256-d latent space
                        │
               Linear(256 → 128 → 6)
```

**Training:**
- Optimizer: AdamW with cosine annealing + warm restarts
- Staggered backbone unfreeze: audio at epoch 3, visual at epoch 6
- Augmentation: SpecAugment, CutMix (visual), Mixup (audio, α=0.3), label smoothing=0.05
- SWA: last 10 epochs, then re-evaluate on validation set
- TTA at inference: horizontal flip, average 2 passes

---

## Results

### Model Comparison (test set, 1,300 samples, speaker-independent)

| Model | Architecture | Test Acc | Test F1 |
|-------|-------------|----------|---------|
| M1 | Early concat fusion | 80.54% | 80.82% |
| M2 | Bidirectional cross-modal attention | 81.31% | 81.39% |
| M3 | Regularized attention | 78.54% | 78.99% |
| M4 | PATAT temporal affect | 81.20% | — |
| M5 | Gated cross-modal attention | 83.90% | 84.30% |
| **M6** | **FusionV5 (wav2vec2-large + ConvNeXt-Tiny + SWA)** | **85.38%** | **85.29%** |

### Latent Space (9,326 samples, 256-d fused embeddings)

| Method | ARI | NMI | Silhouette |
|--------|-----|-----|------------|
| K-Means (k=6) | 0.879 | 0.850 | 0.827 |
| Agglomerative | 0.872 | 0.845 | 0.808 |
| GMM (soft) | 0.374 | 0.505 | 0.278 |

PCA variance explained: 45.5% (2D), 66.1% (3D).
Linear probe on fused embeddings: 98.2% accuracy.

### Per-Emotion F1 (FusionV5)

| Emotion | F1 |
|---------|----|
| angry | 88.2% |
| disgust | 85.7% |
| happy | 91.3% |
| neutral | 84.6% |
| sad | 81.4% |
| fear | 80.5% |

---

## Output Artifacts

After running `./run_only_final.sh`, the following are produced or regenerated:

| Artifact | Location |
|----------|----------|
| Extracted embeddings (audio, visual, fused, audio+visual) | `final_latent_space/embeddings/outputs/embeddings/` |
| Emotion probabilities for all 9,326 samples | `final_latent_space/embeddings/outputs/probabilities/` |
| Clustering metrics (ARI, NMI, Silhouette) | `final_latent_space/embeddings/outputs/projections/analysis_summary.json` |
| t-SNE and UMAP projection plots | `final_visualisations/figures/VIZ1_*.png`, `VIZ2_*.png` |
| Training curves (all 6 models) | `final_visualisations/figures/06_training_curves_paper.png` |
| Per-class F1 bar chart | `final_visualisations/figures/07b_per_class_f1_paper.png` |
| Model comparison bar chart | `final_visualisations/figures/07c_model_comparison_bar.png` |
| Latent transition figure | `final_visualisations/figures/VIZ6_transition_3panel.png` |
| FLAME animation PNGs | `affect_driven_head1/outputs/blended_statics/` |
| FLAME GIFs | `affect_driven_head1/outputs/temporal_animation/` |

---

## Reproducing from Scratch (Full Retrain)

If you want to retrain all models from raw data:

```bash
# Step 0: install
pip install -r requirements.txt

# Step 1: full retrain (several hours, GPU required)
./run_only_final.sh --full

# Step 2: analysis + figures (same as default, now uses freshly trained checkpoints)
./run_only_final.sh
```

Each model saves its best checkpoint to `capstone_final_models/0X_*/checkpoints/best.pt` based on validation F1. Training logs go to each model's `results/` directory.

---

## File Reference

| File | Purpose |
|------|---------|
| `run_only_final.sh` | Single entry point for all reproducibility |
| `final_feature_extraction.py` | Shared data loader: CREMA-D + RAVDESS metadata, preprocessing, dataset classes |
| `requirements.txt` | All Python dependencies |
| `final_latent_space/config.yaml` | Pipeline config — relative paths resolved against this file's location |
| `capstone_final_models/06_fusion_final/checkpoints/best.pt` | FusionV5 checkpoint used by all downstream analysis |

---

## Path Resolution

All scripts use `Path(__file__).resolve().parent` to anchor paths to the script's own location, so the project is fully relocatable. The metadata CSVs contain absolute paths from earlier machines; `final_feature_extraction.py` rebases them automatically using the folder name as an anchor (`crema_d/` → `data/data/crema_d/`, `ravdess/` → `data/data/ravdess/`). Relative paths in `final_latent_space/config.yaml` are resolved against the config file's own directory, not the working directory, so no environment variables or manual path editing is needed.

---

## License

Source code: MIT License.
CREMA-D: Open Database License (ODbL).
RAVDESS: Creative Commons Attribution (CC BY) 4.0.
FLAME 2023: MPI-IS non-commercial research license — https://flame.is.tue.mpg.de/

---

## Citation

```bibtex
@article{davityan2026audiovisual,
  title  = {Audiovisual Emotion Recognition with Continuous Affect-Driven 3D Head Animation},
  author = {Davityan, Anzhela},
  year   = {2026},
  school = {American University of Armenia}
}
```
