#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════════
# run_only_final.sh
# Audiovisual Emotion Recognition & Affect-Driven 3D Head Animation
# Anzhela Davityan | AUA 2026
#
# Execution order:
#   0. preprocess_data.py + extract_features.py  — raw data → data/data/ + data/features/
#      (skipped by default; only runs when --preprocess is passed)
#   1. final_feature_extraction.py     — validate data paths + model smoke-test
#   2. capstone_final_models/01–06     — train all 6 models (skipped without --full)
#   3. final_latent_space/run.py       — extract embeddings, cluster, analyze
#   4. final_visualisations/scripts/   — regenerate all paper figures
#
# Usage:
#   ./run_only_final.sh                     # steps 1, 3, 4  (uses existing checkpoints)
#   ./run_only_final.sh --preprocess        # step 0 only  (raw data → features)
#   ./run_only_final.sh --preprocess --full # step 0 + full retrain + steps 3, 4
#   ./run_only_final.sh --full              # steps 1, 2, 3, 4  (retrains all 6 models)
#   ./run_only_final.sh --step extract      # step 1 + embedding extraction only
#   ./run_only_final.sh --step analyze      # step 1 + clustering/projection only
#   ./run_only_final.sh --step defense      # step 1 + multi-emotion affect analysis only
#   ./run_only_final.sh --step figures      # step 1 + paper figures only
#   ./run_only_final.sh --demo              # + FLAME animation demo
#   ./run_only_final.sh --app               # + start web app
#   ./run_only_final.sh --dry-run           # step 1 + 8-sample smoke test
#
# For --preprocess, raw datasets must be placed at:
#   data/raw_data/ravdess/          (Video_Speech_Actors_01-24/ + Audio_Speech_Actors_01-24/)
#   data/raw_data/crema-d-mirror/   (VideoFlash/ + AudioWAV/)
# Extra dependency:  pip install opencv-python
# ══════════════════════════════════════════════════════════════════════════════

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
banner() { echo -e "\n${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"; echo -e "${GREEN}  $1${NC}"; echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"; }
warn()   { echo -e "${YELLOW}[WARN] $1${NC}"; }
err()    { echo -e "${RED}[ERROR] $1${NC}"; exit 1; }

STEP="eval"
DO_FULL=false
DO_DEMO=false
DO_APP=false
DO_DRY=false
DO_PREPROCESS=false

for arg in "$@"; do
  case $arg in
    --step)        shift ;;
    extract)       STEP="extract" ;;
    analyze)       STEP="analyze" ;;
    defense)       STEP="defense" ;;
    figures)       STEP="figures" ;;
    --full)        DO_FULL=true ;;
    --demo)        DO_DEMO=true ;;
    --app)         DO_APP=true ;;
    --dry-run)     DO_DRY=true ;;
    --preprocess)  DO_PREPROCESS=true ;;
    --step=*)      STEP="${arg#*=}" ;;
  esac
done

PYTHON="${PYTHON:-python3}"
$PYTHON --version >/dev/null 2>&1 || err "python3 not found. Set PYTHON= to your interpreter path."

banner "run_only_final | $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Project root : $SCRIPT_DIR"
echo "  Python       : $($PYTHON --version 2>&1)"
echo "  Mode         : ${DO_PREPROCESS:+PREPROCESS | }${DO_FULL:+FULL RETRAIN | }${DO_DRY:+DRY RUN | }step=$STEP"

CONFIG="$SCRIPT_DIR/final_latent_space/config.yaml"

# ── STEP 0: Raw data preprocessing (only with --preprocess) ──────────────────
# Converts raw RAVDESS + CREMA-D downloads into data/data/ (16 kHz audio,
# 25 fps frames, 224×224 face crops, alignment JSON, metadata CSVs, splits)
# then encodes with Wav2Vec2 / ResNet18 into data/features/ (joblib caches).
# Both scripts are idempotent — they skip samples that already exist.
if [ "$DO_PREPROCESS" = true ]; then
  banner "STEP 0a — Raw media preprocessing (preprocess_data.py)"
  echo "  RAVDESS  raw data expected at: $SCRIPT_DIR/data/raw_data/ravdess/"
  echo "  CREMA-D  raw data expected at: $SCRIPT_DIR/data/raw_data/crema-d-mirror/"
  echo "  Requires: ffmpeg (system)  +  pip install opencv-python"
  echo "  Estimated time: 1–3 hours depending on CPU / drive speed."
  $PYTHON "$SCRIPT_DIR/preprocess_data.py" \
    || err "preprocess_data.py failed. Check logs above."

  banner "STEP 0b — Neural feature extraction (extract_features.py)"
  echo "  Encodes audio with Wav2Vec2-base and frames with ResNet18."
  echo "  Estimated time: 30–90 minutes (GPU recommended)."
  $PYTHON "$SCRIPT_DIR/extract_features.py" \
    || err "extract_features.py failed. Check logs above."
else
  banner "STEP 0 — Preprocessing (skipped — using existing data/data/ and data/features/)"
  echo "  Pass --preprocess to convert raw datasets from scratch."
fi

# ── STEP 1: Data validation ───────────────────────────────────────────────────
banner "STEP 1 — Data validation (final_feature_extraction.py)"
$PYTHON "$SCRIPT_DIR/final_feature_extraction.py"

# ── STEP 2: Train capstone_final_models (only with --full) ───────────────────
if [ "$DO_FULL" = true ]; then
  banner "STEP 2 — Training all 6 capstone final models"
  echo "  This will take several hours. Each model trains for up to 80 epochs."

  for model_dir in \
    "$SCRIPT_DIR/capstone_final_models/01_early_concat_fusion" \
    "$SCRIPT_DIR/capstone_final_models/02_cross_modal_attention" \
    "$SCRIPT_DIR/capstone_final_models/03_regularized_attention" \
    "$SCRIPT_DIR/capstone_final_models/04_patat_temporal_affect" \
    "$SCRIPT_DIR/capstone_final_models/05_cross_attention" \
    "$SCRIPT_DIR/capstone_final_models/06_fusion_final"; do

    model_name="$(basename "$model_dir")"
    banner "  Training: $model_name"
    $PYTHON "$model_dir/train.py" || warn "Training failed for $model_name — continuing."
  done
else
  banner "STEP 2 — Capstone final models (skipped — using existing checkpoints)"
  echo "  Run with --full to retrain all 6 models from scratch."
fi

CKPT="$SCRIPT_DIR/capstone_final_models/06_fusion_final/checkpoints/best.pt"
[ -f "$CKPT" ] || err "Checkpoint not found: $CKPT\nRun with --full to retrain."
echo "  Checkpoint: $CKPT"

# ── STEP 3: Final latent space pipeline ──────────────────────────────────────
if [ "$STEP" = "eval" ] || [ "$STEP" = "extract" ]; then
  banner "STEP 3a — Embedding extraction (final_latent_space)"
  DRY_FLAG=""
  [ "$DO_DRY" = true ] && DRY_FLAG="--dry_run"
  $PYTHON -m final_latent_space.run --config "$CONFIG" --step extract $DRY_FLAG
fi

if [ "$STEP" = "eval" ] || [ "$STEP" = "analyze" ]; then
  banner "STEP 3b — Unsupervised analysis (PCA / t-SNE / UMAP / KMeans / GMM)"
  $PYTHON -m final_latent_space.run --config "$CONFIG" --step analyze
fi

if [ "$STEP" = "eval" ] || [ "$STEP" = "defense" ]; then
  banner "STEP 3c — Multi-emotion continuous affect analysis"
  $PYTHON -m final_latent_space.run --config "$CONFIG" --step defense
fi

# ── STEP 4: Paper figures ─────────────────────────────────────────────────────
if [ "$STEP" = "eval" ] || [ "$STEP" = "figures" ]; then
  banner "STEP 4 — Regenerating paper figures (final_visualisations)"
  FIGS="$SCRIPT_DIR/final_visualisations/scripts"

  $PYTHON "$FIGS/gen_training_curves.py"               && echo "  training_curves.png — done"
  $PYTHON "$FIGS/gen_per_class_f1.py"                  && echo "  per_class_f1.png — done"
  $PYTHON "$FIGS/create_07_model_results_analysis.py"  && echo "  model_comparison_bar.png — done"
  $PYTHON "$FIGS/regen_viz1_viz2.py"                   && echo "  t-SNE / UMAP figures — done"
  $PYTHON "$FIGS/regen_figC_viz6.py"                   && echo "  latent_transitions figure — done"

  echo ""
  echo "  Figures saved to: $SCRIPT_DIR/final_visualisations/figures/"
fi

# ── Optional: FLAME demo ──────────────────────────────────────────────────────
if [ "$DO_DEMO" = true ]; then
  banner "FLAME Affect-Driven Animation Demo"
  warn "Requires pyrender + EGL. Takes ~10–25 minutes."
  $PYTHON "$SCRIPT_DIR/affect_driven_head1/run_demo.py"
  echo "  Outputs: $SCRIPT_DIR/affect_driven_head1/outputs/"
fi

# ── Optional: Web app ─────────────────────────────────────────────────────────
if [ "$DO_APP" = true ]; then
  banner "Starting Web Demo App"
  BACKEND="$SCRIPT_DIR/app4/backend"
  FRONTEND="$SCRIPT_DIR/app4/frontend"

  echo "Starting backend on http://localhost:8002 ..."
  cd "$BACKEND"
  $PYTHON -m uvicorn main:app --host 0.0.0.0 --port 8002 --reload &
  BACKEND_PID=$!

  echo "Starting frontend on http://localhost:5174 ..."
  cd "$FRONTEND"
  npm run dev &
  FRONTEND_PID=$!

  trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; echo 'App stopped.'" EXIT
  echo ""
  echo "  Backend  → http://localhost:8002"
  echo "  Frontend → http://localhost:5174"
  echo ""
  echo "Press Ctrl+C to stop."
  wait
fi

# ── Done ──────────────────────────────────────────────────────────────────────
banner "COMPLETE"
echo "  Embeddings : $SCRIPT_DIR/final_latent_space/embeddings/outputs/"
echo "  Figures    : $SCRIPT_DIR/final_visualisations/figures/"
echo "  FLAME      : $SCRIPT_DIR/affect_driven_head1/outputs/"
echo ""
