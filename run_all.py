import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

passed = []
failed = []


def run(script, *args):
    rel = Path(script).relative_to(ROOT)
    print(f"\n{'='*70}")
    print(f"  RUNNING: {rel}")
    print(f"{'='*70}")
    cmd = [PYTHON, str(script)] + list(args)
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode == 0:
        passed.append(str(rel))
        print(f"  PASSED: {rel}")
    else:
        failed.append(str(rel))
        print(f"  FAILED (exit {result.returncode}): {rel}")


# ── PHASE -1: Raw data preprocessing ─────────────────────────────────────────
# Converts raw RAVDESS + CREMA-D downloads → data/data/ (audio, frames, faces,
# alignment JSON, metadata CSVs, speaker-independent splits).
# Then encodes with Wav2Vec2 / ResNet18 → data/features/ (joblib caches).
# Both scripts skip silently if output already exists; pass --force to redo.
#
# Raw data must be placed at:
#   data/raw_data/ravdess/          (Video_Speech_Actors_01-24/ + Audio_Speech_Actors_01-24/)
#   data/raw_data/crema-d-mirror/   (VideoFlash/ + AudioWAV/)
#
# Extra dependency required:  pip install opencv-python
print("\n" + "█"*70)
print("  PHASE -1 — Raw data preprocessing (audio + frames + face crops)")
print("█"*70)

run(ROOT / "preprocess_data.py")

print("\n" + "█"*70)
print("  PHASE -1b — Feature extraction (Wav2Vec2, ResNet18, motion, combined)")
print("█"*70)

run(ROOT / "extract_features.py")

# ── PHASE 0: Data validation ─────────────────────────────────────────────────
print("\n" + "█"*70)
print("  PHASE 0 — Data validation (metadata + paths + model smoke-test)")
print("█"*70)

run(ROOT / "final_feature_extraction.py")

# ── PHASE 1: Experiment models — early exploration ────────────────────────────
print("\n" + "█"*70)
print("  PHASE 1 — Experiment models (early exploration)")
print("█"*70)

run(ROOT / "experiment_models/m9_zcr_rms_mfcc_multimodal.py")
run(ROOT / "experiment_models/m10_wavlm_b4_multimodal.py")

run(ROOT / "experiment_models2/audio_only_bilstm.py")
run(ROOT / "experiment_models2/visual_only_bigru.py")
run(ROOT / "experiment_models2/multimodal_simple_fusion.py")
run(ROOT / "experiment_models2/cross_attention_m4.py")
run(ROOT / "experiment_models2/patat.py")
run(ROOT / "experiment_models2/fusion_v5.py")
run(ROOT / "experiment_models2/mm_emotion_prediction_combined.py")
run(ROOT / "experiment_models2/mm_emotion_prediction_combined_v2.py")
run(ROOT / "experiment_models2/multimodal_emotion_intensity.py")
run(ROOT / "experiment_models2/latent_motion_flow_fusion.py")
run(ROOT / "experiment_models2/latent_motion_flow_fusion1.py")
run(ROOT / "experiment_models2/best_model.py")

run(ROOT / "experiment_models3/run_all.py")
run(ROOT / "experiment_models3/compare_results.py")

# ── PHASE 2: Final models — controlled ablation ───────────────────────────────
print("\n" + "█"*70)
print("  PHASE 2 — Final models (controlled ablation, M1–M6)")
print("█"*70)

run(ROOT / "capstone_final_models/01_early_concat_fusion/train.py")
run(ROOT / "capstone_final_models/02_cross_modal_attention/train.py")
run(ROOT / "capstone_final_models/03_regularized_attention/train.py")
run(ROOT / "capstone_final_models/04_patat_temporal_affect/train.py")
run(ROOT / "capstone_final_models/05_cross_attention/train.py")
run(ROOT / "capstone_final_models/06_fusion_final/train.py")

# ── PHASE 3: Experiment latent space ─────────────────────────────────────────
print("\n" + "█"*70)
print("  PHASE 3 — Experiment latent space (older pipeline)")
print("█"*70)

run(ROOT / "experiment_latent_space/run.py")
run(ROOT / "experiment_latent_space/latent_motion_flow_CrossAttention.py")
run(ROOT / "experiment_latent_space/defense/multi_emotion_analysis.py")
run(ROOT / "experiment_latent_space/defense/defense_plots.py")
run(ROOT / "experiment_latent_space/defense/latent_space_report.py")

# ── PHASE 4: Final latent space ───────────────────────────────────────────────
print("\n" + "█"*70)
print("  PHASE 4 — Final latent space (RQ1–RQ4)")
print("█"*70)

run(ROOT / "final_latent_space/run.py")
run(ROOT / "final_latent_space/defense/multi_emotion_analysis.py")
run(ROOT / "final_latent_space/defense/defense_plots.py")
run(ROOT / "final_latent_space/defense/latent_space_report.py")
run(ROOT / "final_latent_space/hypotheses/run_all.py")
run(ROOT / "final_latent_space/create_poster_visualizations.py")

# ── PHASE 5: Head generation experiments ─────────────────────────────────────
print("\n" + "█"*70)
print("  PHASE 5 — Head generation experiments")
print("█"*70)

run(ROOT / "experiment_head_generation/realistic_3d_head_generation/demo.py")
run(ROOT / "experiment_head_generation/gen_head_neck/generate.py")
run(ROOT / "experiment_head_generation/gen_head_neck/scripts/generate_all.py")
run(ROOT / "experiment_head_generation/gen_head_neck/scripts/generate_grid.py")
run(ROOT / "experiment_head_generation/gen_head_neck/scripts/generate_one.py")
run(ROOT / "experiment_head_generation/experiment_affect_driven_head/run_demo.py")
run(ROOT / "experiment_head_generation/emotion_demo/scripts/build_head_asset.py")

# ── PHASE 6: Final FLAME animation demo ──────────────────────────────────────
print("\n" + "█"*70)
print("  PHASE 6 — Final FLAME affect-driven animation")
print("█"*70)

run(ROOT / "affect_driven_head1/run_demo.py")

# ── PHASE 7: Visualizations ───────────────────────────────────────────────────
print("\n" + "█"*70)
print("  PHASE 7 — Paper figures and visualizations")
print("█"*70)

run(ROOT / "final_visualisations/scripts/create_01_raw_audio_waveform.py")
run(ROOT / "final_visualisations/scripts/create_02_raw_video_frames.py")
run(ROOT / "final_visualisations/scripts/create_03_audio_preprocessing.py")
run(ROOT / "final_visualisations/scripts/create_04_visual_preprocessing.py")
run(ROOT / "final_visualisations/scripts/gen_training_curves.py")
run(ROOT / "final_visualisations/scripts/gen_per_class_f1.py")
run(ROOT / "final_visualisations/scripts/create_07_model_results_analysis.py")
run(ROOT / "final_visualisations/scripts/regen_viz1_viz2.py")
run(ROOT / "final_visualisations/scripts/create_latent_space_visualizations.py")
run(ROOT / "final_visualisations/scripts/create_latent_transition.py")
run(ROOT / "final_visualisations/scripts/create_transition_3panel.py")
run(ROOT / "final_visualisations/scripts/regen_figC_viz6.py")
run(ROOT / "final_visualisations/scripts/latent_affect_transition_analysis.py")
run(ROOT / "final_visualisations/scripts/create_flame_poster.py")
run(ROOT / "final_visualisations/scripts/find_project_assets.py")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "█"*70)
print(f"  DONE — {len(passed)} passed, {len(failed)} failed")
print("█"*70)

if passed:
    print("\nPASSED:")
    for s in passed:
        print(f"  ✓  {s}")

if failed:
    print("\nFAILED:")
    for s in failed:
        print(f"  ✗  {s}")
