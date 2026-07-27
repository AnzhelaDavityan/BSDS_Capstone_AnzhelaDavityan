\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
   

import os
import sys
import logging
import numpy as np
import pandas as pd
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("affect_driven_head1")

_HERE     = Path(__file__).resolve().parent
_CAPSTONE = _HERE.parent
_ELS      = _CAPSTONE / "experiment_latent_space"
_OUT      = _HERE / "outputs"

sys.path.insert(0, str(_CAPSTONE))

from affect_driven_head1.flame_blend import CREMA_LABELS
from affect_driven_head1.render_flame import render_comparison
from affect_driven_head1.temporal_demo import run_temporal_demo

EMOTION_LABELS = CREMA_LABELS


def load_test_data():
    probs = np.load(_ELS / "embeddings/outputs/probabilities/emotion_probabilities.npy")
    meta  = pd.read_csv(_ELS / "embeddings/outputs/embeddings/metadata.csv")
    me    = pd.read_csv(_ELS / "defense/outputs/multi_emotion_predictions.csv")
    test  = meta[meta["split"] == "test"].copy()
    test  = test.merge(
        me[["sample_id", "dominant_emotion", "dominant_prob",
            "secondary_emotion", "secondary_prob", "norm_entropy"]],
        on="sample_id", how="left",
    )
    return probs, meta, test


def pick_samples_per_emotion(test_df, probs, meta):
    samples = {}
    for emo in EMOTION_LABELS:
        subset = test_df[test_df["true_label"] == emo]
        if len(subset) == 0:
            continue
        pure_row    = subset.loc[subset["dominant_prob"].idxmax()]
        blended_row = subset.loc[subset["norm_entropy"].idxmax()]
        samples[emo] = {
            "pure":    pure_row["sample_id"],
            "blended": blended_row["sample_id"],
        }
    return samples


def get_probs_for_sample(sample_id, probs, meta):
    idx = meta[meta["sample_id"] == sample_id].index
    if len(idx) == 0:
        raise ValueError(f"sample_id not found: {sample_id}")
    return probs[idx[0]]


def run_part_a(probs_arr, meta, test_df):
    log.info("=" * 60)
    log.info("PART A — FLAME static expressions (hard label vs soft blend)")
    log.info("=" * 60)

    out_dir = _OUT / "blended_statics"
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = pick_samples_per_emotion(test_df, probs_arr, meta)
    results = []

    for emo, s in samples.items():
        for kind, sid in s.items():
            p = get_probs_for_sample(sid, probs_arr, meta)
            dom   = EMOTION_LABELS[int(p.argmax())]
            sec   = EMOTION_LABELS[int(np.argsort(p)[-2])]
            blend_str = f"{dom}({p.max():.2f}) + {sec}({np.sort(p)[-2]:.2f})"

            log.info("  [%s | %s] %s → %s", emo, kind, sid, blend_str)

            cmp_path = out_dir / f"{emo}_{kind}_{sid}_comparison.png"
            try:
                render_comparison(p, cmp_path)
                status = "ok"
            except Exception as e:
                log.warning("    Render failed: %s", e)
                status = f"failed: {e}"

            results.append({
                "emotion": emo, "kind": kind, "sample_id": sid,
                "blend": blend_str, "output": str(cmp_path), "status": status,
            })

    log.info("Part A complete. %d renders saved.", sum(1 for r in results if r["status"] == "ok"))
    return results


def run_part_b():
    log.info("=" * 60)
    log.info("PART B — FLAME temporal animation (e(t) trajectory → GIF)")
    log.info("=" * 60)

    traj_dir = _ELS / "temporal_affect" / "affect_trajectories" / "test"
    all_trajs = list(traj_dir.glob("*.npy"))
    if not all_trajs:
        log.error("No trajectory files found.")
        return []

    label_map = {"ANG": "angry", "DIS": "disgust", "FEA": "fear",
                 "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
    emo_to_sample = {}
    for p in all_trajs:
        sid = p.stem
        parts = sid.split("_")
        if len(parts) >= 3 and parts[2] in label_map:
            emo = label_map[parts[2]]
            if emo not in emo_to_sample:
                emo_to_sample[emo] = sid

    target_emotions = ["happy", "angry", "sad"]
    selected = [(emo, emo_to_sample[emo]) for emo in target_emotions if emo in emo_to_sample]
    for emo, sid in emo_to_sample.items():
        if len(selected) >= 3:
            break
        if emo not in [x[0] for x in selected]:
            selected.append((emo, sid))

    results = []
    for emo, sid in selected:
        log.info("  Animating: %s  (expected: %s)", sid, emo)
        try:
            r = run_temporal_demo(
                sample_id=sid, split="test",
                smooth_sigma=3.0, fps=8, img_size=256, max_frames=32,
            )
            r["emotion"] = emo
            r["status"]  = "ok"
            results.append(r)
            log.info("    GIF: %s", r["gif_path"])
            log.info("    Mean entropy: %.3f", r["mean_entropy_norm"])
        except Exception as e:
            log.warning("    Failed for %s: %s", sid, e)
            results.append({"sample_id": sid, "emotion": emo, "status": f"failed: {e}"})

    log.info("Part B complete. %d animations saved.",
             sum(1 for r in results if r.get("status") == "ok"))
    return results


def write_report(part_a_results, part_b_results):
    report_dir = _OUT / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / "rq4_flame_report.md"

    ok_a = [r for r in part_a_results if r.get("status") == "ok"]
    ok_b = [r for r in part_b_results if r.get("status") == "ok"]

    lines = [
        "# RQ4 — FLAME Talking-Head Driven by Continuous Affect State e(t)",
        "> Capstone: Neural Modeling of Continuous Affective States",
        "> Student: Anzhela Davityan",
        "> Head model: FLAME 2023 (app2/backend/flame_model/flame2023.pkl)",
        "",
        "---",
        "",
        "## What this experiment demonstrates",
        "",
        "This folder extends experiment_affect_driven_head by replacing the",
        "canonical mesh renderer with the FLAME 2023 parametric face model",
        "from app2. The pipeline is otherwise identical:",
        "",
        "```",
        "Audio+Video → CrossAttentionM4 → e(t) ∈ ℝ²⁵⁶ → 6-dim softmax",
        "                                                        ↓",
        "                                   Blend 14-dim AU vectors by probability",
        "                                                        ↓",
        "                                   FLAME expression coefficients (100-dim)",
        "                                                        ↓",
        "                                   5023-vertex FLAME mesh → pyrender PNG",
        "```",
        "",
        "**Key improvement over experiment_affect_driven_head:**",
        "Uses the real FLAME 3D morphable model (same as used in app2's web demo)",
        "instead of the MediaPipe canonical face blendshapes.",
        "Expressions are driven by probability-weighted Action Unit vectors,",
        "giving anatomically grounded facial motion.",
        "",
        "---",
        "",
        "## Blending math",
        "",
        "For a 6-dim softmax vector p = [p_angry, p_disgust, p_fear, p_happy, p_neutral, p_sad]:",
        "",
        "```",
        "blended_au  = Σ_i  p_i × EMOTION_TARGETS[label_i]      # (14,) AU blend",
        "e14_tanh    = tanh(blended_au / 1.8)                    # smooth compression",
        "expr_coeffs = e14_tanh × dim_amplify × 3.0              # (100,) FLAME coeffs",
        "verts       = v_template + exprdirs @ expr_coeffs        # (5023, 3) mesh",
        "```",
        "",
        "Expression scale 3.0 was chosen empirically for clear but non-distorted",
        "facial expressions across all 6 emotion classes.",
        "",
        "---",
        "",
        "## Part A — Static blended expressions",
        "",
        f"Rendered {len(ok_a)} comparison PNGs (hard label vs soft blend).",
        "",
        "| Emotion | Kind | Sample | Blend |",
        "|---------|------|--------|-------|",
    ]
    for r in ok_a[:12]:
        lines.append(f"| {r['emotion']} | {r['kind']} | `{r['sample_id']}` | {r['blend']} |")

    lines += [
        "",
        "---",
        "",
        "## Part B — Temporal animation",
        "",
        f"Animated {len(ok_b)} samples using FLAME heads driven frame-by-frame by e(t).",
        "",
        "| Sample | True label | Frames | Mean entropy | Dominant sequence |",
        "|--------|------------|--------|--------------|-------------------|",
    ]
    for r in ok_b:
        dom_seq = r.get("dominant_sequence", [])
        seq_summary = " → ".join(dict.fromkeys(dom_seq[:5])) if dom_seq else "n/a"
        lines.append(
            f"| `{r['sample_id']}` | {r['true_label']} | {r['n_frames']} "
            f"| {r['mean_entropy_norm']:.3f} | {seq_summary} |"
        )

    lines += [
        "",
        "---",
        "",
        "## Outputs",
        "",
        "```",
        "outputs/",
        "├── blended_statics/      # Comparison PNGs (hard label vs FLAME blend)",
        "├── temporal_animation/   # Per-sample GIFs + contact strips",
        "│   └── {sample_id}/      # Individual frame PNGs",
        "└── report/",
        "    └── rq4_flame_report.md",
        "```",
        "",
        "---",
        "*Generated by affect_driven_head1/run_demo.py*",
    ]

    path.write_text("\n".join(lines))
    log.info("Report saved → %s", path)
    return path


def main():
    log.info("affect_driven_head1 — RQ4 Demo (FLAME model)")
    log.info("Capstone root: %s", _CAPSTONE)

    probs_arr, meta, test_df = load_test_data()
    log.info("Loaded %d test samples | probs shape: %s", len(test_df), probs_arr.shape)

    part_a = run_part_a(probs_arr, meta, test_df)
    part_b = run_part_b()
    report_path = write_report(part_a, part_b)

    log.info("=" * 60)
    log.info("DEMO COMPLETE")
    log.info("  Part A (static blends): %d renders",
             sum(1 for r in part_a if r.get("status") == "ok"))
    log.info("  Part B (animations):    %d GIFs",
             sum(1 for r in part_b if r.get("status") == "ok"))
    log.info("  Report: %s", report_path)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
