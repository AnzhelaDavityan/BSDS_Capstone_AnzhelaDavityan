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
import torch
import torch.nn as nn
from pathlib import Path
from typing import List, Optional

_HERE     = Path(__file__).resolve().parent
_CAPSTONE = _HERE.parent
_TRAJ_DIR = _CAPSTONE / "experiment_latent_space" / "temporal_affect" / "affect_trajectories"
_CKPT     = _CAPSTONE / "experiment_latent_space" / "temporal_affect" / "best_temporal_affect_model.pth"
_OUT_DIR  = _HERE / "outputs" / "temporal_animation"
_OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(_CAPSTONE))

from affect_driven_head1.flame_blend import CREMA_LABELS

log = logging.getLogger(__name__)


class _ClassifierHead(nn.Module):
                                                                                      
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.0), nn.Linear(64, 6),
        )

    def forward(self, x):
        return self.net(x)


def _load_classifier_head(ckpt_path: Path) -> _ClassifierHead:
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    head = _ClassifierHead()
    head.load_state_dict({
        "net.0.weight": state["classifier.0.weight"],
        "net.0.bias":   state["classifier.0.bias"],
        "net.3.weight": state["classifier.3.weight"],
        "net.3.bias":   state["classifier.3.bias"],
    })
    head.eval()
    return head


def trajectory_to_probs(
    trajectory: np.ndarray,
    classifier: _ClassifierHead,
    smooth_sigma: float = 3.0,
) -> np.ndarray:
                                                                               
    from scipy.ndimage import gaussian_filter1d

    with torch.no_grad():
        x = torch.from_numpy(trajectory.astype(np.float32))
        probs = torch.softmax(classifier(x), dim=-1).numpy()

    if smooth_sigma > 0:
        probs = gaussian_filter1d(probs, sigma=smooth_sigma, axis=0)
        probs = probs / probs.sum(axis=1, keepdims=True)

    return probs.astype(np.float32)


def frames_to_gif(frame_paths: List[Path], gif_path: Path, fps: int = 8) -> Path:
    from PIL import Image
    duration_ms = int(1000 / fps)
    frames = [Image.open(str(p)).convert("RGBA") for p in frame_paths]
    frames[0].save(
        str(gif_path), save_all=True, append_images=frames[1:],
        duration=duration_ms, loop=0, optimize=False,
    )
    log.info("GIF saved → %s  (%d frames @ %d fps)", gif_path, len(frames), fps)
    return gif_path


def frames_to_strip(
    frame_paths: List[Path],
    strip_path: Path,
    n_thumbs: int = 8,
    true_label: str = "",
    probs_sequence: Optional[np.ndarray] = None,
) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg

    n = min(n_thumbs, len(frame_paths))
    indices = np.linspace(0, len(frame_paths) - 1, n, dtype=int)
    fig, axes = plt.subplots(1, n, figsize=(n * 2.5, 3))
    fig.patch.set_facecolor("#0D1117")
    if n == 1:
        axes = [axes]

    for ax, idx in zip(axes, indices):
        ax.imshow(mpimg.imread(str(frame_paths[idx])))
        ax.axis("off")
        t = idx / max(len(frame_paths) - 1, 1)
        ax.set_title(f"t={t:.2f}", color="#AAAAAA", fontsize=8)

    dominant = CREMA_LABELS[int(probs_sequence.mean(0).argmax())] if probs_sequence is not None else "?"
    fig.suptitle(
        f"FLAME temporal affect → talking-head animation  (FLAME 3D model)\n"
        f"True label: {true_label}  |  Dominant affect: {dominant}",
        color="white", fontsize=10, fontweight="bold",
    )
    plt.tight_layout(pad=0.3)
    plt.savefig(str(strip_path), dpi=150, bbox_inches="tight", facecolor="#0D1117")
    plt.close()
    log.info("Strip saved → %s", strip_path)
    return strip_path


def run_temporal_demo(
    sample_id: str,
    split: str = "test",
    smooth_sigma: float = 3.0,
    fps: int = 8,
    img_size: int = 256,
    max_frames: int = 40,
) -> dict:
                                                                                
    from affect_driven_head1.render_flame import render_annotated

    traj_path = _TRAJ_DIR / split / f"{sample_id}.npy"
    if not traj_path.exists():
        raise FileNotFoundError(f"Trajectory not found: {traj_path}")

    label_map = {"ANG": "angry", "DIS": "disgust", "FEA": "fear",
                 "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
    parts = sample_id.split("_")
    true_label = label_map.get(parts[2] if len(parts) >= 3 else "", "unknown")
    log.info("Sample: %s  |  True label: %s", sample_id, true_label)

    trajectory = np.load(str(traj_path))             
    log.info("Trajectory shape: %s", trajectory.shape)

    classifier = _load_classifier_head(_CKPT)
    probs_seq = trajectory_to_probs(trajectory, classifier, smooth_sigma)          
    log.info("Per-frame probs: %s", probs_seq.shape)

                                            
    if len(probs_seq) > max_frames:
        indices = np.linspace(0, len(probs_seq) - 1, max_frames, dtype=int)
        probs_seq = probs_seq[indices]
    n_frames = len(probs_seq)

    sample_dir = _OUT_DIR / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = []
    for fi, probs in enumerate(probs_seq):
        fp = sample_dir / f"frame_{fi:04d}.png"
        render_annotated(probs, fp, fi, n_frames, true_label, img_size)
        frame_paths.append(fp)
        if (fi + 1) % 8 == 0:
            log.info("  Rendered %d/%d frames", fi + 1, n_frames)

    gif_path   = _OUT_DIR / f"{sample_id}_animation.gif"
    strip_path = _OUT_DIR / f"{sample_id}_strip.png"
    frames_to_gif(frame_paths, gif_path, fps=fps)
    frames_to_strip(frame_paths, strip_path, n_thumbs=8,
                    true_label=true_label, probs_sequence=probs_seq)

    prob_std   = probs_seq.std(axis=0)
    mean_entropy     = -(probs_seq * np.log(probs_seq + 1e-9)).sum(axis=1).mean()
    mean_entropy_norm = mean_entropy / np.log(6)

    result = {
        "sample_id":         sample_id,
        "true_label":        true_label,
        "n_frames":          n_frames,
        "gif_path":          str(gif_path),
        "strip_path":        str(strip_path),
        "mean_entropy_norm": float(mean_entropy_norm),
        "per_class_std":     {l: float(prob_std[i]) for i, l in enumerate(CREMA_LABELS)},
        "dominant_sequence": [CREMA_LABELS[i] for i in probs_seq.argmax(axis=1)],
    }
    log.info("Done. Mean entropy: %.3f  |  GIF: %s", mean_entropy_norm, gif_path)
    return result
