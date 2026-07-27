import os
import logging
import numpy as np
import trimesh
import pyrender
from pathlib import Path
from typing import Optional, Tuple
from PIL import Image

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from affect_driven_head1.flame_blend import (
    probs_to_flame_mesh, blend_au, au_to_flame_verts,
    dominant_label, blend_description, CREMA_LABELS, EMOTION_TARGETS, _get_flame,
)

log = logging.getLogger(__name__)

_CAM_DIST = 0.55
_CAM_POSE = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,_CAM_DIST],[0,0,0,1]], dtype=np.float64)

_FILL_POSE = np.array([
    [0.866, 0, -0.5, -0.25],
    [0,     1,  0,    0.15],
    [0.5,   0,  0.866, 0.47],
    [0,     0,  0,    1   ],
], dtype=np.float64)

_BG_COLOR = [0.10, 0.10, 0.13, 1.0]


def _build_scene(mesh: trimesh.Trimesh, img_size: int) -> Tuple[pyrender.Scene, pyrender.OffscreenRenderer]:
    mesh_pr = pyrender.Mesh.from_trimesh(mesh, smooth=True)
    scene = pyrender.Scene(ambient_light=[0.45, 0.45, 0.45], bg_color=_BG_COLOR)
    scene.add(mesh_pr)
    cam = pyrender.PerspectiveCamera(yfov=np.pi / 4)
    scene.add(cam, pose=_CAM_POSE)
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=4.0), pose=_CAM_POSE)
    scene.add(pyrender.DirectionalLight(color=np.array([0.9, 0.92, 1.0]), intensity=2.0), pose=_FILL_POSE)
    renderer = pyrender.OffscreenRenderer(img_size, img_size)
    return scene, renderer


def render_mesh(
    mesh: trimesh.Trimesh,
    out_path: Path,
    img_size: int = 512,
) -> Path:
    scene, renderer = _build_scene(mesh, img_size)
    color, _ = renderer.render(scene)
    renderer.delete()
    Image.fromarray(color).save(str(out_path))
    log.info("Rendered → %s", out_path)
    return out_path


def render_probs(
    probs: np.ndarray,
    out_path: Path,
    labels=CREMA_LABELS,
    img_size: int = 512,
) -> Path:
    mesh = probs_to_flame_mesh(probs, labels)
    return render_mesh(mesh, out_path, img_size)


def render_comparison(
    probs: np.ndarray,
    out_path: Path,
    labels=CREMA_LABELS,
    img_size: int = 400,
) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    import tempfile

    dom = dominant_label(probs, labels)

    au_hard = np.asarray(EMOTION_TARGETS.get(dom, EMOTION_TARGETS["neutral"]), dtype=np.float64)
    verts_hard = au_to_flame_verts(au_hard)
    flame = _get_flame()
    faces = flame["f"].astype(np.int32)
    mesh_hard = trimesh.Trimesh(vertices=verts_hard, faces=faces, process=False)
    trimesh.smoothing.filter_taubin(mesh_hard, lamb=0.18, nu=-0.20, iterations=2)

    mesh_soft = probs_to_flame_mesh(probs, labels)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        hard_path = Path(tf.name)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        soft_path = Path(tf.name)

    render_mesh(mesh_hard, hard_path, img_size)
    render_mesh(mesh_soft, soft_path, img_size)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5))
    fig.patch.set_facecolor("#0D1117")

    img_h = mpimg.imread(str(hard_path))
    img_s = mpimg.imread(str(soft_path))

    axes[0].imshow(img_h); axes[0].axis("off")
    axes[0].set_title(f"Hard label: '{dom}'", color="white", fontsize=11, pad=6)

    dom_prob_str = f"{dom}={probs[int(np.argmax(probs))]:.2f} (others diluted)"
    axes[1].imshow(img_s); axes[1].axis("off")
    axes[1].set_title(f"Soft blend: {dom_prob_str}", color="white", fontsize=11, pad=6)

    prob_str = "  ".join(f"{l}={probs[i]:.2f}" for i, l in enumerate(labels))
    fig.suptitle(f"FLAME Head: Hard Label vs Soft Blend\n{prob_str}",
                 color="white", fontsize=11, fontweight="bold", y=1.02)
    plt.tight_layout(pad=0.5)
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor="#0D1117")
    plt.close()

    hard_path.unlink(missing_ok=True)
    soft_path.unlink(missing_ok=True)

    log.info("Comparison saved → %s", out_path)
    return out_path


def render_annotated(
    probs: np.ndarray,
    out_path: Path,
    frame_idx: int,
    n_frames: int,
    true_label: str,
    img_size: int = 384,
    labels=CREMA_LABELS,
) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    import tempfile

    EMOTION_COLORS = {
        "angry": "#E74C3C", "disgust": "#9B59B6", "fear": "#2980B9",
        "happy": "#F39C12", "neutral": "#27AE60", "sad": "#1ABC9C",
    }
    BG = "#0D1117"

    mesh = probs_to_flame_mesh(probs, labels)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        head_path = Path(tf.name)
    render_mesh(mesh, head_path, img_size)

    img = mpimg.imread(str(head_path))

    fig_w = img_size / 96
    fig_h = fig_w * 1.28
    fig, (ax_img, ax_bar) = plt.subplots(
        2, 1, figsize=(fig_w, fig_h),
        gridspec_kw={"height_ratios": [5, 1]},
    )
    fig.patch.set_facecolor(BG)

    ax_img.imshow(img)
    ax_img.axis("off")
    dom = labels[int(np.argmax(probs))]
    dom_color = EMOTION_COLORS.get(dom, "#ffffff")
    ax_img.set_title(
        f"Window {frame_idx+1}/{n_frames}   dominant: {dom}",
        color=dom_color, fontsize=8, pad=3, fontweight="bold",
    )

    colors = [EMOTION_COLORS[l] for l in labels]
    bars = ax_bar.barh(labels, probs, color=colors, height=0.65)
    ax_bar.set_xlim(0, 1)
    ax_bar.set_facecolor(BG)
    ax_bar.invert_yaxis()
    ax_bar.tick_params(colors="#AAAAAA", labelsize=7, left=False, bottom=False)
    ax_bar.set_xticks([0, 0.5, 1.0])
    ax_bar.set_xticklabels(["0", "0.5", "1"], fontsize=6, color="#666")
    for sp in ax_bar.spines.values():
        sp.set_visible(False)

    plt.tight_layout(pad=0.3)
    plt.savefig(str(out_path), dpi=96, bbox_inches="tight", facecolor=BG)
    plt.close()
    head_path.unlink(missing_ok=True)
    return out_path
