import logging
import numpy as np
import trimesh
from pathlib import Path
from typing import List, Optional

_HERE     = Path(__file__).resolve().parent
_CAPSTONE = _HERE.parent
_APP2     = _CAPSTONE / "emotion_3d_head_generator" / "backend"
_FLAME_PKL = _APP2 / "flame_model" / "flame2023.pkl"

import importlib.util as _ilu
import pickle

_ec_spec = _ilu.spec_from_file_location(
    "_app2_emotion_condition",
    str(_APP2 / "app" / "services" / "emotion_condition.py"),
)
_ec = _ilu.module_from_spec(_ec_spec)
_ec_spec.loader.exec_module(_ec)
EMOTION_TARGETS = _ec.EMOTION_TARGETS


class _NumpyUnpickler(pickle.Unpickler):
    class _ChumArray:
        def __setstate__(self, d):
            self.r = np.array(d.get("r", d.get("x", [])), dtype=np.float64)

    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return self._ChumArray
        return super().find_class(module, name)


def _load_flame_model(path: Path) -> dict:
    with open(path, "rb") as fh:
        raw = _NumpyUnpickler(fh, encoding="latin-1").load()

    def _arr(x):
        if isinstance(x, np.ndarray):
            return x.astype(np.float64)
        if hasattr(x, "r"):
            return np.array(x.r, dtype=np.float64)
        if hasattr(x, "toarray"):
            return x.toarray().astype(np.float64)
        return np.array(x, dtype=np.float64)

    sd_full = _arr(raw["shapedirs"])
    n_dims  = sd_full.shape[2]
    if "exprdirs" in raw:
        shapedirs = sd_full
        exprdirs  = _arr(raw["exprdirs"])
    else:
        n_shape   = min(300, n_dims)
        n_expr    = n_dims - n_shape
        shapedirs = sd_full[:, :, :n_shape]
        exprdirs  = (sd_full[:, :, n_shape:]
                     if n_expr > 0
                     else np.zeros((sd_full.shape[0], 3, 100)))

    return {
        "v_template": _arr(raw["v_template"]),
        "shapedirs":  shapedirs,
        "exprdirs":   exprdirs,
        "f":          np.array(raw["f"], dtype=np.int32),
    }

log = logging.getLogger(__name__)

CREMA_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]

_EXPR_SCALE = 3.0

_FLAME: Optional[dict] = None
_ED:    Optional[np.ndarray] = None
_DIM_AMP: Optional[np.ndarray] = None


def _get_flame() -> dict:
    global _FLAME
    if _FLAME is None:
        log.info("Loading FLAME model from %s", _FLAME_PKL)
        _FLAME = _load_flame_model(_FLAME_PKL)
    return _FLAME


def _get_ed() -> np.ndarray:
    global _ED
    if _ED is None:
        flame = _get_flame()
        n = flame["v_template"].shape[0]
        _ED = flame["exprdirs"].reshape(n * 3, flame["exprdirs"].shape[2])
    return _ED


def _get_dim_amp() -> np.ndarray:
    global _DIM_AMP
    if _DIM_AMP is None:
        ed = _get_ed()
        ref_norm = float(np.linalg.norm(ed[:, 0]))
        amp = np.ones(14, dtype=np.float64)
        for i in range(14):
            cn = float(np.linalg.norm(ed[:, i]))
            if cn > 1e-8:
                amp[i] = ref_norm / cn
        _DIM_AMP = amp
    return _DIM_AMP


def au_to_flame_verts(
    au_vec: np.ndarray,
    global_scale: float = _EXPR_SCALE,
) -> np.ndarray:
    flame = _get_flame()
    ed    = _get_ed()
    amp   = _get_dim_amp()

    au = np.asarray(au_vec, dtype=np.float64)
    e14 = np.tanh(au[:14] / 1.8)

    expr = np.zeros(100, dtype=np.float64)
    expr[:14] = e14 * amp * global_scale

    n = flame["v_template"].shape[0]
    v_flat = flame["v_template"].reshape(-1) + ed @ expr
    verts = v_flat.reshape(n, 3)
    verts = verts - verts.mean(0)
    return verts


def blend_au(
    probs: np.ndarray,
    labels: List[str] = CREMA_LABELS,
) -> np.ndarray:
    if len(probs) != len(labels):
        raise ValueError(f"probs length {len(probs)} != labels length {len(labels)}")

    blended = np.zeros(14, dtype=np.float64)
    for i, label in enumerate(labels):
        w = float(probs[i])
        if w < 1e-4:
            continue
        au = np.asarray(EMOTION_TARGETS.get(label, EMOTION_TARGETS["neutral"]),
                        dtype=np.float64)
        blended += w * au
    return blended


def probs_to_flame_mesh(
    probs: np.ndarray,
    labels: List[str] = CREMA_LABELS,
    smooth: bool = True,
) -> trimesh.Trimesh:
    au = blend_au(probs, labels)
    verts = au_to_flame_verts(au)
    flame = _get_flame()
    faces = flame["f"].astype(np.int32)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    if smooth:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.18, nu=-0.20, iterations=2)
    return mesh


def dominant_label(probs: np.ndarray, labels: List[str] = CREMA_LABELS) -> str:
    return labels[int(np.argmax(probs))]


def blend_description(probs: np.ndarray, labels: List[str] = CREMA_LABELS) -> str:
    return "Blend: " + "  ".join(
        f"{l}={probs[i]:.2f}" for i, l in enumerate(labels) if probs[i] > 0.05
    )
