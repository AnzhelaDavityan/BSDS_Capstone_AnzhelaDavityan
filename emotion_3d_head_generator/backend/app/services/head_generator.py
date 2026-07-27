from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import pickle
import uuid
import logging

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from app.core.config import MESH_OUTPUT_DIR

log = logging.getLogger("app2.head_generator")

FLAME_MODEL_PATH = Path(__file__).parent.parent.parent / "flame_model" / "flame2023.pkl"


def _ensure_output_dir() -> None:
    Path(MESH_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


def _cleanup(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    try:
        mesh.merge_vertices()
        mesh.remove_degenerate_faces()
        mesh.remove_duplicate_faces()
        mesh.remove_unreferenced_vertices()
        try:
            trimesh.repair.fix_inversion(mesh)
            trimesh.repair.fix_winding(mesh)
            trimesh.repair.fix_normals(mesh)
        except Exception:
            mesh.fix_normals()
        try:
            trimesh.repair.fill_holes(mesh)
        except Exception:
            pass
    except Exception:
        pass
    return mesh


def _validate(mesh: trimesh.Trimesh) -> None:
    if mesh is None or mesh.is_empty:
        raise RuntimeError("Mesh is empty")
    if len(mesh.vertices) < 500 or len(mesh.faces) < 500:
        raise RuntimeError(f"Mesh too small: {len(mesh.vertices)}v {len(mesh.faces)}f")
    ext = mesh.bounds[1] - mesh.bounds[0]
    if np.any(ext <= 1e-6):
        raise RuntimeError(f"Degenerate extents: {ext}")
    if np.max(ext) / max(float(np.min(ext)), 1e-8) > 20:
        raise RuntimeError("Extreme aspect ratio")


def _normalize_scale(v: np.ndarray) -> np.ndarray:
    v = v.copy().astype(np.float64)
    v -= v.mean(axis=0)
    ext = np.max(np.abs(v))
    if ext > 1e-8:
        v /= ext
    return v


def _apply_micro_asymmetry(verts: np.ndarray, amount: float = 0.0025) -> np.ndarray:
    v = verts.copy().astype(np.float64)
    left = v[:, 0] < 0.0
    right = v[:, 0] > 0.0

    v[left, 1] += amount * 0.45
    v[right, 1] -= amount * 0.35
    v[left, 2] += amount * 0.90
    v[right, 2] -= amount * 0.60

    return v


class HeadGeneratorProvider(ABC):
    @abstractmethod
    def generate(self, expression_vector: np.ndarray, gender: str, prompt: str) -> str:
        ...


class _NumpyUnpickler(pickle.Unpickler):
    class _ChumArray:
        def __init__(self):
            self.r = None

        def __setstate__(self, d):
            self.r = np.array(d.get("r", d.get("x", [])), dtype=np.float64)

    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return self._ChumArray
        return super().find_class(module, name)


def _load_flame_model(path: Path) -> dict:
    log.info("Loading FLAME model from %s ...", path)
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
    n_dims = sd_full.shape[2]

    if "exprdirs" in raw:
        shapedirs = sd_full
        exprdirs = _arr(raw["exprdirs"])
    else:
        n_shape = min(300, n_dims)
        n_expr = n_dims - n_shape
        shapedirs = sd_full[:, :, :n_shape]
        exprdirs = sd_full[:, :, n_shape:] if n_expr > 0 else np.zeros((sd_full.shape[0], 3, 100))

    model = {
        "v_template": _arr(raw["v_template"]),
        "shapedirs": shapedirs,
        "exprdirs": exprdirs,
        "f": np.array(raw["f"], dtype=np.int32),
    }

    log.info(
        "FLAME loaded — template: %s faces: %s shapedirs: %s exprdirs: %s",
        model["v_template"].shape,
        model["f"].shape,
        model["shapedirs"].shape,
        model["exprdirs"].shape,
    )
    return model


# Each AU row maps directly to the FLAME expression dims that produce that effect.
# Weights are calibrated against measured basis vector magnitudes (~0.005-0.09 per dim).
# Row → FLAME dim(s) → effect (from empirical displacement measurement):
#  0 → dim 0: smile + cheek raise + slight eye squint
#  1 → dim 1: strongest smile + cheek raise + slight eye squint
#  2 → dim 2: asymmetric helper
#  3 → dim 3: jaw open + mouth corner down
#  4 → dim 4: eye WIDE OPEN + brow raise (fear primary)
#  5 → dim 5: eye SQUINT + brow down + frown (angry/disgust primary)
#  6 → dim 6: eye squint secondary
#  7 → dim 7: smile secondary
#  8 → dim 8: eye open + brow raise secondary
#  9 → dim 9: mouth corner DOWN (sad primary)
# 10 → dim 10: mild lip
# 11 → dim 11: brow raise + eye open + frown corners (sad oblique brow)
# 12 → dim 12: eye open helper
# 13 → dim 13: upper lid helper
_AU_TO_FLAME_EXPR = np.zeros((14, 100), dtype=np.float64)

# AU 0 = FLAME dim 0 (smile dominant)
_AU_TO_FLAME_EXPR[0,  0]  = 1.0

# AU 1 = FLAME dim 1 (strongest smile)
_AU_TO_FLAME_EXPR[1,  1]  = 1.0

# AU 2 = FLAME dim 2 (asymmetric)
_AU_TO_FLAME_EXPR[2,  2]  = 1.0

# AU 3 = FLAME dim 3 (jaw open + frown)
_AU_TO_FLAME_EXPR[3,  3]  = 1.0

# AU 4 = FLAME dim 4 (eye WIDE OPEN + brow raise — fear key dim)
_AU_TO_FLAME_EXPR[4,  4]  = 1.0

# AU 5 = FLAME dim 5 (eye SQUINT + brow down — angry/disgust key dim)
_AU_TO_FLAME_EXPR[5,  5]  = 1.0

# AU 6 = FLAME dim 6 (eye squint secondary)
_AU_TO_FLAME_EXPR[6,  6]  = 1.0

# AU 7 = FLAME dim 7 (smile secondary)
_AU_TO_FLAME_EXPR[7,  7]  = 1.0

# AU 8 = FLAME dim 8 (eye open + brow raise)
_AU_TO_FLAME_EXPR[8,  8]  = 1.0

# AU 9 = FLAME dim 9 (mouth corner down — sad key dim)
_AU_TO_FLAME_EXPR[9,  9]  = 1.0

# AU 10 = FLAME dim 10
_AU_TO_FLAME_EXPR[10, 10] = 1.0

# AU 11 = FLAME dim 11 (brow raise + frown corners — sad brow)
_AU_TO_FLAME_EXPR[11, 11] = 1.0

# AU 12 = FLAME dim 12 (eye open helper)
_AU_TO_FLAME_EXPR[12, 12] = 1.0

# AU 13 = FLAME dim 13
_AU_TO_FLAME_EXPR[13, 13] = 1.0

# Per-dim amplification: normalize so each FLAME dim produces ~equal displacement.
# Basis norms decrease with dim index (dim 0=0.087, dim 13=0.013), so higher dims
# need proportionally larger coefficients to produce visible deformation.
# Target: each AU at full activation (tanh→1) produces ~0.15 units max displacement.
def _build_dim_amplify() -> np.ndarray:
    # Make each FLAME dim produce the same max displacement at coeff=1.
    # Use dim 0 (strongest) as reference — all others scale up to match it.
    try:
        m = _load_flame_model(FLAME_MODEL_PATH)
        n = m["exprdirs"].shape[0]
        ed = m["exprdirs"].reshape(n * 3, m["exprdirs"].shape[2])
        ref_norm = float(np.linalg.norm(ed[:, 0]))  # strongest dim as reference
        amp = np.ones(14, dtype=np.float64)
        for i in range(14):
            col_norm = float(np.linalg.norm(ed[:, i]))
            if col_norm > 1e-8:
                amp[i] = ref_norm / col_norm  # scale weaker dims up to match dim 0
        return amp
    except Exception:
        return np.ones(14, dtype=np.float64)

_DIM_AMPLIFY: np.ndarray | None = None


def _expression_vec_to_flame(emotion_vec: np.ndarray) -> np.ndarray:
    global _DIM_AMPLIFY
    if _DIM_AMPLIFY is None:
        _DIM_AMPLIFY = _build_dim_amplify()

    e = np.asarray(emotion_vec, dtype=np.float64).reshape(-1)
    e14 = np.zeros(14, dtype=np.float64)
    e14[:min(14, len(e))] = e[:14]

    # tanh compresses large values smoothly, avoids mesh explosion
    e14_tanh = np.tanh(e14 / 1.8)

    # Apply per-dim amplification so all dims produce comparable displacement,
    # plus a global scale to reach visually meaningful deformation amplitude.
    _GLOBAL_SCALE = 60.0

    flame_expr = np.zeros(100, dtype=np.float64)
    for au_row in range(14):
        if abs(e14_tanh[au_row]) < 1e-8:
            continue
        for col_idx in range(100):
            if _AU_TO_FLAME_EXPR[au_row, col_idx] != 0.0:
                flame_expr[col_idx] += (
                    _AU_TO_FLAME_EXPR[au_row, col_idx]
                    * e14_tanh[au_row]
                    * _DIM_AMPLIFY[col_idx]
                    * _GLOBAL_SCALE
                )

    return flame_expr


_GENDER_SHAPE_BIAS = {
    "man": np.array([1.8, 0.4, -0.3, 0.2, 0.1] + [0.0] * 295, dtype=np.float64),
    "woman": np.array([-1.6, -0.3, 0.2, -0.1, 0.0] + [0.0] * 295, dtype=np.float64),
}


class FLAMEHeadProvider(HeadGeneratorProvider):
    _model: dict | None = None

    @classmethod
    def is_available(cls) -> bool:
        return FLAME_MODEL_PATH.exists()

    @classmethod
    def _load(cls) -> dict:
        if cls._model is None:
            cls._model = _load_flame_model(FLAME_MODEL_PATH)
        return cls._model

    def generate(self, expression_vector: np.ndarray, gender: str, prompt: str) -> str:
        _ensure_output_dir()
        log.info("=== FLAMEHeadProvider.generate | gender=%s ===", gender)

        model = self._load()
        v_template = model["v_template"]
        shapedirs = model["shapedirs"]
        exprdirs = model["exprdirs"]
        faces = model["f"]

        log.info("Computing shape coefficients (gender=%s)...", gender)
        shape_coeffs = _GENDER_SHAPE_BIAS.get(gender, np.zeros(300))

        log.info("Mapping emotion vector → FLAME expression coefficients...")
        expr_coeffs = _expression_vec_to_flame(expression_vector)

        log.info("Synthesising vertex positions...")
        n = v_template.shape[0]
        sd = shapedirs.reshape(n * 3, shapedirs.shape[2])
        ed = exprdirs.reshape(n * 3, exprdirs.shape[2])

        v_flat = v_template.reshape(-1)
        v_flat = v_flat + sd @ shape_coeffs + ed @ expr_coeffs
        verts = v_flat.reshape(n, 3)

        verts = _apply_micro_asymmetry(verts, amount=0.0025)

        log.info("FLAME verts: %s faces: %s", verts.shape, faces.shape)

        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

        log.info("Cleaning up mesh...")
        mesh = _cleanup(mesh)
        trimesh.smoothing.filter_taubin(mesh, lamb=0.18, nu=-0.20, iterations=2)
        mesh = _cleanup(mesh)

        log.info("Normalising scale...")
        mesh.vertices = _normalize_scale(mesh.vertices)

        _validate(mesh)
        log.info("Mesh validated: %d verts, %d faces", len(mesh.vertices), len(mesh.faces))

        session_id = str(uuid.uuid4())
        out = Path(MESH_OUTPUT_DIR) / f"{session_id}.obj"
        log.info("Exporting → %s", out)
        mesh.export(str(out), include_normals=True)

        if not out.exists() or out.stat().st_size == 0:
            raise RuntimeError("FLAME export failed: output missing or empty")

        log.info("=== Done: %s ===", session_id)
        return session_id


def _gw_xy(v, c, sigma):
    d = v[:, :2] - np.asarray(c, dtype=np.float64)[:2]
    return np.exp(-(d * d).sum(1) / (2 * sigma ** 2))


def _push_xy(v, c, sigma, direction, mag):
    w = _gw_xy(v, c, sigma)
    nd = np.asarray(direction, dtype=np.float64)
    nd /= np.linalg.norm(nd) + 1e-8
    return v + w[:, None] * nd * mag


def _enforce_symmetry(v, weight=0.5):
    v = v.copy().astype(np.float64)
    m = v.copy()
    m[:, 0] = -m[:, 0]
    _, idx = cKDTree(m).query(v, k=1)
    p = m[idx]
    s = np.zeros_like(v)
    s[:, 0] = 0.5 * (v[:, 0] - p[:, 0])
    s[:, 1] = 0.5 * (v[:, 1] + p[:, 1])
    s[:, 2] = 0.5 * (v[:, 2] + p[:, 2])
    return v * (1 - weight) + s * weight


class ParametricHeadProvider(HeadGeneratorProvider):
    def _build_base(self):
        log.info("[Parametric] Building base mesh...")
        mesh = trimesh.creation.icosphere(subdivisions=6, radius=1.0)
        v = mesh.vertices.copy().astype(np.float64)
        v[:, 0] *= 0.70
        v[:, 1] *= 1.00
        v[:, 2] *= 0.86

        fmask = v[:, 2] > 0
        bmask = v[:, 2] < 0
        v[fmask, 2] += 0.07 * np.clip(v[fmask, 2] / (np.abs(v[fmask, 2]).max() + 1e-8), 0, 1)
        v[bmask, 2] -= 0.04 * np.clip(-v[bmask, 2] / (np.abs(v[bmask, 2]).max() + 1e-8), 0, 1)
        v[v[:, 1] > 0.82, 1] *= 0.965
        tm = (v[:, 1] > 0.05) & (v[:, 1] < 0.48) & (np.abs(v[:, 0]) > 0.44)
        v[tm, 0] *= 0.91
        v[(v[:, 1] < -0.30) & (v[:, 1] > -0.62), 0] *= 0.885
        v[v[:, 1] < -0.56, 0] *= 0.775

        v = _push_xy(v, [0.00, -0.06, 1.01], 0.09, [0.0, 0.0, 1.0], 0.22)
        v = _push_xy(v, [0.00, 0.11, 0.97], 0.07, [0.0, 0.0, 1.0], 0.09)
        v = _push_xy(v, [-0.09, -0.02, 0.97], 0.06, [-0.3, 0.0, 0.8], 0.05)
        v = _push_xy(v, [0.09, -0.02, 0.97], 0.06, [0.3, 0.0, 0.8], 0.05)
        v = _push_xy(v, [-0.08, -0.09, 0.96], 0.04, [-0.55, -0.15, 0.75], 0.025)
        v = _push_xy(v, [0.08, -0.09, 0.96], 0.04, [0.55, -0.15, 0.75], 0.025)
        v = _push_xy(v, [0.00, 0.20, 0.97], 0.04, [0.0, 0.0, -1.0], 0.018)

        v = _push_xy(v, [-0.235, 0.175, 0.925], 0.10, [0.0, 0.0, -1.0], 0.13)
        v = _push_xy(v, [0.235, 0.175, 0.925], 0.10, [0.0, 0.0, -1.0], 0.13)
        for cx, sx in [(-0.235, -1), (0.235, 1)]:
            v = _push_xy(v, [cx, 0.175, 0.925], 0.055, [sx * 0.08, 0.10, 1.0], 0.022)

        v = _push_xy(v, [-0.32, 0.27, 0.90], 0.095, [0.0, 0.10, 1.0], 0.055)
        v = _push_xy(v, [0.32, 0.27, 0.90], 0.095, [0.0, 0.10, 1.0], 0.055)
        v = _push_xy(v, [-0.10, 0.30, 0.94], 0.075, [0.0, 0.08, 1.0], 0.042)
        v = _push_xy(v, [0.10, 0.30, 0.94], 0.075, [0.0, 0.08, 1.0], 0.042)

        v = _push_xy(v, [0.00, -0.175, 0.945], 0.068, [0.0, 0.03, 1.0], 0.062)
        v = _push_xy(v, [0.00, -0.275, 0.925], 0.068, [0.0, -0.02, 1.0], 0.055)
        v = _push_xy(v, [0.00, -0.225, 0.945], 0.100, [0.0, 0.0, -1.0], 0.028)
        v = _push_xy(v, [-0.165, -0.215, 0.935], 0.052, [-0.15, 0.0, 1.0], 0.016)
        v = _push_xy(v, [0.165, -0.215, 0.935], 0.052, [0.15, 0.0, 1.0], 0.016)
        v = _push_xy(v, [0.00, -0.10, 0.965], 0.038, [0.0, 0.0, -1.0], 0.014)
        v = _push_xy(v, [0.00, -0.38, 0.88], 0.055, [0.0, 0.0, -1.0], 0.018)

        v = _push_xy(v, [0.00, -0.65, 0.70], 0.11, [0.0, -0.10, 0.92], 0.068)

        v = _push_xy(v, [-0.38, 0.115, 0.89], 0.135, [-0.04, 0.04, 1.0], 0.040)
        v = _push_xy(v, [0.38, 0.115, 0.89], 0.135, [0.04, 0.04, 1.0], 0.040)
        v = _push_xy(v, [-0.52, 0.07, 0.68], 0.105, [-0.05, 0.02, 1.0], 0.022)
        v = _push_xy(v, [0.52, 0.07, 0.68], 0.105, [0.05, 0.02, 1.0], 0.022)

        v = _push_xy(v, [-0.71, 0.06, 0.0], 0.108, [-1.0, 0.0, 0.12], 0.062)
        v = _push_xy(v, [0.71, 0.06, 0.0], 0.108, [1.0, 0.0, 0.12], 0.062)
        v = _push_xy(v, [-0.69, 0.24, 0.0], 0.068, [-1.0, 0.22, 0.12], 0.034)
        v = _push_xy(v, [0.69, 0.24, 0.0], 0.068, [1.0, 0.22, 0.12], 0.034)
        v = _push_xy(v, [-0.69, -0.16, 0.0], 0.068, [-1.0, -0.22, 0.10], 0.028)
        v = _push_xy(v, [0.69, -0.16, 0.0], 0.068, [1.0, -0.22, 0.10], 0.028)
        v = _push_xy(v, [-0.695, 0.05, -0.04], 0.044, [1.0, 0.0, 0.0], -0.022)
        v = _push_xy(v, [0.695, 0.05, -0.04], 0.044, [-1.0, 0.0, 0.0], -0.022)

        v = _push_xy(v, [0.0, -0.04, -1.02], 0.20, [0.0, 0.0, -1.0], 0.085)

        v = _push_xy(v, [-0.145, -0.075, 0.955], 0.062, [-0.05, 0.0, 1.0], 0.016)
        v = _push_xy(v, [0.145, -0.075, 0.955], 0.062, [0.05, 0.0, 1.0], 0.016)

        lff = (v[:, 1] < -0.06) & (v[:, 2] > 0.34)
        v[lff, 2] += 0.015

        mesh.vertices = v
        trimesh.smoothing.filter_taubin(mesh, lamb=0.35, nu=-0.37, iterations=6)
        return _cleanup(mesh)

    def _apply_gender(self, mesh, gender):
        v = mesh.vertices.copy()
        if gender == "man":
            v = _push_xy(v, [-0.32, 0.27, 0.90], 0.12, [0.0, 0.06, 1.0], 0.034)
            v = _push_xy(v, [0.32, 0.27, 0.90], 0.12, [0.0, 0.06, 1.0], 0.034)
            v = _push_xy(v, [0.00, 0.31, 0.93], 0.15, [0.0, 0.04, 1.0], 0.022)
            v = _push_xy(v, [-0.48, -0.47, 0.70], 0.18, [-1.0, -0.04, 0.0], 0.036)
            v = _push_xy(v, [0.48, -0.47, 0.70], 0.18, [1.0, -0.04, 0.0], 0.036)
            v[:, 0] *= 1.018
        else:
            v[v[:, 1] < -0.28, 0] *= 0.952
            v = _push_xy(v, [-0.44, -0.01, 0.86], 0.16, [-0.02, 0.06, 1.0], 0.022)
            v = _push_xy(v, [0.44, -0.01, 0.86], 0.16, [0.02, 0.06, 1.0], 0.022)
            v = _push_xy(v, [0.0, -0.175, 0.945], 0.07, [0.0, 0.04, 1.0], 0.014)
            hbm = (v[:, 1] > 0.14) & (v[:, 1] < 0.42) & (np.abs(v[:, 0]) < 0.32)
            v[hbm, 1] += 0.010
        mesh.vertices = v
        trimesh.smoothing.filter_taubin(mesh, lamb=0.33, nu=-0.35, iterations=4)
        return _cleanup(mesh)

    def generate(self, expression_vector: np.ndarray, gender: str, prompt: str) -> str:
        _ensure_output_dir()
        log.info("=== ParametricHeadProvider.generate | gender=%s ===", gender)
        mesh = self._build_base()
        mesh = self._apply_gender(mesh, gender)
        try:
            mesh.vertices = _enforce_symmetry(mesh.vertices, 0.30)
        except Exception:
            pass
        mesh.vertices = _normalize_scale(mesh.vertices)
        trimesh.smoothing.filter_taubin(mesh, lamb=0.28, nu=-0.30, iterations=3)
        mesh = _cleanup(mesh)
        _validate(mesh)

        session_id = str(uuid.uuid4())
        out = Path(MESH_OUTPUT_DIR) / f"{session_id}.obj"
        mesh.export(str(out), include_normals=True)
        if not out.exists() or out.stat().st_size == 0:
            raise RuntimeError("Parametric export failed")
        log.info("Done: %s | %d verts %d faces", session_id, len(mesh.vertices), len(mesh.faces))
        return session_id


class SmartHeadProvider(HeadGeneratorProvider):
    def __init__(self):
        if FLAMEHeadProvider.is_available():
            log.info("FLAME model found — using FLAMEHeadProvider")
            self._inner = FLAMEHeadProvider()
        else:
            log.warning(
                "FLAME model NOT found at %s — using parametric fallback. "
                "Download from https://flame.is.tue.mpg.de for much better quality.",
                FLAME_MODEL_PATH,
            )
            self._inner = ParametricHeadProvider()

    def generate(self, expression_vector: np.ndarray, gender: str, prompt: str) -> str:
        return self._inner.generate(expression_vector, gender, prompt)


_PROVIDERS: dict[str, type] = {
    "parametric": ParametricHeadProvider,
    "flame": FLAMEHeadProvider,
    "smart": SmartHeadProvider,
}


def get_provider(name: str) -> HeadGeneratorProvider:
    cls = _PROVIDERS.get(name)
    if cls is None:
        raise ValueError(f"Unknown provider '{name}'. Available: {list(_PROVIDERS)}")
    log.info("Initializing provider: %s", name)
    return cls()