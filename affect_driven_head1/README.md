# experiment_affect_driven_head1

**Capstone RQ4 — FLAME talking-head driven by continuous affect state e(t)**
Student: Anzhela Davityan

An improved version of `experiment_affect_driven_head/` using the **FLAME 2023
parametric face model** (same model used in `app2`'s production web demo)
instead of the MediaPipe canonical face blendshapes.

---

## What's different from experiment_affect_driven_head

| | experiment_affect_driven_head | experiment_affect_driven_head1 |
|---|---|---|
| Face model | MediaPipe canonical face (blendshape presets) | FLAME 2023 morphable model (5023 verts) |
| Expression control | ExpressionPreset blendshapes | 14-dim Action Unit vectors |
| Blending | Weighted sum of blendshape dicts | Weighted sum of AU vectors → FLAME expr coeffs |
| Renderer | pyrender (canonical face) | pyrender + EGL (FLAME mesh) |
| Quality | Basic parametric face | Research-grade FLAME faces |

---

## Pipeline

```
6-dim softmax p(t)
        ↓
  blended_au = Σ p_i × EMOTION_TARGETS[label_i]     # 14-dim AU blend
        ↓
  expr_coeffs = tanh(blended_au / 1.8) × dim_amp × 3.0   # 100-dim FLAME
        ↓
  verts = v_template + exprdirs @ expr_coeffs         # 5023 vertices
        ↓
  trimesh → Taubin smooth → pyrender (EGL) → PNG
```

---

## How to run

```bash
python affect_driven_head1/run_demo.py
```

Expected runtime: ~10–25 minutes (FLAME mesh + EGL rendering per frame).

---

## File structure

```
experiment_affect_driven_head1/
├── flame_blend.py      # Core: 6-dim probs → blended AU → FLAME mesh
├── render_flame.py     # Render FLAME trimesh to PNG via pyrender + EGL
├── temporal_demo.py    # Trajectory → per-frame probs → GIF animation
├── run_demo.py         # Entry point: Part A + Part B + report
├── README.md           # This file
└── outputs/
    ├── blended_statics/    # Comparison PNGs (hard label vs soft blend)
    ├── temporal_animation/ # GIFs and 8-keyframe strips
    └── report/
        └── rq4_flame_report.md
```

---

## Camera setup

The FLAME 2023 template face points toward **-Z** (nose at lowest Z value).
Pyrender's OpenGL convention places the camera looking toward **-Z** by default.
Placing the camera at `[0, 0, +0.55]` therefore shows the front face correctly.

```python
CAM_POSE = [[1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0.55],
            [0, 0, 0, 1]]
```

Expression scale 3.0 was chosen empirically: below 2.0 expressions are subtle;
above 4.0, some emotions (angry, disgust) start showing minor mesh artifacts.

---

## FLAME model source

```
app2/backend/flame_model/flame2023.pkl
```
FLAME 2023, MPI-IS, 5023 vertices, 9976 faces, 100 expression dimensions.
