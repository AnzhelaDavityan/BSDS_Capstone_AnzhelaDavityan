from pathlib import Path
import os

CAPSTONE_ROOT   = Path(__file__).resolve().parents[4]
BACKEND_ROOT    = Path(__file__).resolve().parents[2]

UPLOAD_DIR      = BACKEND_ROOT / "uploads"
ANIMATION_DIR   = BACKEND_ROOT / "animations"
UPLOAD_DIR.mkdir(exist_ok=True)
ANIMATION_DIR.mkdir(exist_ok=True)

BEST_MODEL_CKPT = CAPSTONE_ROOT / "capstone_final_models" / "06_fusion_final" / "checkpoints" / "best.pt"
FINAL_MODELS_DIR = CAPSTONE_ROOT / "capstone_final_models"
APP2_BACKEND    = CAPSTONE_ROOT / "emotion_3d_head_generator" / "backend"
AFFECT_HEAD_DIR = CAPSTONE_ROOT / "affect_driven_head1"
