import os
from pathlib import Path

MESH_OUTPUT_DIR = Path(__file__).parent.parent.parent / "generated_meshes"
MESH_OUTPUT_DIR.mkdir(exist_ok=True)

UPLOAD_DIR = Path(__file__).parent.parent.parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

                                                        
CAPSTONE_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
BEST_MODEL_CKPT = CAPSTONE_ROOT / "capstone_final_models" / "05_cross_attention" / "checkpoints" / "best.pt"
FINAL_MODELS_DIR = CAPSTONE_ROOT / "capstone_final_models"

                                                             
APP2_BACKEND = CAPSTONE_ROOT / "emotion_3d_head_generator" / "backend"

GENERATOR_PROVIDER = os.getenv("GENERATOR_PROVIDER", "smart")
BACKEND_HOST = os.getenv("BACKEND_HOST", "http://localhost:8002")
