import os
from pathlib import Path

GENERATOR_PROVIDER = os.getenv("GENERATOR_PROVIDER", "smart")

MESH_OUTPUT_DIR = Path(__file__).parent.parent.parent / "generated_meshes"
MESH_OUTPUT_DIR.mkdir(exist_ok=True)

BACKEND_HOST = os.getenv("BACKEND_HOST", "http://localhost:8001")
