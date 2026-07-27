\
\
\
\
   
from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

from app.core.config import APP2_BACKEND, MESH_OUTPUT_DIR

log = logging.getLogger("app3.head_generator")

_generator      = None
_emotion_service = None


def _load_app2_module(name: str, rel_path: str):
                                                                                     
    full_path = APP2_BACKEND / rel_path
    spec = importlib.util.spec_from_file_location(f"_app2.{name}", str(full_path))
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[f"_app2.{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


def _init():
    global _generator, _emotion_service

                                                                        
    cfg = _load_app2_module("config", "app/core/config.py")
    cfg.MESH_OUTPUT_DIR = MESH_OUTPUT_DIR

                                                    
    emo_cond = _load_app2_module("emotion_condition", "app/services/emotion_condition.py")

                                                                             
    sys.modules["app.core.config"] = cfg
    head_gen = _load_app2_module("head_generator_app2", "app/services/head_generator.py")

    _generator       = head_gen.get_provider("smart")
    _emotion_service = emo_cond.EmotionConditionService()
    log.info("Head generator and emotion condition service initialised")


def generate_head(emotion: str, intensity: float, gender: str) -> str:
                                                                             
    global _generator, _emotion_service
    if _generator is None:
        _init()

    expression_vector = _emotion_service.compute_expression_vector([emotion], intensity)
    log.info("Generating head — emotion=%s intensity=%.2f gender=%s", emotion, intensity, gender)

    session_id = _generator.generate(
        expression_vector=expression_vector,
        gender=gender,
        prompt=f"{gender} {emotion} at intensity {intensity:.2f}",
    )
    return session_id
