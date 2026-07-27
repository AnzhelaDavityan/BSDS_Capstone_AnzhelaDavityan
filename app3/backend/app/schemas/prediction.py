from pydantic import BaseModel, Field
from typing import Dict, Optional
from enum import Enum


class Gender(str, Enum):
    man = "man"
    woman = "woman"


class PredictResponse(BaseModel):
    emotion: str
    confidence: float
    probabilities: Dict[str, float]
    session_token: str


class GenerateRequest(BaseModel):
    session_token: str
    gender: Gender
    intensity: float = Field(ge=0.0, le=1.0, default=0.8)


class GenerateResponse(BaseModel):
    session_id: str
    mesh_url: str
    emotion: str
    confidence: float
    gender: str
    intensity: float
