from pydantic import BaseModel, Field
from typing import List
from enum import Enum


class Emotion(str, Enum):
    angry = "angry"
    disgust = "disgust"
    fear = "fear"
    happy = "happy"
    neutral = "neutral"
    sad = "sad"


class Gender(str, Enum):
    man = "man"
    woman = "woman"


class GenerationRequest(BaseModel):
    emotions: List[Emotion] = Field(min_length=1)
    gender: Gender
    intensity: float = Field(ge=0.0, le=1.0)


class GenerationResponse(BaseModel):
    prompt: str
    expression_vector: List[float]
    mesh_url: str
    session_id: str
    emotions: List[str]
    gender: str
    intensity: float
