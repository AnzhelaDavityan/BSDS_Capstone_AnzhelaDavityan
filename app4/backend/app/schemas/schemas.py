from pydantic import BaseModel
from typing import Dict, List


class PredictResponse(BaseModel):
    emotion: str
    confidence: float
    probabilities: Dict[str, float]
    session_token: str


class AnimateResponse(BaseModel):
    session_token: str
    gif_url: str
    strip_url: str
    emotion: str
    confidence: float
    probabilities: Dict[str, float]
                                       
    frames: List[Dict[str, float]]                                                          
    n_frames: int
    mean_entropy: float
    dominant_sequence: List[str]
