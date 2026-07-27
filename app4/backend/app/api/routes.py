import asyncio
import uuid
import logging
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import FileResponse

from app.core.config import UPLOAD_DIR, ANIMATION_DIR
from app.schemas.schemas import PredictResponse, AnimateResponse

router = APIRouter()
log = logging.getLogger("app4.routes")

_predictor = None
_animator  = None


def _get_predictor():
    global _predictor
    if _predictor is None:
        from app.services.emotion_predictor import predict
        _predictor = predict
    return _predictor


def _get_animator():
    global _animator
    if _animator is None:
        from app.services.affect_animator import animate
        _animator = animate
    return _animator


@router.get("/health")
async def health():
    return {"status": "ok", "model": "cross_attention_m4 + FLAME temporal"}


@router.post("/predict", response_model=PredictResponse)
async def predict_emotion(
    audio: UploadFile = File(...),
    video: UploadFile = File(None),
):
                                                            
    session = str(uuid.uuid4())
    session_dir = UPLOAD_DIR / session
    session_dir.mkdir(parents=True)

    audio_path = session_dir / f"audio{Path(audio.filename).suffix or '.wav'}"
    audio_path.write_bytes(await audio.read())

    video_path = None
    if video and video.filename:
        video_path = session_dir / f"video{Path(video.filename).suffix or '.mp4'}"
        video_path.write_bytes(await video.read())

    try:
        predict = _get_predictor()
        loop    = asyncio.get_event_loop()
        result  = await loop.run_in_executor(None, lambda: predict(audio_path, video_path))
    except Exception as e:
        log.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))

    return PredictResponse(
        emotion=result["emotion"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        session_token=session,
    )


@router.post("/animate", response_model=AnimateResponse)
async def animate_affect(
    audio: UploadFile = File(...),
    video: UploadFile = File(None),
):
\
\
\
       
    session = str(uuid.uuid4())
    session_dir = ANIMATION_DIR / session
    session_dir.mkdir(parents=True)

    audio_path = session_dir / f"audio{Path(audio.filename).suffix or '.wav'}"
    audio_path.write_bytes(await audio.read())

    video_path = None
    if video and video.filename:
        video_path = session_dir / f"video{Path(video.filename).suffix or '.mp4'}"
        video_path.write_bytes(await video.read())

    try:
        animate = _get_animator()
        loop    = asyncio.get_event_loop()
        result  = await loop.run_in_executor(
            None,
            lambda: animate(audio_path, video_path, session_dir, n_windows=20),
        )
    except Exception as e:
        log.exception("Animation failed")
        raise HTTPException(status_code=500, detail=str(e))

    return AnimateResponse(
        session_token=session,
        gif_url=f"/api/gif/{session}",
        strip_url=f"/api/strip/{session}",
        emotion=result["emotion"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        frames=result["frames_data"],
        n_frames=result["n_frames"],
        mean_entropy=result["mean_entropy"],
        dominant_sequence=result["dominant_sequence"],
    )


@router.get("/gif/{session}")
async def get_gif(session: str):
    path = ANIMATION_DIR / session / "animation.gif"
    if not path.exists():
        raise HTTPException(status_code=404, detail="GIF not found")
    return FileResponse(str(path), media_type="image/gif")


@router.get("/strip/{session}")
async def get_strip(session: str):
    path = ANIMATION_DIR / session / "strip.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Strip not found")
    return FileResponse(str(path), media_type="image/png")
