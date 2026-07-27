import asyncio
import uuid
import logging
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse

from app.core.config import UPLOAD_DIR, MESH_OUTPUT_DIR
from app.schemas.prediction import PredictResponse, GenerateResponse

router = APIRouter()
log = logging.getLogger("app3.routes")

                                                       
_predictor  = None
_head_gen   = None


def _get_predictor():
    global _predictor
    if _predictor is None:
        from app.services.emotion_predictor import predict
        _predictor = predict
    return _predictor


def _get_head_gen():
    global _head_gen
    if _head_gen is None:
        from app.services.head_generator import generate_head
        _head_gen = generate_head
    return _head_gen


@router.get("/health")
async def health():
    return {"status": "ok", "model": "cross_attention_m4"}


@router.post("/predict", response_model=PredictResponse)
async def predict_emotion(
    audio: UploadFile = File(..., description="Audio file (.wav, .mp3, .flac)"),
    video: UploadFile = File(None, description="Optional video file (.mp4, .webm)"),
):
                                                                   
    session = str(uuid.uuid4())
    session_dir = UPLOAD_DIR / session
    session_dir.mkdir(parents=True)

                
    audio_path = session_dir / f"audio{Path(audio.filename).suffix or '.wav'}"
    audio_path.write_bytes(await audio.read())

                            
    video_path = None
    if video is not None and video.filename:
        video_path = session_dir / f"video{Path(video.filename).suffix or '.mp4'}"
        video_path.write_bytes(await video.read())

    try:
        predict = _get_predictor()
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None, lambda: predict(audio_path, video_path)
        )
    except Exception as e:
        log.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))

                                                         
    (session_dir / "token").write_text(session)

    return PredictResponse(
        emotion=result["emotion"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        session_token=session,
    )


@router.post("/generate", response_model=GenerateResponse)
async def generate_head(
    session_token: str = Form(...),
    gender: str        = Form(...),
    intensity: float   = Form(0.8),
):
                                                                               
    session_dir = UPLOAD_DIR / session_token
    if not session_dir.exists():
        raise HTTPException(status_code=404, detail="Session not found. Run /predict first.")

    if gender not in ("man", "woman"):
        raise HTTPException(status_code=400, detail="gender must be 'man' or 'woman'")

    if intensity < 0.0 or intensity > 1.0:
        raise HTTPException(status_code=400, detail="intensity must be in [0, 1]")

                                                  
    audio_files = list(session_dir.glob("audio.*"))
    video_files = list(session_dir.glob("video.*"))
    if not audio_files:
        raise HTTPException(status_code=404, detail="Audio file missing from session")

    try:
        predict = _get_predictor()
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: predict(audio_files[0], video_files[0] if video_files else None),
        )
        emotion    = result["emotion"]
        confidence = result["confidence"]
    except Exception as e:
        log.exception("Prediction failed during generate")
        raise HTTPException(status_code=500, detail=str(e))

    try:
        gen = _get_head_gen()
        loop = asyncio.get_event_loop()
        session_id = await loop.run_in_executor(
            None,
            lambda: gen(emotion=emotion, intensity=intensity, gender=gender),
        )
    except Exception as e:
        log.exception("Head generation failed")
        raise HTTPException(status_code=500, detail=str(e))

    return GenerateResponse(
        session_id=session_id,
        mesh_url=f"/api/mesh/{session_id}",
        emotion=emotion,
        confidence=confidence,
        gender=gender,
        intensity=intensity,
    )


@router.get("/mesh/{session_id}")
async def get_mesh(session_id: str):
    path = MESH_OUTPUT_DIR / f"{session_id}.obj"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Mesh not found")
    return FileResponse(
        str(path),
        media_type="model/obj",
        headers={"Content-Disposition": f'inline; filename="{session_id}.obj"'},
    )
