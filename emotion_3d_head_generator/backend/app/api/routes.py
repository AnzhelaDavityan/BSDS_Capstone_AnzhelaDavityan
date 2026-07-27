import asyncio
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from app.schemas.generation import GenerationRequest, GenerationResponse
from app.services.emotion_condition import EmotionConditionService
from app.services.prompt_builder import PromptBuilderService
from app.services.head_generator import get_provider
from app.core.config import MESH_OUTPUT_DIR, GENERATOR_PROVIDER, BACKEND_HOST

router = APIRouter()

emotion_service = EmotionConditionService()
prompt_service = PromptBuilderService()
generator = get_provider(GENERATOR_PROVIDER)


@router.get("/health")
async def health():
    return {"status": "ok", "provider": GENERATOR_PROVIDER}


@router.post("/generate", response_model=GenerationResponse)
async def generate(body: GenerationRequest):
    emotion_names = [e.value for e in body.emotions]

    expression_vector = emotion_service.compute_expression_vector(
        emotion_names, body.intensity
    )

    prompt = prompt_service.build(emotion_names, body.gender.value, body.intensity)

    loop = asyncio.get_event_loop()
    session_id = await loop.run_in_executor(
        None,
        lambda: generator.generate(
            expression_vector=expression_vector,
            gender=body.gender.value,
            prompt=prompt,
        ),
    )

    mesh_url = f"/api/mesh/{session_id}"

    return GenerationResponse(
        prompt=prompt,
        expression_vector=expression_vector.tolist(),
        mesh_url=mesh_url,
        session_id=session_id,
        emotions=emotion_names,
        gender=body.gender.value,
        intensity=body.intensity,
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
