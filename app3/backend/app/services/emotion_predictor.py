\
\
\
\
   
from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from app.core.config import BEST_MODEL_CKPT, FINAL_MODELS_DIR, CAPSTONE_ROOT

log = logging.getLogger("app3.emotion_predictor")

for p in [str(FINAL_MODELS_DIR), str(CAPSTONE_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

                                                                             
SAMPLE_RATE       = 16_000
MAX_AUDIO_SAMPLES = 64_000                 
N_FRAMES          = 8
IMG_SIZE          = 112
IMG_MEAN          = [0.485, 0.456, 0.406]
IMG_STD           = [0.229, 0.224, 0.225]
EMOTION_LABELS    = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad']
IDX_TO_LABEL      = {i: e for i, e in enumerate(EMOTION_LABELS)}

_model  = None
_device = None


def _load_model():
    global _model, _device

    from cross_attention_m4 import CrossAttentionM4Model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Loading cross_attention_m4 from %s on %s", BEST_MODEL_CKPT, device)

    model = CrossAttentionM4Model(dropout=0.0)
    ckpt  = torch.load(str(BEST_MODEL_CKPT), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    _model  = model
    _device = device
    log.info("Model ready")


def _get_model():
    if _model is None:
        _load_model()
    return _model, _device


def _load_audio(audio_path: Path) -> torch.Tensor:
    import torchaudio
    import torchaudio.transforms as AT

    try:
        waveform, sr = torchaudio.load(str(audio_path))
    except Exception:
        log.warning("torchaudio.load failed, trying librosa fallback")
        import librosa
        y, sr = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
        waveform = torch.FloatTensor(y).unsqueeze(0)

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != SAMPLE_RATE:
        waveform = AT.Resample(orig_freq=sr, new_freq=SAMPLE_RATE)(waveform)
    waveform = waveform.squeeze(0)
    n = waveform.shape[0]
    if n >= MAX_AUDIO_SAMPLES:
        waveform = waveform[:MAX_AUDIO_SAMPLES]
    else:
        waveform = F.pad(waveform, (0, MAX_AUDIO_SAMPLES - n))
    return waveform.clamp(-1.0, 1.0)


def _load_frames(frames_dir: Path) -> torch.Tensor:
    import torchvision.transforms as VT
    from PIL import Image

    transform = VT.Compose([
        VT.Resize((IMG_SIZE, IMG_SIZE)),
        VT.ToTensor(),
        VT.Normalize(mean=IMG_MEAN, std=IMG_STD),
    ])

    blank = torch.zeros(N_FRAMES, 3, IMG_SIZE, IMG_SIZE)
    frame_paths = sorted(frames_dir.glob("*.jpg")) or sorted(frames_dir.glob("*.png"))
    if not frame_paths:
        return blank

    total = len(frame_paths)
    if total >= N_FRAMES:
        indices = np.linspace(0, total - 1, N_FRAMES, dtype=int).tolist()
    else:
        indices = list(range(total)) + [total - 1] * (N_FRAMES - total)

    frames = []
    for i in indices:
        try:
            img = Image.open(str(frame_paths[i])).convert("RGB")
            frames.append(transform(img))
        except Exception:
            frames.append(torch.zeros(3, IMG_SIZE, IMG_SIZE))
    return torch.stack(frames, dim=0)


def _extract_frames_from_video(video_path: Path, out_dir: Path) -> None:
                                                                               
    import subprocess, shutil

    if not shutil.which("ffmpeg"):
        log.warning("ffmpeg not found; visual input will be blank")
        return

                  
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
        capture_output=True, text=True,
    )
    try:
        duration = float(probe.stdout.strip())
    except Exception:
        duration = 4.0

                                           
    fps_str = f"{N_FRAMES}/{max(duration, 0.1):.3f}"
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path), "-vf", f"fps={fps_str}",
         "-vframes", str(N_FRAMES), str(out_dir / "%04d.jpg")],
        capture_output=True,
    )


def predict(audio_path: Path, video_path: Path | None = None) -> dict:
    model, device = _get_model()

    audio = _load_audio(audio_path).unsqueeze(0).to(device)               

    if video_path is not None and video_path.exists():
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "frames"
            _extract_frames_from_video(video_path, frames_dir)
            frames = _load_frames(frames_dir).unsqueeze(0).to(device)
    else:
        frames = torch.zeros(1, N_FRAMES, 3, IMG_SIZE, IMG_SIZE, device=device)

    with torch.no_grad():
        logits = model(audio, frames)
        probs  = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    top_idx    = int(probs.argmax())
    emotion    = IDX_TO_LABEL[top_idx]
    confidence = float(probs[top_idx])
    all_probs  = {IDX_TO_LABEL[i]: float(probs[i]) for i in range(len(probs))}

    log.info("Predicted: %s (conf=%.3f)", emotion, confidence)
    return {"emotion": emotion, "confidence": confidence, "probabilities": all_probs}
