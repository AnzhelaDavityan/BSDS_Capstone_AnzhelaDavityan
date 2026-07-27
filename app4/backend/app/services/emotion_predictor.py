\
\
\
   
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from app.core.config import BEST_MODEL_CKPT, FINAL_MODELS_DIR, CAPSTONE_ROOT

log = logging.getLogger("app4.emotion_predictor")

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

_model  = None
_device = None


def _load_model():
    global _model, _device
    from fusion_v5 import FusionV5Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Loading FusionV5 from %s on %s", BEST_MODEL_CKPT, device)
    model = FusionV5Model(dropout=0.0)
    ckpt  = torch.load(str(BEST_MODEL_CKPT), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    _model, _device = model, device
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
        import librosa
        y, sr = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
        waveform = torch.FloatTensor(y).unsqueeze(0)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != SAMPLE_RATE:
        waveform = AT.Resample(orig_freq=sr, new_freq=SAMPLE_RATE)(waveform)
    return waveform.squeeze(0)


def _load_video_frames(video_path: Path, start_frac: float = 0.0, end_frac: float = 1.0) -> torch.Tensor:
    import torchvision.transforms as T
    import torchvision.io as vio
    transform = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ConvertImageDtype(torch.float32),
        T.Normalize(mean=IMG_MEAN, std=IMG_STD),
    ])
    try:
        vframes, _, _ = vio.read_video(str(video_path), pts_unit="sec")
        if vframes.shape[0] == 0:
            raise ValueError("Empty video")
        vframes = vframes.permute(0, 3, 1, 2)
        total   = vframes.shape[0]
        s = int(start_frac * total)
        e = max(s + 1, int(end_frac * total))
        indices = torch.linspace(s, e - 1, N_FRAMES).long().clamp(0, total - 1)
        frames  = vframes[indices]
        return torch.stack([transform(f) for f in frames])
    except Exception as ex:
        log.warning("Video load failed (%s) — using blank frames", ex)
        return torch.zeros(N_FRAMES, 3, IMG_SIZE, IMG_SIZE)


def _infer(audio_chunk: torch.Tensor, video_frames: torch.Tensor, device) -> np.ndarray:
                                                            
    model, _ = _get_model()
    n = MAX_AUDIO_SAMPLES
    if len(audio_chunk) < n:
        audio_chunk = F.pad(audio_chunk, (0, n - len(audio_chunk)))
    else:
        audio_chunk = audio_chunk[:n]
    with torch.no_grad():
        a = audio_chunk.unsqueeze(0).to(device)
        v = video_frames.unsqueeze(0).to(device)
        logits = model(a, v)
        probs  = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    return probs


def predict(audio_path: Path, video_path: Path | None = None) -> dict:
                                                                                          
    _, device = _get_model()
    waveform     = _load_audio(audio_path)
    video_frames = _load_video_frames(video_path) if video_path else torch.zeros(N_FRAMES, 3, IMG_SIZE, IMG_SIZE)
    probs = _infer(waveform, video_frames, device)
    idx   = int(probs.argmax())
    return {
        "emotion":       EMOTION_LABELS[idx],
        "confidence":    float(probs[idx]),
        "probs_array":   probs,
        "probabilities": {l: float(p) for l, p in zip(EMOTION_LABELS, probs)},
    }


def predict_sliding_window(
    audio_path: Path,
    video_path: Path | None = None,
    n_windows: int = 20,
) -> np.ndarray:
\
\
\
\
\
       
    from scipy.ndimage import gaussian_filter1d

    _, device = _get_model()
    waveform = _load_audio(audio_path)

    total = len(waveform)
    win   = MAX_AUDIO_SAMPLES

    if total <= win:
                                                                          
                                                                                  
        piece = max(1, total // n_windows)
        starts = [i * piece for i in range(n_windows)]
        ends   = [min(s + piece, total) for s in starts]
    else:
                                               
        step   = (total - win) // max(n_windows - 1, 1)
        starts = [min(i * step, total - win) for i in range(n_windows)]
        ends   = [s + win for s in starts]

    probs_list = []
    for start, end in zip(starts, ends):
        chunk = waveform[start:end]

        if video_path:
            start_frac = start / total
            end_frac   = end   / total
            frames = _load_video_frames(video_path, start_frac, end_frac)
        else:
            frames = torch.zeros(N_FRAMES, 3, IMG_SIZE, IMG_SIZE)

        probs_list.append(_infer(chunk, frames, device))

    probs_seq = np.array(probs_list)

                                                                       
    probs_seq = gaussian_filter1d(probs_seq, sigma=2.0, axis=0)
    probs_seq = probs_seq / probs_seq.sum(axis=1, keepdims=True)
    return probs_seq.astype(np.float32)
