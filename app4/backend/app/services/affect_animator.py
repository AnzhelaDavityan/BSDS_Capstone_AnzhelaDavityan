\
\
\
\
\
\
\
\
\
\
\
\
\
\
   

import logging
import os
import sys
import numpy as np
from pathlib import Path
from typing import Optional

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

log = logging.getLogger("app4.affect_animator")

_CAPSTONE = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(_CAPSTONE))

EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad']


def animate(
    audio_path: Path,
    video_path: Optional[Path],
    session_dir: Path,
    n_windows: int = 20,
    fps: int = 5,
    img_size: int = 384,
) -> dict:
\
\
\
\
\
       
    from app.services.emotion_predictor import predict, predict_sliding_window
    from affect_driven_head1.render_flame import render_annotated
    from affect_driven_head1.temporal_demo import frames_to_gif, frames_to_strip

    log.info("Step 1: Full-clip prediction")
    full_result = predict(audio_path, video_path)
    emotion     = full_result["emotion"]
    confidence  = full_result["confidence"]

    log.info("Step 2: Sliding-window temporal prediction (%d windows)", n_windows)
    probs_seq = predict_sliding_window(audio_path, video_path, n_windows=n_windows)
    n_frames  = len(probs_seq)
    log.info("Temporal probs shape: %s", probs_seq.shape)

    log.info("Step 3: Rendering %d FLAME frames", n_frames)
    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    true_label = emotion
    frame_paths = []
    for fi, probs in enumerate(probs_seq):
        fp = frames_dir / f"frame_{fi:04d}.png"
        render_annotated(
            probs, fp,
            frame_idx=fi, n_frames=n_frames,
            true_label=true_label, img_size=img_size,
        )
        frame_paths.append(fp)
        if (fi + 1) % 5 == 0:
            log.info("  Rendered %d/%d frames", fi + 1, n_frames)

    log.info("Step 4: Building GIF + strip")
    gif_path   = session_dir / "animation.gif"
    strip_path = session_dir / "strip.png"
    frames_to_gif(frame_paths, gif_path, fps=fps)
    frames_to_strip(
        frame_paths, strip_path, n_thumbs=8,
        true_label=true_label, probs_sequence=probs_seq,
    )

             
    mean_entropy      = float(-(probs_seq * np.log(probs_seq + 1e-9)).sum(1).mean())
    mean_entropy_norm = mean_entropy / np.log(6)
    dominant_seq      = [EMOTION_LABELS[i] for i in probs_seq.argmax(axis=1)]

                                           
    times = np.linspace(0.0, 1.0, n_frames)
    frames_data = [
        {"t": float(times[i]), **{l: float(probs_seq[i, j]) for j, l in enumerate(EMOTION_LABELS)}}
        for i in range(n_frames)
    ]

    log.info("Animation complete. Emotion=%s  entropy=%.3f", emotion, mean_entropy_norm)
    return {
        "emotion":          emotion,
        "confidence":       confidence,
        "probabilities":    full_result["probabilities"],
        "gif_path":         gif_path,
        "strip_path":       strip_path,
        "n_frames":         n_frames,
        "mean_entropy":     mean_entropy_norm,
        "dominant_sequence": dominant_seq,
        "frames_data":      frames_data,
    }
