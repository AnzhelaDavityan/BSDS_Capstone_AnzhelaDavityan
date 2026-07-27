"""
preprocess_data.py
──────────────────
Converts raw RAVDESS and CREMA-D downloads into the structured data/data/ layout
expected by every training script in this project.

Input (place datasets here before running):
  data/raw_data/ravdess/
    ├── Video_Speech_Actors_01-24/Actor_01/01-01-01-01-01-01-01.mp4 …
    └── Audio_Speech_Actors_01-24/Actor_01/03-01-01-01-01-01-01.wav …
  data/raw_data/crema-d-mirror/
    ├── VideoFlash/1001_DFA_HAP_XX.flv …
    └── AudioWAV/1001_DFA_HAP_XX.wav …

Output written to data/data/{ravdess,crema_d}/:
  audio_16k/      mono 16 kHz .wav files
  frames_25fps/   per-sample directories of frame_XXXXXX.jpg
  faces_25fps/    224×224 face-cropped frames (centre-crop fallback if no face)
  alignment/      per-sample JSON  — bbox + frame timing metadata
  metadata/       CSV files (full metadata, preprocessing summary)
  splits/         train.csv / val.csv / test.csv  (speaker-independent)
  logs/           per-sample processing log directories

Extra dependency not in requirements.txt:
  pip install opencv-python

Usage:
  python preprocess_data.py                      # both datasets
  python preprocess_data.py --dataset ravdess
  python preprocess_data.py --dataset crema_d
  python preprocess_data.py --force              # re-process even if output exists
"""

import argparse
import csv
import json
import logging
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
RAW_ROOT = ROOT / "data" / "raw_data"
DATA_ROOT = ROOT / "data" / "data"

FACE_SIZE = 224
TARGET_FPS = 25
AUDIO_SR = 16_000

# ── Speaker-independent splits (reproduced from original pipeline) ─────────────

RAVDESS_SPLITS = {
    "train": {1, 4, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 24},
    "val":   {3, 5, 22, 23},
    "test":  {2, 9, 14},
}

CREMA_SPLITS = {
    "test": {
        1009, 1013, 1014, 1015, 1020, 1036, 1037,
        1048, 1054, 1065, 1066, 1067, 1078,
    },
    "val": {
        1007, 1012, 1023, 1031, 1035, 1042,
        1045, 1050, 1055, 1059,
    },
}

# ── Emotion maps ───────────────────────────────────────────────────────────────

RAVDESS_EMOTION = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry",   "06": "fearful", "07": "disgust", "08": "surprised",
}
RAVDESS_INTENSITY  = {"01": "normal", "02": "strong"}
RAVDESS_MODALITY   = {"01": "full_av", "02": "video_only", "03": "audio_only"}
RAVDESS_CHANNEL    = {"01": "speech",  "02": "song"}
RAVDESS_STATEMENT  = {
    "01": "Kids are talking by the door",
    "02": "Dogs are sitting by the door",
}
RAVDESS_REPETITION = {"01": "first", "02": "second"}

CREMA_EMOTION = {
    "ANG": "angry", "DIS": "disgust", "FEA": "fearful",
    "HAP": "happy", "NEU": "neutral", "SAD": "sad",
}
CREMA_LEVEL = {"HI": "high", "LO": "low", "MD": "medium", "XX": "unspecified"}


# ══════════════════════════════════════════════════════════════════════════════
# Utilities
# ══════════════════════════════════════════════════════════════════════════════

def _check_ffmpeg() -> str:
    """Return path to ffmpeg, or raise if not found."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    # try imageio_ffmpeg bundle (installed with torchaudio / imageio)
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        if ffmpeg:
            return ffmpeg
    except ImportError:
        pass
    raise RuntimeError(
        "ffmpeg not found. Install it: brew install ffmpeg  or  apt install ffmpeg"
    )


def _load_face_detector():
    """Return an OpenCV CascadeClassifier for frontal faces."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        raise ImportError(
            "opencv-python is required for face detection.\n"
            "Install it:  pip install opencv-python"
        )
    import cv2
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Could not load Haar cascade from {cascade_path}")
    return detector


def _detect_face_bbox(img_bgr, detector):
    """
    Returns (x, y, w, h, detected:bool).
    Falls back to a square centre-crop if no face is found.
    """
    import cv2
    gray  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
    h_img, w_img = img_bgr.shape[:2]
    if len(faces) > 0:
        # pick largest detection
        areas = [fw * fh for (_, _, fw, fh) in faces]
        x, y, w, h = faces[int(np.argmax(areas))]
        return int(x), int(y), int(w), int(h), True
    # centre-crop fallback
    size = min(h_img, w_img)
    x0   = (w_img - size) // 2
    y0   = (h_img - size) // 2
    return x0, y0, size, size, False


def _crop_and_resize(img_bgr, x, y, w, h, face_size=FACE_SIZE):
    """Crop bbox from image, resize to face_size × face_size."""
    import cv2
    crop = img_bgr[y: y + h, x: x + w]
    return cv2.resize(crop, (face_size, face_size), interpolation=cv2.INTER_AREA)


def _run_ffmpeg(cmd: list, log_path: Path):
    """Run ffmpeg silently; write stderr to log_path."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as lf:
        result = subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=lf
        )
    return result.returncode == 0


# ══════════════════════════════════════════════════════════════════════════════
# RAVDESS
# ══════════════════════════════════════════════════════════════════════════════

def _parse_ravdess_stem(stem: str) -> dict:
    """Parse RAVDESS filename stem → metadata dict (or None if not video AV)."""
    parts = stem.split("-")
    if len(parts) != 7:
        return None
    modality, channel, emotion, intensity, statement, repetition, actor = parts
    if modality != "01":          # keep full_av only
        return None
    actor_id = int(actor)
    return {
        "sample_id":       stem,
        "actor_id":        f"{actor_id:02d}",
        "actor_id_int":    actor_id,
        "gender":          "male" if actor_id % 2 == 1 else "female",
        "modality_code":   modality,
        "modality":        RAVDESS_MODALITY.get(modality, modality),
        "vocal_channel_code": channel,
        "vocal_channel":   RAVDESS_CHANNEL.get(channel, channel),
        "emotion_code":    emotion,
        "emotion":         RAVDESS_EMOTION.get(emotion, emotion),
        "intensity_code":  intensity,
        "intensity":       RAVDESS_INTENSITY.get(intensity, intensity),
        "statement_code":  statement,
        "statement_text":  RAVDESS_STATEMENT.get(statement, ""),
        "repetition_code": repetition,
        "repetition":      RAVDESS_REPETITION.get(repetition, repetition),
        "audio_sample_id": f"03-{channel}-{emotion}-{intensity}-{statement}-{repetition}-{actor}",
    }


def process_ravdess_sample(
    meta: dict,
    video_path: Path,
    audio_path: Path,
    out_dir: Path,
    ffmpeg: str,
    detector,
    force: bool,
) -> dict:
    """Process one RAVDESS sample; returns a row dict for the metadata CSV."""
    import cv2

    sid      = meta["sample_id"]
    log_dir  = out_dir / "logs"     / sid
    audio_out= out_dir / "audio_16k" / f"{sid}.wav"
    frames_d = out_dir / "frames_25fps" / sid
    faces_d  = out_dir / "faces_25fps"  / sid
    align_p  = out_dir / "alignment"    / f"{sid}.json"

    log_dir.mkdir(parents=True, exist_ok=True)
    audio_out.parent.mkdir(parents=True, exist_ok=True)
    frames_d.mkdir(parents=True, exist_ok=True)
    faces_d.mkdir(parents=True, exist_ok=True)
    align_p.parent.mkdir(parents=True, exist_ok=True)

    row = dict(meta)
    row.update({
        "video_path":    str(video_path),
        "video_exists":  video_path.exists(),
        "audio_path":    str(audio_path),
        "audio_exists":  audio_path.exists(),
        "audio_out":     str(audio_out),
        "frames_dir":    str(frames_d),
        "faces_dir":     str(faces_d),
        "alignment_path":str(align_p),
        "sample_log_dir":str(log_dir),
        "status":        "failed",
        "split":         "train",
    })

    actor_int = meta["actor_id_int"]
    for split_name, actors in RAVDESS_SPLITS.items():
        if actor_int in actors:
            row["split"] = split_name
            break

    # ── Audio ──────────────────────────────────────────────────────────────
    if force or not audio_out.exists():
        ok = _run_ffmpeg(
            [ffmpeg, "-y", "-i", str(audio_path),
             "-ac", "1", "-ar", str(AUDIO_SR), str(audio_out)],
            log_dir / "audio_ffmpeg.log",
        )
        row["audio_convert_ok"] = ok
    else:
        row["audio_convert_ok"] = True

    if audio_out.exists():
        row["audio_out_exists"]   = True
        row["audio_out_size_bytes"] = audio_out.stat().st_size
        import torchaudio
        info = torchaudio.info(str(audio_out))
        row["audio_duration_sec"] = info.num_frames / info.sample_rate
    else:
        row["audio_out_exists"] = False
        row["audio_duration_sec"] = 0.0

    # ── Frames ─────────────────────────────────────────────────────────────
    if force or not any(frames_d.iterdir()):
        ok = _run_ffmpeg(
            [ffmpeg, "-y", "-i", str(video_path),
             "-vf", f"fps={TARGET_FPS}",
             str(frames_d / "frame_%06d.jpg")],
            log_dir / "frames_ffmpeg.log",
        )
        row["ffmpeg_frames_ok"] = ok
    else:
        row["ffmpeg_frames_ok"] = True

    frame_files = sorted(frames_d.glob("frame_*.jpg"))
    row["num_frames"] = len(frame_files)

    # ── Face detection + alignment ─────────────────────────────────────────
    alignment = []
    num_faces = 0
    fps = TARGET_FPS

    for i, fp in enumerate(frame_files):
        ts_start = i / fps
        ts_end   = (i + 1) / fps
        if force or not (faces_d / fp.name).exists():
            img = cv2.imread(str(fp))
            if img is None:
                alignment.append({
                    "sample_id": sid, "frame_idx": i,
                    "frame_path": str(fp),
                    "face_path":  str(faces_d / fp.name),
                    "timestamp_start_sec": ts_start,
                    "timestamp_end_sec":   ts_end,
                    "audio_start_sec":     ts_start,
                    "audio_end_sec":       ts_end,
                    "bbox_x": 0, "bbox_y": 0, "bbox_w": 0, "bbox_h": 0,
                    "face_detected": False,
                })
                continue
            x, y, w, h, detected = _detect_face_bbox(img, detector)
            face_crop = _crop_and_resize(img, x, y, w, h)
            cv2.imwrite(str(faces_d / fp.name), face_crop)
            if detected:
                num_faces += 1
        else:
            x, y, w, h, detected = 0, 0, FACE_SIZE, FACE_SIZE, True
            num_faces += 1

        alignment.append({
            "sample_id": sid, "frame_idx": i,
            "frame_path":  str(fp),
            "face_path":   str(faces_d / fp.name),
            "timestamp_start_sec": ts_start,
            "timestamp_end_sec":   ts_end,
            "audio_start_sec":     ts_start,
            "audio_end_sec":       ts_end,
            "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h,
            "face_detected": detected,
        })

    if force or not align_p.exists():
        with open(align_p, "w") as f:
            json.dump(alignment, f)

    row["num_faces"]              = len(frame_files)
    row["num_face_detected_true"] = num_faces
    row["alignment_len"]          = len(alignment)
    row["status"]                 = "ready_av" if row["audio_convert_ok"] and row["num_frames"] > 0 else "failed"
    return row


def preprocess_ravdess(raw_dir: Path, out_dir: Path, ffmpeg: str, detector, force: bool, max_workers: int = 4):
    video_root = raw_dir / "Video_Speech_Actors_01-24"
    audio_root = raw_dir / "Audio_Speech_Actors_01-24"

    if not video_root.exists():
        log.error("RAVDESS video directory not found: %s", video_root)
        log.error("Download RAVDESS from https://zenodo.org/record/1188976 and extract here.")
        return False

    video_files = sorted(video_root.rglob("*.mp4"))
    log.info("RAVDESS: found %d .mp4 files", len(video_files))

    samples = []
    for vp in video_files:
        meta = _parse_ravdess_stem(vp.stem)
        if meta is None:
            continue
        actor_dir  = f"Actor_{int(meta['actor_id']):02d}"
        audio_stem = meta["audio_sample_id"]
        ap = audio_root / actor_dir / f"{audio_stem}.wav"
        samples.append((meta, vp, ap))

    log.info("RAVDESS: %d full_av samples to process", len(samples))
    t0 = time.time()

    rows = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(process_ravdess_sample, m, v, a, out_dir, ffmpeg, detector, force): m["sample_id"]
            for m, v, a in samples
        }
        done = 0
        for fut in as_completed(futures):
            sid = futures[fut]
            try:
                rows.append(fut.result())
            except Exception as exc:
                log.warning("  %s — ERROR: %s", sid, exc)
            done += 1
            if done % 100 == 0:
                log.info("  RAVDESS progress: %d / %d", done, len(samples))

    _write_ravdess_metadata(rows, out_dir)
    log.info("RAVDESS done in %.0fs — %d / %d ready", time.time() - t0,
             sum(1 for r in rows if r["status"] == "ready_av"), len(rows))
    return True


def _write_ravdess_metadata(rows: list, out_dir: Path):
    meta_dir = out_dir / "metadata"
    splits_dir = out_dir / "splits"
    meta_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_id", "actor_id", "gender",
        "modality_code", "modality", "vocal_channel_code", "vocal_channel",
        "emotion_code", "emotion", "intensity_code", "intensity",
        "statement_code", "statement_text", "repetition_code", "repetition",
        "audio_sample_id", "video_path", "video_exists",
        "audio_path", "audio_exists", "audio_convert_ok",
        "audio_out", "audio_out_exists", "audio_out_size_bytes", "audio_duration_sec",
        "ffmpeg_frames_ok", "num_frames", "num_faces", "num_face_detected_true",
        "frames_dir", "faces_dir", "alignment_path", "alignment_len",
        "sample_log_dir", "status", "split",
    ]
    ready = [r for r in rows if r["status"] == "ready_av"]

    with open(meta_dir / "ravdess_metadata_full.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    with open(meta_dir / "ravdess_metadata_ready.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(ready)

    # split CSVs
    split_fields = ["sample_id", "actor_id", "gender"]
    for split_name in ("train", "val", "test"):
        split_rows = [r for r in ready if r["split"] == split_name]
        with open(splits_dir / f"{split_name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=split_fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(split_rows)
        log.info("  RAVDESS %s split: %d samples", split_name, len(split_rows))

    # summary
    summary = {
        "base_dir":           str(RAW_ROOT / "ravdess"),
        "output_dir":         str(out_dir),
        "num_inventory_samples": len(rows),
        "num_processed_rows": len(rows),
        "num_ready_samples":  len(ready),
        "num_failed_samples": len(rows) - len(ready),
        "num_av_ready_samples": len(ready),
        "frame_manifest_rows": sum(r["num_frames"] for r in ready),
        "target_fps":         TARGET_FPS,
        "audio_sample_rate":  AUDIO_SR,
        "face_size":          FACE_SIZE,
        "max_workers":        4,
    }
    with open(meta_dir / "preprocessing_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    # frame manifest
    with open(meta_dir / "frame_manifest.csv", "w", newline="") as f:
        mfields = ["sample_id", "actor_id", "emotion", "emotion_code",
                   "intensity", "intensity_code", "vocal_channel",
                   "statement_code", "statement_text", "split",
                   "frame_idx", "frame_path", "face_path",
                   "timestamp_start_sec", "timestamp_end_sec",
                   "audio_start_sec", "audio_end_sec",
                   "bbox_x", "bbox_y", "bbox_w", "bbox_h", "face_detected"]
        w = csv.DictWriter(f, fieldnames=mfields, extrasaction="ignore")
        w.writeheader()
        for r in ready:
            align_p = Path(r["alignment_path"])
            if not align_p.exists():
                continue
            with open(align_p) as af:
                frames = json.load(af)
            for fr in frames:
                row_out = {
                    "sample_id":       r["sample_id"],
                    "actor_id":        r["actor_id"],
                    "emotion":         r["emotion"],
                    "emotion_code":    r["emotion_code"],
                    "intensity":       r["intensity"],
                    "intensity_code":  r["intensity_code"],
                    "vocal_channel":   r["vocal_channel"],
                    "statement_code":  r["statement_code"],
                    "statement_text":  r["statement_text"],
                    "split":           r["split"],
                    **fr,
                }
                w.writerow(row_out)


# ══════════════════════════════════════════════════════════════════════════════
# CREMA-D
# ══════════════════════════════════════════════════════════════════════════════

CREMA_SENTENCES = {
    "IEO": "It's eleven o'clock",
    "TIE": "That is exactly what happened",
    "IOM": "I'm on my way to the meeting",
    "IWW": "I wonder what this is about",
    "TAI": "The airplane is almost full",
    "MTI": "Maybe tomorrow it will be cold",
    "IWL": "I would like a new alarm clock",
    "ITH": "I think I have a doctor's appointment",
    "DFA": "Don't forget a jacket",
    "ITS": "I think I've seen this before",
    "TSI": "The surface is slick",
    "WSI": "We'll stop in a couple of minutes",
}


def _parse_crema_stem(stem: str) -> dict:
    parts = stem.split("_")
    if len(parts) != 4:
        return None
    actor_str, sentence, emotion, level = parts
    try:
        actor_id = int(actor_str)
    except ValueError:
        return None
    return {
        "sample_id":     stem,
        "actor_id":      actor_id,
        "sentence_code": sentence,
        "sentence_text": CREMA_SENTENCES.get(sentence, sentence),
        "emotion_code":  emotion,
        "emotion":       CREMA_EMOTION.get(emotion, emotion),
        "level_code":    level,
        "level":         CREMA_LEVEL.get(level, level),
    }


def process_crema_sample(
    meta: dict,
    video_path: Path,
    audio_path: Path,
    out_dir: Path,
    ffmpeg: str,
    detector,
    force: bool,
) -> dict:
    import cv2

    sid     = meta["sample_id"]
    log_dir = out_dir / "logs"      / sid
    audio_out= out_dir / "audio_16k" / f"{sid}.wav"
    frames_d = out_dir / "frames_25fps" / sid
    faces_d  = out_dir / "faces_25fps"  / sid
    align_p  = out_dir / "alignment"    / f"{sid}.json"

    log_dir.mkdir(parents=True, exist_ok=True)
    audio_out.parent.mkdir(parents=True, exist_ok=True)
    frames_d.mkdir(parents=True, exist_ok=True)
    faces_d.mkdir(parents=True, exist_ok=True)
    align_p.parent.mkdir(parents=True, exist_ok=True)

    actor_id = meta["actor_id"]
    split = "train"
    if actor_id in CREMA_SPLITS["test"]:
        split = "test"
    elif actor_id in CREMA_SPLITS["val"]:
        split = "val"

    row = dict(meta)
    row.update({
        "video_path":     str(video_path),
        "video_exists":   video_path.exists(),
        "wav_path":       str(audio_path),
        "wav_exists":     audio_path.exists(),
        "audio_source_used": "wav",
        "audio_out":      str(audio_out),
        "frames_dir":     str(frames_d),
        "faces_dir":      str(faces_d),
        "alignment_path": str(align_p),
        "sample_log_dir": str(log_dir),
        "status":         "failed",
        "split":          split,
    })

    # ── Audio ──────────────────────────────────────────────────────────────
    src_audio = audio_path if audio_path.exists() else video_path
    if force or not audio_out.exists():
        ok = _run_ffmpeg(
            [ffmpeg, "-y", "-i", str(src_audio),
             "-ac", "1", "-ar", str(AUDIO_SR), str(audio_out)],
            log_dir / "audio_ffmpeg.log",
        )
        row["audio_convert_ok"] = ok
    else:
        row["audio_convert_ok"] = True

    if audio_out.exists():
        row["audio_out_exists"]    = True
        row["audio_out_size_bytes"] = audio_out.stat().st_size
        import torchaudio
        info = torchaudio.info(str(audio_out))
        row["audio_duration_sec"]  = info.num_frames / info.sample_rate
    else:
        row["audio_out_exists"]   = False
        row["audio_duration_sec"] = 0.0

    # ── Frames ─────────────────────────────────────────────────────────────
    if force or not any(frames_d.iterdir()):
        ok = _run_ffmpeg(
            [ffmpeg, "-y", "-i", str(video_path),
             "-vf", f"fps={TARGET_FPS}",
             str(frames_d / "frame_%06d.jpg")],
            log_dir / "frames_ffmpeg.log",
        )
        row["ffmpeg_frames_ok"] = ok
    else:
        row["ffmpeg_frames_ok"] = True

    frame_files = sorted(frames_d.glob("frame_*.jpg"))
    row["num_frames"] = len(frame_files)

    # ── Face detection + alignment ─────────────────────────────────────────
    alignment = []
    num_faces = 0
    fps = TARGET_FPS

    for i, fp in enumerate(frame_files):
        ts_start = i / fps
        ts_end   = (i + 1) / fps
        if force or not (faces_d / fp.name).exists():
            img = cv2.imread(str(fp))
            if img is None:
                alignment.append({
                    "sample_id": sid, "frame_idx": i,
                    "frame_path": str(fp), "face_path": str(faces_d / fp.name),
                    "timestamp_start_sec": ts_start, "timestamp_end_sec": ts_end,
                    "audio_start_sec": ts_start, "audio_end_sec": ts_end,
                    "bbox_x": 0, "bbox_y": 0, "bbox_w": 0, "bbox_h": 0,
                    "face_detected": False,
                })
                continue
            x, y, w, h, detected = _detect_face_bbox(img, detector)
            face_crop = _crop_and_resize(img, x, y, w, h)
            cv2.imwrite(str(faces_d / fp.name), face_crop)
            if detected:
                num_faces += 1
        else:
            x, y, w, h, detected = 0, 0, FACE_SIZE, FACE_SIZE, True
            num_faces += 1

        alignment.append({
            "sample_id": sid, "frame_idx": i,
            "frame_path":  str(fp), "face_path": str(faces_d / fp.name),
            "timestamp_start_sec": ts_start, "timestamp_end_sec": ts_end,
            "audio_start_sec": ts_start, "audio_end_sec": ts_end,
            "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h,
            "face_detected": detected,
        })

    if force or not align_p.exists():
        with open(align_p, "w") as f:
            json.dump(alignment, f)

    row["total_frames"]           = len(frame_files)
    row["total_face_frames"]      = num_faces
    row["alignment_len"]          = len(alignment)
    row["status"]                 = "ready" if row["audio_convert_ok"] and row["num_frames"] > 0 else "failed"
    return row


def preprocess_crema_d(raw_dir: Path, out_dir: Path, ffmpeg: str, detector, force: bool, max_workers: int = 8):
    video_root = raw_dir / "VideoFlash"
    audio_root = raw_dir / "AudioWAV"

    if not video_root.exists():
        log.error("CREMA-D video directory not found: %s", video_root)
        log.error("Download CREMA-D and place VideoFlash/ and AudioWAV/ under data/raw_data/crema-d-mirror/")
        return False

    video_files = sorted(video_root.glob("*.flv"))
    log.info("CREMA-D: found %d .flv files", len(video_files))

    samples = []
    for vp in video_files:
        meta = _parse_crema_stem(vp.stem)
        if meta is None:
            continue
        ap = audio_root / f"{vp.stem}.wav"
        samples.append((meta, vp, ap))

    log.info("CREMA-D: %d samples to process", len(samples))
    t0 = time.time()

    rows = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(process_crema_sample, m, v, a, out_dir, ffmpeg, detector, force): m["sample_id"]
            for m, v, a in samples
        }
        done = 0
        for fut in as_completed(futures):
            sid = futures[fut]
            try:
                rows.append(fut.result())
            except Exception as exc:
                log.warning("  %s — ERROR: %s", sid, exc)
            done += 1
            if done % 200 == 0:
                log.info("  CREMA-D progress: %d / %d", done, len(samples))

    _write_crema_metadata(rows, out_dir)
    log.info("CREMA-D done in %.0fs — %d / %d ready", time.time() - t0,
             sum(1 for r in rows if r["status"] == "ready"), len(rows))
    return True


def _write_crema_metadata(rows: list, out_dir: Path):
    meta_dir   = out_dir / "metadata"
    splits_dir = out_dir / "splits"
    meta_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_id", "actor_id", "sentence_code", "sentence_text",
        "emotion_code", "emotion", "level_code", "level",
        "video_path", "video_exists", "wav_path", "wav_exists",
        "audio_source_used", "audio_convert_ok",
        "audio_out", "audio_out_exists", "audio_out_size_bytes", "audio_duration_sec",
        "ffmpeg_frames_ok", "num_frames", "total_frames", "total_face_frames",
        "frames_dir", "faces_dir", "alignment_path", "alignment_len",
        "sample_log_dir", "status", "split",
    ]
    ready = [r for r in rows if r["status"] == "ready"]

    with open(meta_dir / "crema_d_metadata_full.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    with open(meta_dir / "crema_d_metadata_ready.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(ready)

    split_fields = ["sample_id", "actor_id"]
    for split_name in ("train", "val", "test"):
        split_rows = [r for r in ready if r["split"] == split_name]
        with open(splits_dir / f"{split_name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=split_fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(split_rows)
        log.info("  CREMA-D %s split: %d samples", split_name, len(split_rows))

    summary = {
        "base_dir":              str(RAW_ROOT / "crema-d-mirror"),
        "output_dir":            str(out_dir),
        "num_inventory_samples": len(rows),
        "num_processed_rows":    len(rows),
        "num_ready_samples":     len(ready),
        "num_failed_samples":    len(rows) - len(ready),
        "total_frames":          sum(r.get("total_frames", 0) for r in ready),
        "total_face_frames":     sum(r.get("total_face_frames", 0) for r in ready),
        "target_fps":            TARGET_FPS,
        "audio_sample_rate":     AUDIO_SR,
        "face_size":             FACE_SIZE,
        "max_workers":           8,
    }
    with open(meta_dir / "preprocessing_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def _already_done(out_dir: Path, meta_filename: str) -> bool:
    return (out_dir / "metadata" / meta_filename).exists()


def main():
    parser = argparse.ArgumentParser(description="Preprocess RAVDESS + CREMA-D raw data")
    parser.add_argument("--dataset", choices=["ravdess", "crema_d", "both"], default="both")
    parser.add_argument("--force",   action="store_true", help="Re-process even if output exists")
    parser.add_argument("--workers-ravdess", type=int, default=4)
    parser.add_argument("--workers-crema",   type=int, default=8)
    args = parser.parse_args()

    try:
        ffmpeg = _check_ffmpeg()
        log.info("ffmpeg: %s", ffmpeg)
    except RuntimeError as e:
        log.error("%s", e)
        sys.exit(1)

    try:
        detector = _load_face_detector()
        log.info("Face detector loaded (OpenCV Haar cascade)")
    except (ImportError, RuntimeError) as e:
        log.error("%s", e)
        sys.exit(1)

    if args.dataset in ("ravdess", "both"):
        raw  = RAW_ROOT / "ravdess"
        out  = DATA_ROOT / "ravdess"
        if not args.force and _already_done(out, "ravdess_metadata_full.csv"):
            log.info("RAVDESS already preprocessed — skipping (use --force to redo)")
        else:
            preprocess_ravdess(raw, out, ffmpeg, detector, args.force, args.workers_ravdess)

    if args.dataset in ("crema_d", "both"):
        raw  = RAW_ROOT / "crema-d-mirror"
        out  = DATA_ROOT / "crema_d"
        if not args.force and _already_done(out, "crema_d_metadata_full.csv"):
            log.info("CREMA-D already preprocessed — skipping (use --force to redo)")
        else:
            preprocess_crema_d(raw, out, ffmpeg, detector, args.force, args.workers_crema)

    log.info("Preprocessing complete.")


if __name__ == "__main__":
    main()
