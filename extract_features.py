"""
extract_features.py
───────────────────
Runs neural encoders over the preprocessed data/data/ files and saves feature
caches to data/features/.  Must be run after preprocess_data.py.

Feature directories produced:
  data/features/
  ├── wav2vec2_combined/       facebook/wav2vec2-base audio embeddings  (T'×768 per sample)
  ├── wav2vec2_normalized/     same, per-feature StandardScaler applied
  ├── resnet18_video_combined/ ResNet18 face-frame embeddings            (N_frames×512 per sample)
  ├── resnet18_normalized/     same, per-feature StandardScaler applied
  ├── facial_motion_combined/  consecutive ResNet18 frame-diff vectors  (T-1×512 per sample)
  ├── combined_crema_ravdess/  concatenated hand-crafted sequential feats (seq × 1280 per sample)
  └── emodiffhead/             mel-spectrogram patches + bbox expression proxy

Each directory contains:
  X_{train,val,test}_*.joblib   feature arrays (list of numpy arrays)
  y_{train,val,test}.npy        integer labels
  dataset_{train,val,test}.npy  dataset name per sample ('ravdess' / 'crema_d')
  label_encoder.joblib          sklearn LabelEncoder

Usage:
  python extract_features.py                        # all feature sets
  python extract_features.py --feature wav2vec2
  python extract_features.py --feature resnet18
  python extract_features.py --feature facial_motion
  python extract_features.py --feature combined
  python extract_features.py --feature emodiffhead
  python extract_features.py --force                # recompute even if cached
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ROOT      = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "data"
FEAT_ROOT = ROOT / "data" / "features"

SAMPLE_RATE       = 16_000
MAX_AUDIO_SEC     = 4.0
MAX_AUDIO_SAMPLES = int(MAX_AUDIO_SEC * SAMPLE_RATE)   # 64 000
N_FRAMES          = 8
IMG_SIZE          = 112
IMG_MEAN          = [0.485, 0.456, 0.406]
IMG_STD           = [0.229, 0.224, 0.225]

LABEL_TO_IDX = {
    "angry": 0, "disgust": 1, "fearful": 2,
    "happy": 3, "neutral": 4, "sad": 5,
}
RAVDESS_EMOTION_MAP = {
    "neutral": "neutral", "happy": "happy", "sad": "sad",
    "angry": "angry", "fearful": "fearful", "disgust": "disgust",
    "calm": None, "surprised": None,
}


# ══════════════════════════════════════════════════════════════════════════════
# Metadata loading
# ══════════════════════════════════════════════════════════════════════════════

def _fix_path(p: str, dataset_root: Path, anchor: str) -> Path:
    path = Path(str(p))
    if path.exists():
        return path
    s = str(p)
    needle = f"/{anchor}/"
    idx = s.rfind(needle)
    if idx != -1:
        return dataset_root / s[idx + len(needle):]
    return path


def load_metadata():
    """Return combined DataFrame with columns: sample_id, label, split, audio_path, faces_dir, dataset."""
    import pandas as pd

    frames = []

    crema_meta = DATA_ROOT / "crema_d" / "metadata" / "crema_d_metadata_ready.csv"
    if crema_meta.exists():
        df = pd.read_csv(crema_meta)
        df = df[df["status"] == "ready"].copy()
        df["label"]      = df["emotion"].map(LABEL_TO_IDX)
        df               = df.dropna(subset=["label"]).reset_index(drop=True)
        df["label"]      = df["label"].astype(int)
        crema_root       = DATA_ROOT / "crema_d"
        df["audio_path"] = df["audio_out"].apply(
            lambda p: str(_fix_path(p, crema_root, "crema_d")))
        df["faces_dir"]  = df["faces_dir"].apply(
            lambda p: str(_fix_path(p, crema_root, "crema_d")))
        df["dataset"]    = "crema_d"
        frames.append(df[["sample_id", "label", "split", "audio_path", "faces_dir", "dataset"]])
    else:
        log.warning("CREMA-D metadata not found at %s — run preprocess_data.py first", crema_meta)

    ravdess_meta = DATA_ROOT / "ravdess" / "metadata" / "ravdess_metadata_full.csv"
    if ravdess_meta.exists():
        df = pd.read_csv(ravdess_meta)
        df = df[df["status"] == "ready_av"].copy()
        df["emotion_mapped"] = df["emotion"].map(RAVDESS_EMOTION_MAP)
        df = df[df["emotion_mapped"].notna()].copy()
        df["label"]      = df["emotion_mapped"].map(LABEL_TO_IDX).astype(int)
        ravdess_root     = DATA_ROOT / "ravdess"
        df["audio_path"] = df["audio_out"].apply(
            lambda p: str(_fix_path(p, ravdess_root, "ravdess")))
        df["faces_dir"]  = df["faces_dir"].apply(
            lambda p: str(_fix_path(p, ravdess_root, "ravdess")))
        df               = df.drop_duplicates(subset="sample_id").reset_index(drop=True)
        df["dataset"]    = "ravdess"
        frames.append(df[["sample_id", "label", "split", "audio_path", "faces_dir", "dataset"]])
    else:
        log.warning("RAVDESS metadata not found at %s — run preprocess_data.py first", ravdess_meta)

    if not frames:
        log.error("No metadata found. Run preprocess_data.py before extract_features.py.")
        sys.exit(1)

    import pandas as pd
    combined = pd.concat(frames, ignore_index=True)
    log.info("Loaded metadata: %d samples total (%s)",
             len(combined), combined["split"].value_counts().to_dict())
    return combined


# ══════════════════════════════════════════════════════════════════════════════
# Audio loading helper
# ══════════════════════════════════════════════════════════════════════════════

def _load_audio(audio_path: str) -> np.ndarray:
    """Load audio, resample to 16 kHz mono, truncate/pad to MAX_AUDIO_SAMPLES."""
    import torchaudio
    import torch
    waveform, sr = torchaudio.load(audio_path)
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
    waveform = waveform.mean(0, keepdim=True)               # mono
    n = waveform.shape[1]
    if n > MAX_AUDIO_SAMPLES:
        waveform = waveform[:, :MAX_AUDIO_SAMPLES]
    elif n < MAX_AUDIO_SAMPLES:
        waveform = torch.nn.functional.pad(waveform, (0, MAX_AUDIO_SAMPLES - n))
    return waveform.squeeze(0).numpy()                       # (64000,)


# ══════════════════════════════════════════════════════════════════════════════
# Frame loading helper
# ══════════════════════════════════════════════════════════════════════════════

def _load_frames(faces_dir: str, n_frames: int = N_FRAMES) -> np.ndarray:
    """Sample n_frames uniformly from faces_dir; return (N, H, W, 3) uint8."""
    from PIL import Image
    faces_dir = Path(faces_dir)
    files = sorted(faces_dir.glob("frame_*.jpg"))
    if not files:
        return np.zeros((n_frames, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    if len(files) >= n_frames:
        idxs = np.linspace(0, len(files) - 1, n_frames, dtype=int)
        chosen = [files[i] for i in idxs]
    else:
        chosen = files * (n_frames // len(files) + 1)
        chosen = chosen[:n_frames]
    frames = []
    for fp in chosen:
        img = Image.open(fp).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        frames.append(np.array(img))
    return np.stack(frames)                                  # (N, H, W, 3)


def _load_all_frames(faces_dir: str) -> np.ndarray:
    """Load ALL frames from faces_dir; return (T, H, W, 3) uint8."""
    from PIL import Image
    faces_dir = Path(faces_dir)
    files = sorted(faces_dir.glob("frame_*.jpg"))
    if not files:
        return np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    frames = []
    for fp in files:
        img = Image.open(fp).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        frames.append(np.array(img))
    return np.stack(frames)


def _frames_to_tensor(frames_np: np.ndarray) -> "torch.Tensor":
    """(T, H, W, 3) uint8 → (T, 3, H, W) float32 normalized tensor."""
    import torch
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMG_MEAN, std=IMG_STD),
    ])
    from PIL import Image
    tensors = [tf(Image.fromarray(f)) for f in frames_np]
    return torch.stack(tensors)                              # (T, 3, H, W)


# ══════════════════════════════════════════════════════════════════════════════
# Wav2Vec2 features
# ══════════════════════════════════════════════════════════════════════════════

def extract_wav2vec2(df, out_dir: Path, device: str, batch_size: int = 32, force: bool = False):
    """Encode all audio with wav2vec2-base; save per-split .joblib files."""
    import torch
    import joblib
    from transformers import Wav2Vec2Model, Wav2Vec2Processor
    from tqdm import tqdm

    out_dir.mkdir(parents=True, exist_ok=True)
    sentinel = out_dir / "X_train_wav2vec2.joblib"
    if not force and sentinel.exists():
        log.info("wav2vec2 features already exist — skipping (use --force to redo)")
        return

    log.info("Loading facebook/wav2vec2-base …")
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
    model     = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(device).eval()

    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder().fit(list(LABEL_TO_IDX.keys()))
    joblib.dump(le, out_dir / "label_encoder.joblib")

    for split in ("train", "val", "test"):
        sdf = df[df["split"] == split].reset_index(drop=True)
        feats, labels, datasets = [], [], []

        for start in tqdm(range(0, len(sdf), batch_size), desc=f"wav2vec2 {split}"):
            batch = sdf.iloc[start: start + batch_size]
            waves = []
            for _, row in batch.iterrows():
                try:
                    w = _load_audio(row["audio_path"])
                except Exception:
                    w = np.zeros(MAX_AUDIO_SAMPLES, dtype=np.float32)
                waves.append(w)

            inputs = processor(
                waves, sampling_rate=SAMPLE_RATE,
                return_tensors="pt", padding=True,
            ).input_values.to(device)

            with torch.no_grad():
                hidden = model(inputs).last_hidden_state   # (B, T', 768)

            for i, (_, row) in enumerate(batch.iterrows()):
                feats.append(hidden[i].cpu().numpy().astype(np.float16))
                labels.append(row["label"])
                datasets.append(row["dataset"])

        joblib.dump(feats, out_dir / f"X_{split}_wav2vec2.joblib")
        np.save(out_dir / f"y_{split}.npy",       np.array(labels,   dtype=np.int64))
        np.save(out_dir / f"dataset_{split}.npy", np.array(datasets, dtype=object))
        log.info("  wav2vec2 %s: %d samples", split, len(feats))

    log.info("wav2vec2 features saved → %s", out_dir)


# ══════════════════════════════════════════════════════════════════════════════
# ResNet18 features
# ══════════════════════════════════════════════════════════════════════════════

def extract_resnet18(df, out_dir: Path, device: str, batch_size: int = 16, force: bool = False):
    """Encode face-frame sequences with ResNet18; save per-split .joblib files."""
    import torch
    import joblib
    from torchvision import models
    from tqdm import tqdm

    out_dir.mkdir(parents=True, exist_ok=True)
    sentinel = out_dir / "X_train_resnet18.joblib"
    if not force and sentinel.exists():
        log.info("resnet18 features already exist — skipping")
        return

    log.info("Loading ResNet18 …")
    backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    encoder  = torch.nn.Sequential(*list(backbone.children())[:-1])  # → (B, 512, 1, 1)
    encoder  = encoder.to(device).eval()

    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder().fit(list(LABEL_TO_IDX.keys()))
    joblib.dump(le, out_dir / "label_encoder.joblib")

    for split in ("train", "val", "test"):
        sdf = df[df["split"] == split].reset_index(drop=True)
        feats, labels, datasets = [], [], []

        for _, row in tqdm(sdf.iterrows(), total=len(sdf), desc=f"resnet18 {split}"):
            try:
                frames_np = _load_frames(row["faces_dir"], n_frames=N_FRAMES)
                frame_t   = _frames_to_tensor(frames_np).to(device)   # (N, 3, H, W)
            except Exception:
                frame_t = torch.zeros(N_FRAMES, 3, IMG_SIZE, IMG_SIZE, device=device)

            with torch.no_grad():
                out = encoder(frame_t).squeeze(-1).squeeze(-1)         # (N, 512)
            feats.append(out.cpu().numpy().astype(np.float16))
            labels.append(row["label"])
            datasets.append(row["dataset"])

        joblib.dump(feats, out_dir / f"X_{split}_resnet18.joblib")
        np.save(out_dir / f"y_{split}.npy",       np.array(labels,   dtype=np.int64))
        np.save(out_dir / f"dataset_{split}.npy", np.array(datasets, dtype=object))
        log.info("  resnet18 %s: %d samples", split, len(feats))

    log.info("resnet18 features saved → %s", out_dir)


# ══════════════════════════════════════════════════════════════════════════════
# Facial motion features  (consecutive ResNet18 frame differences)
# ══════════════════════════════════════════════════════════════════════════════

def extract_facial_motion(df, out_dir: Path, device: str, force: bool = False):
    """
    For each sample: encode ALL face frames with ResNet18, compute consecutive
    differences → shape (T-1, 512).  Captures per-frame motion velocity.
    """
    import torch
    import joblib
    from torchvision import models
    from tqdm import tqdm

    out_dir.mkdir(parents=True, exist_ok=True)
    sentinel = out_dir / "X_train_facial_motion.joblib"
    if not force and sentinel.exists():
        log.info("facial_motion features already exist — skipping")
        return

    log.info("Loading ResNet18 for facial motion …")
    backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    encoder  = torch.nn.Sequential(*list(backbone.children())[:-1])
    encoder  = encoder.to(device).eval()

    for split in ("train", "val", "test"):
        sdf = df[df["split"] == split].reset_index(drop=True)
        feats, labels, sample_ids, datasets = [], [], [], []

        for _, row in tqdm(sdf.iterrows(), total=len(sdf), desc=f"facial_motion {split}"):
            try:
                frames_np = _load_all_frames(row["faces_dir"])         # (T, H, W, 3)
                frame_t   = _frames_to_tensor(frames_np).to(device)    # (T, 3, H, W)
            except Exception:
                frame_t = torch.zeros(2, 3, IMG_SIZE, IMG_SIZE, device=device)

            with torch.no_grad():
                enc = encoder(frame_t).squeeze(-1).squeeze(-1)         # (T, 512)

            if enc.shape[0] < 2:
                enc = enc.repeat(2, 1)
            motion = (enc[1:] - enc[:-1]).cpu().numpy().astype(np.float32)  # (T-1, 512)
            feats.append(motion)
            labels.append(row["label"])
            sample_ids.append(row["sample_id"])
            datasets.append(row["dataset"])

        joblib.dump(feats, out_dir / f"X_{split}_facial_motion.joblib")
        np.save(out_dir / f"y_{split}_facial_motion.npy",       np.array(labels,     dtype=np.int64))
        np.save(out_dir / f"sample_ids_{split}_facial_motion.npy", np.array(sample_ids, dtype=object))
        np.save(out_dir / f"dataset_{split}.npy",                np.array(datasets,  dtype=object))
        log.info("  facial_motion %s: %d samples", split, len(feats))

    log.info("facial_motion features saved → %s", out_dir)


# ══════════════════════════════════════════════════════════════════════════════
# Combined sequential features  (wav2vec2 mean-pool + ResNet18 mean-pool)
# ══════════════════════════════════════════════════════════════════════════════

def create_combined_features(
    wav2vec2_dir: Path,
    resnet18_dir: Path,
    out_dir: Path,
    df,
    force: bool = False,
):
    """
    Concatenate mean-pooled wav2vec2 (768-d) + mean-pooled ResNet18 (512-d)
    into a fixed-dim vector per sample → sequential X_{split}_seq.joblib.
    """
    import joblib

    out_dir.mkdir(parents=True, exist_ok=True)
    sentinel = out_dir / "X_train_seq.joblib"
    if not force and sentinel.exists():
        log.info("combined_crema_ravdess features already exist — skipping")
        return

    w2_train = wav2vec2_dir / "X_train_wav2vec2.joblib"
    r18_train = resnet18_dir / "X_train_resnet18.joblib"
    if not w2_train.exists() or not r18_train.exists():
        log.warning("wav2vec2 or resnet18 features missing — skipping combined")
        return

    for split in ("train", "val", "test"):
        try:
            Xa = joblib.load(wav2vec2_dir  / f"X_{split}_wav2vec2.joblib")
            Xv = joblib.load(resnet18_dir  / f"X_{split}_resnet18.joblib")
        except FileNotFoundError as e:
            log.warning("  %s — skipping combined: %s", split, e)
            continue

        seqs = []
        for a, v in zip(Xa, Xv):
            a_pool = a.astype(np.float32).mean(axis=0)   # (768,)
            v_pool = v.astype(np.float32).mean(axis=0)   # (512,)
            seqs.append(np.concatenate([a_pool, v_pool])[np.newaxis, :])  # (1, 1280)

        joblib.dump(seqs, out_dir / f"X_{split}_seq.joblib")
        shutil.copy(wav2vec2_dir / f"y_{split}.npy",       out_dir / f"y_{split}.npy")
        shutil.copy(wav2vec2_dir / f"dataset_{split}.npy", out_dir / f"dataset_{split}.npy")
        log.info("  combined %s: %d samples", split, len(seqs))

    shutil.copy(wav2vec2_dir / "label_encoder.joblib", out_dir / "label_encoder_seq.joblib")
    log.info("combined features saved → %s", out_dir)


# ══════════════════════════════════════════════════════════════════════════════
# Normalization
# ══════════════════════════════════════════════════════════════════════════════

def normalize_features(in_dir: Path, out_dir: Path, key: str, force: bool = False):
    """
    Fit StandardScaler on train split, transform all splits.
    key: 'wav2vec2' or 'resnet18'
    """
    import joblib
    from sklearn.preprocessing import StandardScaler

    out_dir.mkdir(parents=True, exist_ok=True)
    sentinel = out_dir / f"X_train_{key}.joblib"
    if not force and sentinel.exists():
        log.info("%s_normalized features already exist — skipping", key)
        return

    train_f = in_dir / f"X_train_{key}.joblib"
    if not train_f.exists():
        log.warning("Source features missing: %s — skipping normalization", train_f)
        return

    X_train = joblib.load(train_f)
    X_train_2d = np.vstack([x.astype(np.float32).reshape(1, -1) for x in X_train])

    scaler = StandardScaler()
    scaler.fit(X_train_2d)
    joblib.dump(scaler, out_dir / "scaler.joblib")

    for split in ("train", "val", "test"):
        src = in_dir / f"X_{split}_{key}.joblib"
        if not src.exists():
            continue
        X = joblib.load(src)
        X_norm = []
        for x in X:
            x_f = x.astype(np.float32)
            orig_shape = x_f.shape
            x_2d = x_f.reshape(1, -1)
            x_scaled = scaler.transform(x_2d).reshape(orig_shape)
            X_norm.append(x_scaled.astype(np.float32))
        joblib.dump(X_norm, out_dir / f"X_{split}_{key}.joblib")

        for suffix in (f"y_{split}.npy", f"dataset_{split}.npy"):
            src_np = in_dir / suffix
            if src_np.exists():
                shutil.copy(src_np, out_dir / suffix)

        log.info("  normalized %s %s: %d samples", key, split, len(X_norm))

    for fn in ("label_encoder.joblib",):
        src_f = in_dir / fn
        if src_f.exists():
            shutil.copy(src_f, out_dir / fn)

    log.info("%s_normalized features saved → %s", key, out_dir)


# ══════════════════════════════════════════════════════════════════════════════
# EmodiffHead features  (mel-spectrogram + bbox-area expression proxy)
# ══════════════════════════════════════════════════════════════════════════════

def extract_emodiffhead(df, out_dir: Path, device: str, force: bool = False):
    """
    mel_train.joblib      : mel-spectrogram (128 × T_mel) per sample
    expr_train.joblib     : normalised bbox area per frame  (T_frames,)
    frame_paths_train.joblib : list of face frame path lists per sample
    """
    import joblib
    import torchaudio
    import torchaudio.transforms as T_transforms

    out_dir.mkdir(parents=True, exist_ok=True)
    sentinel = out_dir / "mel_train.joblib"
    if not force and sentinel.exists():
        log.info("emodiffhead features already exist — skipping")
        return

    mel_transform = T_transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=400, hop_length=160, n_mels=128,
    ).to(device)

    for split in ("train", "val", "test"):
        sdf = df[df["split"] == split].reset_index(drop=True)
        mels, exprs, frame_paths_all = [], [], []

        for _, row in sdf.iterrows():
            # Mel spectrogram
            try:
                import torch
                w = torch.tensor(_load_audio(row["audio_path"]),
                                 dtype=torch.float32).unsqueeze(0).to(device)
                mel = mel_transform(w).squeeze(0).cpu().numpy()   # (128, T_mel)
            except Exception:
                mel = np.zeros((128, 100), dtype=np.float32)
            mels.append(mel)

            # Expression proxy: normalised bbox area per frame (from alignment JSON)
            faces_dir = Path(row["faces_dir"])
            dataset   = row["dataset"]
            sample_id = row["sample_id"]
            align_p   = (DATA_ROOT / dataset / "alignment" / f"{sample_id}.json")
            expr_seq  = []
            fp_list   = []
            if align_p.exists():
                import json
                with open(align_p) as f:
                    frames = json.load(f)
                for fr in frames:
                    area = fr.get("bbox_w", 0) * fr.get("bbox_h", 0)
                    expr_seq.append(float(area))
                    fp_list.append(fr.get("face_path", ""))
            else:
                fp_list = [str(p) for p in sorted(faces_dir.glob("frame_*.jpg"))]
                expr_seq = [float(FACE_SIZE * FACE_SIZE)] * len(fp_list)

            if expr_seq:
                arr = np.array(expr_seq, dtype=np.float32)
                arr /= (arr.max() + 1e-8)
            else:
                arr = np.zeros(1, dtype=np.float32)
            exprs.append(arr)
            frame_paths_all.append(fp_list)

        joblib.dump(mels,           out_dir / f"mel_{split}.joblib")
        joblib.dump(exprs,          out_dir / f"expr_{split}.joblib")
        joblib.dump(frame_paths_all, out_dir / f"frame_paths_{split}.joblib")
        log.info("  emodiffhead %s: %d samples", split, len(mels))

    log.info("emodiffhead features saved → %s", out_dir)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

import shutil   # needed by combined/normalize helpers above


def main():
    parser = argparse.ArgumentParser(description="Extract neural features for all training scripts")
    parser.add_argument(
        "--feature",
        choices=["all", "wav2vec2", "resnet18", "facial_motion", "combined", "emodiffhead"],
        default="all",
    )
    parser.add_argument("--force",      action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device",     default="")
    args = parser.parse_args()

    import torch
    if args.device:
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    log.info("Using device: %s", device)

    df = load_metadata()

    run_all   = args.feature == "all"
    feat      = args.feature

    w2_dir    = FEAT_ROOT / "wav2vec2_combined"
    r18_dir   = FEAT_ROOT / "resnet18_video_combined"
    fm_dir    = FEAT_ROOT / "facial_motion_combined"
    comb_dir  = FEAT_ROOT / "combined_crema_ravdess"
    w2n_dir   = FEAT_ROOT / "wav2vec2_normalized"
    r18n_dir  = FEAT_ROOT / "resnet18_normalized"
    emo_dir   = FEAT_ROOT / "emodiffhead"

    if run_all or feat == "wav2vec2":
        extract_wav2vec2(df, w2_dir, device, args.batch_size, args.force)
        normalize_features(w2_dir, w2n_dir, "wav2vec2", args.force)

    if run_all or feat == "resnet18":
        extract_resnet18(df, r18_dir, device, args.batch_size // 2, args.force)
        normalize_features(r18_dir, r18n_dir, "resnet18", args.force)

    if run_all or feat == "facial_motion":
        extract_facial_motion(df, fm_dir, device, args.force)

    if run_all or feat == "combined":
        create_combined_features(w2_dir, r18_dir, comb_dir, df, args.force)

    if run_all or feat == "emodiffhead":
        extract_emodiffhead(df, emo_dir, device, args.force)

    log.info("Feature extraction complete.")


if __name__ == "__main__":
    main()
