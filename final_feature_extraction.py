"""
final_feature_extraction.py
===========================
Canonical preprocessing and feature extraction for CREMA-D + RAVDESS emotion recognition.

This module is imported by every model in experiment_models2/.  All models share:
  - identical data loading, path fixing, label mapping
  - identical audio pipeline  (wav2vec2-base, 4 s, 64 k samples)
  - identical visual pipeline (EfficientNet-B0, 8 frames, 112×112)
  - identical cross-modal attention fusion (gated + 4-head self-attn, dim=256)
  - identical classifier head  (256→128→6)

Training components (loss, schedule, augmentation, SWA …) live in each model file.

Validated results on CREMA-D + RAVDESS combined test set (1300 samples):
  mm_combined v1  →  test acc 83.3 %  macro-F1 83.4 %
  mm_combined v2  →  test acc 83.2 %  macro-F1 83.5 %
  best_model2     →  test acc 82.5 %  macro-F1 82.5 %
"""

import random
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as AT
import torchvision.transforms as VT
from PIL import Image
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

try:
    from transformers import Wav2Vec2Model
    HAS_WAV2VEC2 = True
except ImportError:
    HAS_WAV2VEC2 = False

warnings.filterwarnings('ignore')

# ─── Constants ────────────────────────────────────────────────────────────────

EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad']
LABEL_TO_IDX   = {e: i for i, e in enumerate(EMOTION_LABELS)}
IDX_TO_LABEL   = {i: e for i, e in enumerate(EMOTION_LABELS)}
NUM_CLASSES    = len(EMOTION_LABELS)

# RAVDESS maps 8 emotion codes → our 6-class set (calm and surprised are excluded)
RAVDESS_EMOTION_MAP = {
    'neutral':   'neutral',
    'calm':      None,
    'happy':     'happy',
    'sad':       'sad',
    'angry':     'angry',
    'fearful':   'fear',
    'disgust':   'disgust',
    'surprised': None,
}

PROJECT_ROOT = Path(__file__).resolve().parent
CREMA_ROOT   = PROJECT_ROOT / "data/data/crema_d"
RAVDESS_ROOT = PROJECT_ROOT / "data/data/ravdess"

# ─── Audio constants ──────────────────────────────────────────────────────────
SAMPLE_RATE       = 16_000
MAX_AUDIO_SEC     = 4.0
MAX_AUDIO_SAMPLES = int(MAX_AUDIO_SEC * SAMPLE_RATE)   # 64 000

# ─── Visual constants ─────────────────────────────────────────────────────────
N_FRAMES   = 8
IMG_SIZE   = 112
IMG_MEAN   = [0.485, 0.456, 0.406]
IMG_STD    = [0.229, 0.224, 0.225]

# ─── Model dims ───────────────────────────────────────────────────────────────
AUDIO_DIM  = 256   # wav2vec2 projection output
VISUAL_DIM = 256   # EfficientNet-B0 + BiGRU projection output
FUSION_DIM = 256   # cross-modal attention dim
GRU_HIDDEN = 512
GRU_LAYERS = 2


# ═══════════════════════════════════════════════════════════════════════════════
# 1. PATH UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def _rebase_path(p: str, dataset_root: Path, anchor: str) -> Path:
    path = Path(str(p))
    if path.exists():
        return path
    s = str(p)
    needle = f"/{anchor}/"
    idx = s.rfind(needle)
    if idx != -1:
        return dataset_root / s[idx + len(needle):]
    return path


def _fix_crema_path(p: str) -> Path:
    return _rebase_path(p, CREMA_ROOT, "crema_d")


def _fix_ravdess_path(p: str) -> Path:
    return _rebase_path(p, RAVDESS_ROOT, "ravdess")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. METADATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def load_crema_metadata(crema_root: Path = CREMA_ROOT) -> pd.DataFrame:
    """
    Load CREMA-D metadata CSV, keep only 'ready' samples, map emotion strings
    to integer labels, and return a standardised DataFrame.

    Columns returned: sample_id, label, split, audio_path, faces_dir, dataset
    """
    df = pd.read_csv(crema_root / 'metadata' / 'crema_d_metadata_ready.csv')
    df = df[df['status'] == 'ready'].reset_index(drop=True)
    df['label']      = df['emotion'].map(LABEL_TO_IDX)
    df               = df.dropna(subset=['label']).reset_index(drop=True)
    df['label']      = df['label'].astype(int)
    df['audio_path'] = df['audio_out'].apply(_fix_crema_path)
    df['faces_dir']  = df['faces_dir'].apply(_fix_crema_path)
    df['dataset']    = 'crema_d'
    return df[['sample_id', 'label', 'split', 'audio_path', 'faces_dir', 'dataset']]


def load_ravdess_metadata(ravdess_root: Path = RAVDESS_ROOT) -> pd.DataFrame:
    """
    Load RAVDESS metadata CSV.
    - Keep only samples with status 'ready_av' (audio+video both available).
    - Drop 'calm' and 'surprised' (no equivalent CREMA-D class).
    - Fix macOS absolute paths to Linux paths.
    - De-duplicate by sample_id (metadata can have per-frame rows).

    Columns returned: sample_id, label, split, audio_path, faces_dir, dataset
    """
    df = pd.read_csv(ravdess_root / 'metadata' / 'ravdess_metadata_full.csv')
    df = df[df['status'] == 'ready_av'].reset_index(drop=True)
    df['emotion_mapped'] = df['emotion'].map(RAVDESS_EMOTION_MAP)
    df = df[df['emotion_mapped'].notna()].reset_index(drop=True)
    df['label']      = df['emotion_mapped'].map(LABEL_TO_IDX).astype(int)
    df['audio_path'] = df['audio_out'].apply(_fix_ravdess_path)
    df['faces_dir']  = df['faces_dir'].apply(_fix_ravdess_path)
    df['dataset']    = 'ravdess'
    df = df.drop_duplicates(subset='sample_id').reset_index(drop=True)
    return df[['sample_id', 'label', 'split', 'audio_path', 'faces_dir', 'dataset']]


def load_combined_metadata(
    crema_root: Path = CREMA_ROOT,
    ravdess_root: Path = RAVDESS_ROOT,
) -> pd.DataFrame:
    """Concatenate CREMA-D and RAVDESS metadata into a single DataFrame."""
    return pd.concat(
        [load_crema_metadata(crema_root), load_ravdess_metadata(ravdess_root)],
        ignore_index=True,
    )


def validate_paths(df: pd.DataFrame, logger=None) -> pd.DataFrame:
    """Drop rows whose audio_path or faces_dir does not exist on disk."""
    mask    = df['audio_path'].apply(lambda p: p.exists()) & \
              df['faces_dir'].apply(lambda p: p.exists())
    dropped = (~mask).sum()
    if dropped > 0:
        msg = f"Dropped {dropped} samples due to missing files"
        if logger:
            logger.warning(msg)
        else:
            print(f"WARNING: {msg}")
    return df[mask].reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. VISUAL TRANSFORMS
# ═══════════════════════════════════════════════════════════════════════════════

def get_visual_transforms(split: str, img_size: int = IMG_SIZE) -> VT.Compose:
    """
    Training split:
      RandomHorizontalFlip → ColorJitter → RandomGrayscale → RandomRotation
      → Resize → ToTensor → Normalize(ImageNet) → RandomErasing

    Val / test split:
      Resize → ToTensor → Normalize(ImageNet)

    Parameters validated across all Gen-2 models:
      img_size=112, brightness/contrast=0.3, saturation=0.2, hue=0.05,
      grayscale_p=0.05, rotation=10°, erasing_p=0.1
    """
    if split == 'train':
        return VT.Compose([
            VT.RandomHorizontalFlip(p=0.5),
            VT.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            VT.RandomGrayscale(p=0.05),
            VT.RandomRotation(degrees=10),
            VT.Resize((img_size, img_size)),
            VT.ToTensor(),
            VT.Normalize(mean=IMG_MEAN, std=IMG_STD),
            VT.RandomErasing(p=0.1, scale=(0.02, 0.08)),
        ])
    return VT.Compose([
        VT.Resize((img_size, img_size)),
        VT.ToTensor(),
        VT.Normalize(mean=IMG_MEAN, std=IMG_STD),
    ])


# ═══════════════════════════════════════════════════════════════════════════════
# 4. DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class CombinedDataset(Dataset):
    """
    Loads paired audio + face-frame clips for one split ('train', 'val', 'test').

    Audio pipeline:
      torchaudio.load → mono → resample to 16 kHz → truncate/pad to 64 000 samples
      → clamp to [-1, 1]

    Visual pipeline:
      glob faces_dir for *.jpg (fallback *.png) → uniform-sample N_FRAMES indices
      → apply get_visual_transforms(split) per frame → stack to (T, 3, H, W)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        split: str,
        n_frames: int       = N_FRAMES,
        max_audio_samples: int = MAX_AUDIO_SAMPLES,
        sample_rate: int    = SAMPLE_RATE,
    ):
        self.df                = df.reset_index(drop=True)
        self.split             = split
        self.n_frames          = n_frames
        self.max_audio_samples = max_audio_samples
        self.sample_rate       = sample_rate
        self.visual_transform  = get_visual_transforms(split)

    def __len__(self) -> int:
        return len(self.df)

    def _load_audio(self, audio_path: Path) -> torch.Tensor:
        try:
            waveform, sr = torchaudio.load(str(audio_path))
        except Exception:
            return torch.zeros(self.max_audio_samples)
        if waveform.shape[0] > 1:                          # stereo → mono
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            waveform = AT.Resample(orig_freq=sr, new_freq=self.sample_rate)(waveform)
        waveform = waveform.squeeze(0)
        n = waveform.shape[0]
        if n >= self.max_audio_samples:
            waveform = waveform[:self.max_audio_samples]
        else:
            waveform = F.pad(waveform, (0, self.max_audio_samples - n))
        return waveform.clamp(-1.0, 1.0)

    def _load_frames(self, faces_dir: Path) -> torch.Tensor:
        blank = torch.zeros(self.n_frames, 3, IMG_SIZE, IMG_SIZE)
        try:
            frame_paths = sorted(faces_dir.glob('*.jpg')) or sorted(faces_dir.glob('*.png'))
        except Exception:
            return blank
        if not frame_paths:
            return blank
        total = len(frame_paths)
        if total >= self.n_frames:
            indices = np.linspace(0, total - 1, self.n_frames, dtype=int).tolist()
        else:
            indices = list(range(total)) + [total - 1] * (self.n_frames - total)
        frames = []
        for i in indices:
            try:
                img = Image.open(str(frame_paths[i])).convert('RGB')
                frames.append(self.visual_transform(img))
            except Exception:
                frames.append(torch.zeros(3, IMG_SIZE, IMG_SIZE))
        return torch.stack(frames, dim=0)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        return {
            'audio':     self._load_audio(row['audio_path']),
            'frames':    self._load_frames(row['faces_dir']),
            'label':     torch.tensor(int(row['label']), dtype=torch.long),
            'sample_id': str(row['sample_id']),
        }


def collate_fn(batch: List[Dict]) -> Dict[str, Any]:
    return {
        'audio':     torch.stack([b['audio']  for b in batch]),
        'frames':    torch.stack([b['frames'] for b in batch]),
        'label':     torch.stack([b['label']  for b in batch]),
        'sample_id': [b['sample_id'] for b in batch],
    }


def build_weighted_sampler(df: pd.DataFrame) -> WeightedRandomSampler:
    """Over-sample rare classes so each class appears equally often per epoch."""
    counts   = df['label'].value_counts().sort_index()
    sample_w = df['label'].map(1.0 / counts).values.astype(float)
    return WeightedRandomSampler(weights=sample_w, num_samples=len(sample_w), replacement=True)


def build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = 8,
    num_workers: int = 4,
    use_weighted_sampler: bool = True,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Construct train / val / test DataLoaders with canonical settings."""
    max_audio = MAX_AUDIO_SAMPLES
    train_ds = CombinedDataset(train_df, 'train', N_FRAMES, max_audio)
    val_ds   = CombinedDataset(val_df,   'val',   N_FRAMES, max_audio)
    test_ds  = CombinedDataset(test_df,  'test',  N_FRAMES, max_audio)

    kw = dict(collate_fn=collate_fn, pin_memory=pin_memory,
              num_workers=num_workers, persistent_workers=(num_workers > 0))

    if use_weighted_sampler:
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  sampler=build_weighted_sampler(train_df), **kw)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **kw)

    val_loader  = DataLoader(val_ds,  batch_size=batch_size, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, **kw)
    return train_loader, val_loader, test_loader


# ═══════════════════════════════════════════════════════════════════════════════
# 5. AUDIO ENCODER  —  wav2vec2-base
# ═══════════════════════════════════════════════════════════════════════════════

class AudioEncoder(nn.Module):
    """
    Wav2Vec2-base audio encoder.

    Forward pass:
      waveform (B, 64000) → wav2vec2-base → last_hidden_state (B, T', 768)
      → mean over time  → (B, 768)
      → Linear(768→512) → GELU → Dropout → Linear(512→256) → LayerNorm
      → audio_feat (B, 256)

    Notes:
      - gradient_checkpointing_enable() reduces VRAM by ~30 % at a small speed cost.
      - All parameters are always registered in the optimizer (even when frozen)
        so that AdamW second-moment buffers exist before unfreeze; prevents NaN.
    """

    def __init__(self, out_dim: int = AUDIO_DIM, dropout: float = 0.3,
                 freeze: bool = False):
        super().__init__()
        if not HAS_WAV2VEC2:
            raise ImportError("transformers package required: pip install transformers")
        self.backbone = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base')
        self.backbone.gradient_checkpointing_enable()
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.proj = nn.Sequential(
            nn.Linear(768, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, out_dim), nn.LayerNorm(out_dim),
        )

    def freeze_backbone(self, freeze: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = not freeze

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform: (B, 64000)
        hidden = self.backbone(
            input_values=waveform,
            output_hidden_states=False,
        ).last_hidden_state                  # (B, T', 768)
        pooled = hidden.mean(dim=1)          # (B, 768)
        return self.proj(pooled)             # (B, out_dim)


# ═══════════════════════════════════════════════════════════════════════════════
# 6. VISUAL ENCODER  —  EfficientNet-B0 + BiGRU
# ═══════════════════════════════════════════════════════════════════════════════

class VisualEncoder(nn.Module):
    """
    EfficientNet-B0 frame encoder followed by a bidirectional GRU.

    Forward pass:
      frames (B, 8, 3, 112, 112)
      → reshape to (B*8, 3, 112, 112)
      → EfficientNet-B0 (classifier removed) → (B*8, 1280)
      → reshape to (B, 8, 1280) → LayerNorm → Dropout
      → BiGRU(1280, hidden=512, layers=2) → mean over time → (B, 1024)
      → Linear(1024→512) → GELU → Dropout → Linear(512→256) → LayerNorm
      → visual_feat (B, 256)

    Notes:
      - reshape() used instead of view() to handle non-contiguous tensors
        that arise after SWA model wrapping.
      - gradient_checkpoint applied per frame batch during training to save VRAM.
    """

    def __init__(self, out_dim: int = VISUAL_DIM, gru_hidden: int = GRU_HIDDEN,
                 gru_layers: int = GRU_LAYERS, dropout: float = 0.3,
                 freeze: bool = False):
        super().__init__()
        backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.cnn_out_dim = backbone.classifier[1].in_features  # 1280
        backbone.classifier = nn.Identity()
        self.cnn = backbone
        if freeze:
            for p in self.cnn.parameters():
                p.requires_grad = False
        self.frame_dropout = nn.Dropout(dropout * 0.5)
        self.frame_norm    = nn.LayerNorm(self.cnn_out_dim)
        self.gru = nn.GRU(
            input_size=self.cnn_out_dim, hidden_size=gru_hidden,
            num_layers=gru_layers, batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.proj = nn.Sequential(
            nn.Linear(gru_hidden * 2, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, out_dim), nn.LayerNorm(out_dim),
        )

    def freeze_backbone(self, freeze: bool) -> None:
        for p in self.cnn.parameters():
            p.requires_grad = not freeze

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = frames.shape
        flat = frames.reshape(B * T, C, H, W)                   # (B*T, C, H, W)
        if self.training:
            feats = grad_checkpoint(self.cnn, flat, use_reentrant=False)
        else:
            feats = self.cnn(flat)
        feats = feats.reshape(B, T, -1)                          # (B, T, 1280)
        feats = self.frame_norm(self.frame_dropout(feats))
        gru_out, _ = self.gru(feats)                             # (B, T, 1024)
        return self.proj(gru_out.mean(dim=1))                    # (B, out_dim)


# ═══════════════════════════════════════════════════════════════════════════════
# 7. FUSION  —  Gated Cross-Modal Attention
# ═══════════════════════════════════════════════════════════════════════════════

class CrossModalAttentionFusion(nn.Module):
    """
    Gated cross-modal attention fusion.

    Forward pass:
      audio_feat (B, 256), visual_feat (B, 256)
      → concatenate → (B, 512)
      → gate_a = Sigmoid(Linear(512→256))  [audio gate]
      → gate_v = Sigmoid(Linear(512→256))  [visual gate]
      → a_proj = LayerNorm(gate_a ⊙ Linear_a(audio_feat))
      → v_proj = LayerNorm(gate_v ⊙ Linear_v(visual_feat))
      → seq = stack([a_proj, v_proj], dim=1)    # (B, 2, 256)
      → MultiheadAttention(4 heads) + residual + LayerNorm
      → reshape → (B, 512) → FFN → LayerNorm → (B, 256)
      → fused (B, 256)

    The gating learns to suppress a modality when it is uninformative
    (e.g. occluded face or noisy audio) before cross-attention.
    """

    def __init__(self, audio_dim: int = AUDIO_DIM, visual_dim: int = VISUAL_DIM,
                 fusion_dim: int = FUSION_DIM, dropout: float = 0.3,
                 n_heads: int = 4):
        super().__init__()
        self.audio_proj  = nn.Linear(audio_dim,  fusion_dim)
        self.visual_proj = nn.Linear(visual_dim, fusion_dim)
        self.gate_a = nn.Sequential(nn.Linear(audio_dim + visual_dim, fusion_dim), nn.Sigmoid())
        self.gate_v = nn.Sequential(nn.Linear(audio_dim + visual_dim, fusion_dim), nn.Sigmoid())
        self.attn   = nn.MultiheadAttention(
            embed_dim=fusion_dim, num_heads=n_heads,
            dropout=dropout, batch_first=True,
        )
        self.norm1 = nn.LayerNorm(fusion_dim)
        self.norm2 = nn.LayerNorm(fusion_dim * 2)
        self.ffn   = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim), nn.GELU(),
            nn.Dropout(dropout), nn.LayerNorm(fusion_dim),
        )

    def forward(self, audio_feat: torch.Tensor, visual_feat: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([audio_feat, visual_feat], dim=-1)          # (B, 512)
        a_proj   = self.norm1(self.gate_a(combined) * self.audio_proj(audio_feat))
        v_proj   = self.norm1(self.gate_v(combined) * self.visual_proj(visual_feat))
        seq      = torch.stack([a_proj, v_proj], dim=1)                  # (B, 2, 256)
        attn_out, _ = self.attn(seq, seq, seq)
        fused    = self.norm2((attn_out + seq).reshape(seq.shape[0], -1))  # (B, 512)
        return self.ffn(fused)                                             # (B, 256)


# ═══════════════════════════════════════════════════════════════════════════════
# 8. FULL MODEL
# ═══════════════════════════════════════════════════════════════════════════════

class MultimodalEmotionModel(nn.Module):
    """
    Complete multimodal emotion recognition model.

    Architecture:
      AudioEncoder  (wav2vec2-base → 256-d)
      VisualEncoder (EfficientNet-B0 + BiGRU → 256-d)
      CrossModalAttentionFusion (256+256 → 256-d)
      Classifier: Linear(256→128) → GELU → Dropout → Linear(128→6)

    The classifier head is Xavier-initialised; pretrained backbone weights
    are left at their pretrained values and fine-tuned with a lower LR.
    """

    def __init__(self, dropout: float = 0.5,
                 freeze_audio: bool = False, freeze_visual: bool = False):
        super().__init__()
        self.audio_encoder  = AudioEncoder(
            out_dim=AUDIO_DIM, dropout=dropout, freeze=freeze_audio)
        self.visual_encoder = VisualEncoder(
            out_dim=VISUAL_DIM, gru_hidden=GRU_HIDDEN, gru_layers=GRU_LAYERS,
            dropout=dropout, freeze=freeze_visual)
        self.fusion = CrossModalAttentionFusion(
            audio_dim=AUDIO_DIM, visual_dim=VISUAL_DIM,
            fusion_dim=FUSION_DIM, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(FUSION_DIM, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, NUM_CLASSES),
        )
        self._init_head()

    def _init_head(self) -> None:
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if 'audio_encoder.backbone' not in name and 'visual_encoder.cnn' not in name:
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def freeze_audio(self, freeze: bool) -> None:
        self.audio_encoder.freeze_backbone(freeze)

    def freeze_visual(self, freeze: bool) -> None:
        self.visual_encoder.freeze_backbone(freeze)

    def forward(self, audio: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        a = self.audio_encoder(audio)
        v = self.visual_encoder(frames)
        return self.classifier(self.fusion(a, v))


# ═══════════════════════════════════════════════════════════════════════════════
# 9. OPTIMIZER (NaN-safe)
# ═══════════════════════════════════════════════════════════════════════════════

def build_optimizer(
    model: nn.Module,
    lr: float = 3e-4,
    backbone_lr: float = 1e-5,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """
    Two-group AdamW: backbone params at backbone_lr, everything else at lr.

    All parameters are always registered (including currently-frozen ones).
    This ensures AdamW second-moment buffers exist before backbone unfreeze,
    preventing the NaN-loss spike observed when frozen params are excluded.
    """
    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        if 'audio_encoder.backbone' in name or 'visual_encoder.cnn' in name:
            backbone_params.append(param)
        else:
            head_params.append(param)
    return torch.optim.AdamW(
        [{'params': head_params,     'lr': lr},
         {'params': backbone_params, 'lr': backbone_lr}],
        weight_decay=weight_decay,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 10. SHARED UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def compute_class_weights(df: pd.DataFrame, device: torch.device) -> torch.Tensor:
    """Inverse-frequency class weights, normalised so they sum to NUM_CLASSES."""
    counts  = df['label'].value_counts().sort_index()
    weights = len(df) / (NUM_CLASSES * counts.values.astype(float))
    weights = weights / weights.sum() * NUM_CLASSES
    return torch.tensor(weights, dtype=torch.float32, device=device)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def mixup_batch(
    audio: torch.Tensor,
    frames: torch.Tensor,
    labels: torch.Tensor,
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Mixup data augmentation.  Returns mixed audio, mixed frames,
    label_a, label_b, and lambda so the caller can compute the mixed loss.
    """
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(audio.size(0), device=audio.device)
    return (
        lam * audio  + (1 - lam) * audio[idx],
        lam * frames + (1 - lam) * frames[idx],
        labels, labels[idx], lam,
    )


def mixup_criterion(criterion, logits, labels_a, labels_b, lam):
    return lam * criterion(logits, labels_a) + (1 - lam) * criterion(logits, labels_b)


# ─── quick self-test ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    import logging
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    log = logging.getLogger()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info(f"Device: {device}")

    log.info("Loading metadata …")
    df = load_combined_metadata()
    df = validate_paths(df)
    log.info(f"  Total valid samples : {len(df)}")
    log.info(f"  Train / val / test  : "
             f"{(df['split']=='train').sum()} / "
             f"{(df['split']=='val').sum()} / "
             f"{(df['split']=='test').sum()}")
    log.info(f"  CREMA-D / RAVDESS   : "
             f"{(df['dataset']=='crema_d').sum()} / "
             f"{(df['dataset']=='ravdess').sum()}")

    log.info("Building model …")
    model = MultimodalEmotionModel(dropout=0.5).to(device)
    total = sum(p.numel() for p in model.parameters())
    log.info(f"  Parameters: {total:,}")

    log.info("Forward pass smoke-test …")
    audio  = torch.randn(2, MAX_AUDIO_SAMPLES, device=device)
    frames = torch.randn(2, N_FRAMES, 3, IMG_SIZE, IMG_SIZE, device=device)
    with torch.no_grad():
        out = model(audio, frames)
    log.info(f"  Output shape: {out.shape}  (expected (2, 6))")
    assert out.shape == (2, NUM_CLASSES), f"Shape mismatch: {out.shape}"
    log.info("All checks passed.")
