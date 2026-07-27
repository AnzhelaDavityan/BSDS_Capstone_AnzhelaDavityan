import numpy as np
from typing import List

# We use a 14-dim AU vector that maps directly into _AU_TO_FLAME_EXPR rows.
# AU row → what it controls in FLAME (from empirical measurement):
#  0 → smile strong + cheek raise + slight eye squint (happy primary)
#  1 → smile strongest + cheek raise + slight eye squint (happy primary 2)
#  2 → asymmetric corner helper
#  3 → jaw open + frown corners (fear mouth open / disgust)
#  4 → eye WIDE OPEN + brow raise (fear/surprise primary)
#  5 → eye SQUINT + brow down + frown (angry primary / disgust squint)
#  6 → eye squint secondary + mild smile (disgust secondary)
#  7 → smile secondary + mild eye squint (happy tertiary)
#  8 → eye open + brow raise secondary (fear secondary)
#  9 → mouth corner DOWN + eye open (sad primary)
# 10 → mild mouth effect
# 11 → brow raise + frown corners + eye open (sad brow raise)
# 12 → eye open helper
# 13 → upper lid / brow area

EXPRESSION_DIM = 14

EMOTION_TARGETS = {
    "neutral": np.zeros(EXPRESSION_DIM, dtype=np.float32),

    # Happy: Duchenne smile — strong smile (dims 0,1), cheek raise (7), slight eye squint from smile is natural
    "happy": np.array([
        2.20,  # 0: strong smile + cheek
        2.40,  # 1: strongest smile + cheek
        0.00,  # 2: asymmetric (skip)
        0.00,  # 3: no jaw open
        0.00,  # 4: no eye wide (smile naturally squints)
       -0.40,  # 5: mild squint from smiling (negative = eye close = natural)
        0.00,  # 6: skip
        1.20,  # 7: smile secondary + cheek
        0.00,  # 8
        0.00,  # 9: no frown
        0.00,  # 10
        0.00,  # 11
        0.00,  # 12
        0.00,  # 13
    ], dtype=np.float32),

    # Sad: inner brow raise, downturned corners, slight jaw slack
    "sad": np.array([
        0.00,  # 0: no smile
        0.00,  # 1: no smile
        0.00,  # 2
        0.60,  # 3: slight jaw slack / corners down
        0.00,  # 4: no eye wide
        0.00,  # 5: no squint
        0.00,  # 6
        0.00,  # 7
        0.00,  # 8
        2.20,  # 9: lip corner DOWN strongly (sad primary)
        0.00,  # 10
        2.00,  # 11: brow raise + frown corners (sad oblique brow)
        0.80,  # 12: eye helper open
        0.60,  # 13
    ], dtype=np.float32),

    # Angry: brow lower + squint + lip press — no smile, hard stare
    "angry": np.array([
        0.00,  # 0: no smile
        0.00,  # 1: no smile
        0.00,  # 2
        0.00,  # 3: no jaw drop
        0.00,  # 4: no eye open (angry stare is narrow)
        2.40,  # 5: EYE SQUINT + brow down + frown — angry primary
        1.60,  # 6: eye squint secondary
       -0.40,  # 7: counter smile
        0.80,  # 8: brow raise slightly (corrugator tension)
       -0.60,  # 9: counter — no corner drop needed, squint handles it
        0.00,  # 10
        0.00,  # 11
        0.00,  # 12
        0.00,  # 13
    ], dtype=np.float32),

    # Fear: wide eyes + raised brows + open mouth + no smile
    "fear": np.array([
        0.00,  # 0: NO smile
        0.00,  # 1: NO smile
        0.00,  # 2
        1.80,  # 3: jaw open (mouth open wide for fear)
        2.40,  # 4: EYE WIDE OPEN + brow raise — fear primary (strongest)
       -0.20,  # 5: slight counter to any closing
        0.00,  # 6
        0.00,  # 7: no smile
        1.60,  # 8: eye open + brow raise secondary
        0.00,  # 9
        0.00,  # 10
        1.20,  # 11: brow raise + eye open (fear brow)
        1.20,  # 12: eye open helper
        0.80,  # 13
    ], dtype=np.float32),

    # Disgust: nose wrinkle + upper lip raise + eye squint + NO jaw drop
    "disgust": np.array([
        0.00,  # 0: no smile
        0.00,  # 1: no smile
        0.00,  # 2
        0.40,  # 3: slight upper lip / sneer (not full jaw open)
        0.00,  # 4: no eye open
        1.80,  # 5: eye SQUINT + brow down (disgust narrows)
        2.00,  # 6: eye squint secondary
        0.00,  # 7
        0.40,  # 8: mild brow raise (disgust has some brow tension)
        0.60,  # 9: mild corner down
        0.00,  # 10
        0.00,  # 11
        0.00,  # 12
        0.00,  # 13
    ], dtype=np.float32),
}


def _intensity_scale(x: float, emotion: str) -> float:
    """Map intensity 0-1 to expression scale with natural feel.
    Uses x^1.6 so low intensities stay near-zero and full intensity saturates."""
    x = float(np.clip(x, 0.0, 1.0))
    # Steeper exponent = more dead-zone at low intensity
    exponents = {"happy": 2.2, "angry": 2.3, "disgust": 2.3, "fear": 2.1, "sad": 2.4}
    return x ** exponents.get(emotion, 1.6)


class EmotionConditionService:
    def _blend_targets(self, emotions: list) -> np.ndarray:
        if len(emotions) == 1:
            return EMOTION_TARGETS[emotions[0]].copy().astype(np.float32)
        weights = np.array([1.0] + [0.65] * (len(emotions) - 1), dtype=np.float32)
        weights /= weights.sum()
        stacked = np.stack([EMOTION_TARGETS[e] for e in emotions], axis=0)
        return (stacked * weights[:, None]).sum(axis=0)

    def compute_expression_vector(self, emotions: list, intensity: float) -> np.ndarray:
        active = [e for e in emotions if e in EMOTION_TARGETS and e != "neutral"]
        if not active:
            return np.zeros(EXPRESSION_DIM, dtype=np.float32)

        base = self._blend_targets(active)
        scale = float(np.mean([_intensity_scale(intensity, e) for e in active]))

        out = base * scale
        out = np.clip(out, -2.4, 2.4)
        return out.astype(np.float32)
