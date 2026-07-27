from typing import List

EMOTION_DESCRIPTORS = {
    "angry": {
        "expression": "authentic anger with lowered and drawn-together brows, tight compressed lips, and a hard fixed stare",
        "anatomy": "strong corrugator supercilii contraction, upper eyelid tension, orbicularis oris compression, jaw tension without smiling",
        "lighting": "high-contrast side lighting that emphasizes brow and jaw tension",
    },
    "disgust": {
        "expression": "clear disgust with wrinkled nose, narrowed eyes, upper lip tension, and midface compression",
        "anatomy": "levator labii superioris alaeque nasi activation, procerus contraction, orbicularis oculi narrowing, compressed mouth region",
        "lighting": "neutral diffuse lighting with subtle shadow around the nose and upper lip",
    },
    "fear": {
        "expression": "convincing fear with raised brows, wide eyes, vertical mouth opening, and tense lips without smiling",
        "anatomy": "frontalis engagement, elevated upper eyelids, lower eyelid tension, jaw opening, mild platysma tension",
        "lighting": "cool soft lighting with shallow contrast to preserve eye aperture and brow shape",
    },
    "happy": {
        "expression": "genuine Duchenne smile with raised cheeks, softened lower eyelids, and lifted mouth corners",
        "anatomy": "zygomaticus major and orbicularis oculi co-activation, nasolabial fold deepening, elevated cheek fat pads",
        "lighting": "warm soft lighting with gentle frontal fill",
    },
    "neutral": {
        "expression": "relaxed neutral expression with balanced resting musculature",
        "anatomy": "minimal action unit activation, natural eyelid aperture, lips gently closed",
        "lighting": "balanced studio lighting for clean facial form visibility",
    },
    "sad": {
        "expression": "believable sadness with inner brow raise, downturned mouth corners, and subtle chin tension",
        "anatomy": "depressor anguli oris activation, inner brow lift, mild mentalis engagement, softened jaw posture",
        "lighting": "soft diffuse overcast-style lighting with cool shadow fill",
    },
}

GENDER_DESCRIPTORS = {
    "man": {
        "anatomy": "prominent brow ridge, broader jaw, defined zygomatic arch, slightly heavier neck structure, thicker skin appearance",
        "proportions": "broader lower face, wider facial frame, more angular silhouette",
    },
    "woman": {
        "anatomy": "smoother forehead contour, gentler mandible, higher cheek prominence, finer skin transitions, more graceful neck form",
        "proportions": "slightly narrower facial frame, softer jaw transitions, more oval overall silhouette",
    },
}

INTENSITY_DESCRIPTORS = {
    (0.0, 0.25): "subtle trace",
    (0.25, 0.50): "mild expression",
    (0.50, 0.75): "moderate expression",
    (0.75, 0.90): "strong expression",
    (0.90, 1.01): "peak expression",
}


def _intensity_label(intensity: float) -> str:
    for (lo, hi), label in INTENSITY_DESCRIPTORS.items():
        if lo <= intensity < hi:
            return label
    return "moderate expression"


class PromptBuilderService:
    def build(self, emotions: List[str], gender: str, intensity: float) -> str:
        intensity_label = _intensity_label(intensity)
        gender_info = GENDER_DESCRIPTORS[gender]

        if len(emotions) == 1 and emotions[0] == "neutral":
            emotion_desc = EMOTION_DESCRIPTORS["neutral"]["expression"]
            anatomy_note = EMOTION_DESCRIPTORS["neutral"]["anatomy"]
            lighting = EMOTION_DESCRIPTORS["neutral"]["lighting"]
        elif len(emotions) == 1:
            e = emotions[0]
            emotion_desc = EMOTION_DESCRIPTORS[e]["expression"]
            anatomy_note = EMOTION_DESCRIPTORS[e]["anatomy"]
            lighting = EMOTION_DESCRIPTORS[e]["lighting"]
        else:
            active = [e for e in emotions if e != "neutral"]
            blended_descs = [EMOTION_DESCRIPTORS[e]["expression"] for e in active]
            emotion_desc = f"blended emotional state combining {' and '.join(active)}: " + "; merged with ".join(blended_descs)
            anatomy_note = "; ".join(EMOTION_DESCRIPTORS[e]["anatomy"] for e in active)
            lighting = EMOTION_DESCRIPTORS[active[0]]["lighting"]

        prompt = (
            f"Photorealistic 3D rendered head of a {gender}, {intensity_label} of {emotion_desc}. "
            f"Facial anatomy: {anatomy_note}. "
            f"Gender morphology: {gender_info['anatomy']}. "
            f"Proportions: {gender_info['proportions']}. "
            f"Intensity level {intensity:.2f}/1.0 — "
            f"{'neutral baseline with zero expression displacement' if intensity < 0.05 else f'expression vector interpolated {intensity * 100:.0f}% from neutral toward target emotion'}. "
            f"Mesh quality: clean head topology, smooth manifold geometry, stable eyelid and mouth deformation, no self-intersections. "
            f"Rendering: {lighting}, subsurface scattering for skin translucency, physically based skin shading, realistic facial tension in brows, lids, nose, and mouth. "
            f"FLAME expression-space conditioning with anatomically separated emotion controls."
        )

        return prompt