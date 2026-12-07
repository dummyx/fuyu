"""Canonical VRM 1.0 Normalized Humanoid specification (VRMC_vrm & VRMC_vrm_animation).

All skeletal poses in Fuyu are defined in the VRM 1.0 Normalized Rest Pose:
- Right-handed coordinate system: +Y is up, +Z is forward facing the camera,
  +X is the avatar's left, and -X is the avatar's right.
- Every normalized bone has identity rotation [0, 0, 0, 1] in the standard T-pose.
"""

from __future__ import annotations

from dataclasses import dataclass

# Haru-4B native duplex clock & VRM motion frame rate
HARU_SAMPLE_RATE: int = 24000
HARU_FRAME_SAMPLES: int = 3200
HARU_FRAME_RATE_HZ: float = 7.5  # 133.333... ms per tick
VRM_SUBFRAMES_PER_TICK: int = 4
VRM_FRAME_RATE_HZ: float = HARU_FRAME_RATE_HZ * VRM_SUBFRAMES_PER_TICK  # 30.0 Hz

# VRM 1.0 Emotion Expression Presets (VRMC_vrm VRMExpressionPresetName)
EMOTION_PRESETS: tuple[str, ...] = (
    "happy",
    "angry",
    "sad",
    "relaxed",
    "surprised",
)

# VRM 1.0 Lip-Sync Viseme Presets
VISEME_PRESETS: tuple[str, ...] = (
    "aa",
    "ih",
    "ou",
    "ee",
    "oh",
)

# VRM 1.0 Ocular Expression Presets (excluding lookUp/Down/Left/Right which use lookAt in VRMA)
OCULAR_PRESETS: tuple[str, ...] = (
    "blink",
    "blinkLeft",
    "blinkRight",
)

ALL_VRM_EXPRESSIONS: tuple[str, ...] = EMOTION_PRESETS + VISEME_PRESETS + OCULAR_PRESETS

# VRM 0.x compatibility mapping (VRM 1.0 preset -> VRM 0.x BlendShapePreset)
VRM1_TO_VRM0_EXPRESSION: dict[str, str] = {
    "happy": "joy",
    "angry": "angry",
    "sad": "sorrow",
    "relaxed": "fun",
    "surprised": "surprised",
    "aa": "a",
    "ih": "i",
    "ou": "u",
    "ee": "e",
    "oh": "o",
    "blink": "blink",
    "blinkLeft": "blink_l",
    "blinkRight": "blink_r",
}

# Semantic Communicative Acts (full-duplex listening + speaking + interruption)
ACT_TAGS: tuple[str, ...] = (
    "listen_idle",
    "nod_backchannel",
    "nod_emphatic",
    "head_tilt_curious",
    "lean_in",
    "react_surprised",
    "beat_subtle",
    "beat_emphatic",
    "open_palms_explain",
    "point_self",
    "point_forward",
    "shrug",
    "wave",
    "bow",
    "shake_head_no",
    "think_hand_chin",
    "interrupt_yield",
)

ACT_TAG_TO_IDX: dict[str, int] = {tag: idx for idx, tag in enumerate(ACT_TAGS)}

# Canonical parent hierarchy for VRM 1.0 Humanoid bones (topologically sorted)
VRM_BONE_PARENTS: dict[str, str | None] = {
    # Torso & Head
    "hips": None,
    "spine": "hips",
    "chest": "spine",
    "upperChest": "chest",
    "neck": "upperChest",
    "head": "neck",
    # Left Arm
    "leftShoulder": "upperChest",
    "leftUpperArm": "leftShoulder",
    "leftLowerArm": "leftUpperArm",
    "leftHand": "leftLowerArm",
    # Right Arm
    "rightShoulder": "upperChest",
    "rightUpperArm": "rightShoulder",
    "rightLowerArm": "rightUpperArm",
    "rightHand": "rightLowerArm",
    # Left Leg
    "leftUpperLeg": "hips",
    "leftLowerLeg": "leftUpperLeg",
    "leftFoot": "leftLowerLeg",
    "leftToes": "leftFoot",
    # Right Leg
    "rightUpperLeg": "hips",
    "rightLowerLeg": "rightUpperLeg",
    "rightFoot": "rightLowerLeg",
    "rightToes": "rightFoot",
    # Left Hand Fingers
    "leftThumbMetacarpal": "leftHand",
    "leftThumbProximal": "leftThumbMetacarpal",
    "leftThumbDistal": "leftThumbProximal",
    "leftIndexProximal": "leftHand",
    "leftIndexIntermediate": "leftIndexProximal",
    "leftIndexDistal": "leftIndexIntermediate",
    "leftMiddleProximal": "leftHand",
    "leftMiddleIntermediate": "leftMiddleProximal",
    "leftMiddleDistal": "leftMiddleIntermediate",
    "leftRingProximal": "leftHand",
    "leftRingIntermediate": "leftRingProximal",
    "leftRingDistal": "leftRingIntermediate",
    "leftLittleProximal": "leftHand",
    "leftLittleIntermediate": "leftLittleProximal",
    "leftLittleDistal": "leftLittleIntermediate",
    # Right Hand Fingers
    "rightThumbMetacarpal": "rightHand",
    "rightThumbProximal": "rightThumbMetacarpal",
    "rightThumbDistal": "rightThumbProximal",
    "rightIndexProximal": "rightHand",
    "rightIndexIntermediate": "rightIndexProximal",
    "rightIndexDistal": "rightIndexIntermediate",
    "rightMiddleProximal": "rightHand",
    "rightMiddleIntermediate": "rightMiddleProximal",
    "rightMiddleDistal": "rightMiddleIntermediate",
    "rightRingProximal": "rightHand",
    "rightRingIntermediate": "rightRingProximal",
    "rightRingDistal": "rightRingIntermediate",
    "rightLittleProximal": "rightHand",
    "rightLittleIntermediate": "rightLittleProximal",
    "rightLittleDistal": "rightLittleIntermediate",
}

# Canonical VRM 1.0 T-pose local translation offsets (meters, ~1.65 m reference humanoid, +Y up, +Z forward, +X avatar left)
VRM_TPOSE_OFFSETS: dict[str, tuple[float, float, float]] = {
    "hips": (0.0, 0.92, 0.0),
    "spine": (0.0, 0.10, 0.0),
    "chest": (0.0, 0.14, 0.0),
    "upperChest": (0.0, 0.14, 0.0),
    "neck": (0.0, 0.13, 0.0),
    "head": (0.0, 0.09, 0.0),
    # Left arm (+X)
    "leftShoulder": (0.06, 0.09, 0.0),
    "leftUpperArm": (0.11, 0.0, 0.0),
    "leftLowerArm": (0.26, 0.0, 0.0),
    "leftHand": (0.24, 0.0, 0.0),
    # Right arm (-X)
    "rightShoulder": (-0.06, 0.09, 0.0),
    "rightUpperArm": (-0.11, 0.0, 0.0),
    "rightLowerArm": (-0.26, 0.0, 0.0),
    "rightHand": (-0.24, 0.0, 0.0),
    # Left leg (+X, -Y)
    "leftUpperLeg": (0.09, -0.04, 0.0),
    "leftLowerLeg": (0.0, -0.41, 0.0),
    "leftFoot": (0.0, -0.40, 0.0),
    "leftToes": (0.0, -0.07, 0.12),
    # Right leg (-X, -Y)
    "rightUpperLeg": (-0.09, -0.04, 0.0),
    "rightLowerLeg": (0.0, -0.41, 0.0),
    "rightFoot": (0.0, -0.40, 0.0),
    "rightToes": (0.0, -0.07, 0.12),
    # Left fingers
    "leftThumbMetacarpal": (0.03, -0.01, 0.03),
    "leftThumbProximal": (0.03, 0.0, 0.02),
    "leftThumbDistal": (0.025, 0.0, 0.01),
    "leftIndexProximal": (0.08, 0.0, 0.025),
    "leftIndexIntermediate": (0.035, 0.0, 0.0),
    "leftIndexDistal": (0.025, 0.0, 0.0),
    "leftMiddleProximal": (0.085, 0.0, 0.005),
    "leftMiddleIntermediate": (0.04, 0.0, 0.0),
    "leftMiddleDistal": (0.025, 0.0, 0.0),
    "leftRingProximal": (0.08, 0.0, -0.015),
    "leftRingIntermediate": (0.035, 0.0, 0.0),
    "leftRingDistal": (0.025, 0.0, 0.0),
    "leftLittleProximal": (0.075, 0.0, -0.035),
    "leftLittleIntermediate": (0.028, 0.0, 0.0),
    "leftLittleDistal": (0.022, 0.0, 0.0),
    # Right fingers
    "rightThumbMetacarpal": (-0.03, -0.01, 0.03),
    "rightThumbProximal": (-0.03, 0.0, 0.02),
    "rightThumbDistal": (-0.025, 0.0, 0.01),
    "rightIndexProximal": (-0.08, 0.0, 0.025),
    "rightIndexIntermediate": (-0.035, 0.0, 0.0),
    "rightIndexDistal": (-0.025, 0.0, 0.0),
    "rightMiddleProximal": (-0.085, 0.0, 0.005),
    "rightMiddleIntermediate": (-0.04, 0.0, 0.0),
    "rightMiddleDistal": (-0.025, 0.0, 0.0),
    "rightRingProximal": (-0.08, 0.0, -0.015),
    "rightRingIntermediate": (-0.035, 0.0, 0.0),
    "rightRingDistal": (-0.025, 0.0, 0.0),
    "rightLittleProximal": (-0.075, 0.0, -0.035),
    "rightLittleIntermediate": (-0.028, 0.0, 0.0),
    "rightLittleDistal": (-0.022, 0.0, 0.0),
}

# Profile 1: Upper-body + head + proximal hand curl (22 bones; default conversational VRM)
UPPER_BODY_22_BONES: tuple[str, ...] = (
    "hips",
    "spine",
    "chest",
    "upperChest",
    "neck",
    "head",
    "leftShoulder",
    "leftUpperArm",
    "leftLowerArm",
    "leftHand",
    "rightShoulder",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
    "leftThumbProximal",
    "leftIndexProximal",
    "leftMiddleProximal",
    "leftRingProximal",
    "rightThumbProximal",
    "rightIndexProximal",
    "rightMiddleProximal",
    "rightRingProximal",
)

# Profile 2: Full VRM 1.0 Humanoid skeleton (52 bones)
FULL_BODY_52_BONES: tuple[str, ...] = tuple(VRM_BONE_PARENTS.keys())


@dataclass(frozen=True)
class VRMProfile:
    """Configuration for a VRM Humanoid bone subset and tensor layout."""

    name: str
    bones: tuple[str, ...]
    include_hips_position: bool = True
    include_foot_contact: bool = False

    @property
    def num_bones(self) -> int:
        return len(self.bones)

    @property
    def frame_dim(self) -> int:
        """Per-frame continuous motion vector size:
        - num_bones * 6 (continuous 6D rotations)
        - + 3 (hips delta position, if enabled)
        - + 2 (foot contact logits, if enabled)
        """
        dim = self.num_bones * 6
        if self.include_hips_position:
            dim += 3
        if self.include_foot_contact:
            dim += 2
        return dim

    def bone_index(self, bone_name: str) -> int:
        return self.bones.index(bone_name)

    def parent_indices(self) -> list[int]:
        """Return parent index within this profile (-1 for root / parent outside profile)."""
        idx_map = {name: i for i, name in enumerate(self.bones)}
        parents: list[int] = []
        for bone in self.bones:
            parent = VRM_BONE_PARENTS[bone]
            while parent is not None and parent not in idx_map:
                parent = VRM_BONE_PARENTS[parent]
            parents.append(idx_map[parent] if parent is not None else -1)
        return parents

    def tpose_offsets(self) -> list[tuple[float, float, float]]:
        """Return canonical local T-pose offsets relative to the profile parent."""
        idx_map = {name: i for i, name in enumerate(self.bones)}
        offsets: list[tuple[float, float, float]] = []
        for bone in self.bones:
            ox, oy, oz = VRM_TPOSE_OFFSETS[bone]
            parent = VRM_BONE_PARENTS[bone]
            # Accumulate skipped intermediate offsets (e.g. thumbMetacarpal in upper_body_22)
            while parent is not None and parent not in idx_map:
                px, py, pz = VRM_TPOSE_OFFSETS[parent]
                ox += px
                oy += py
                oz += pz
                parent = VRM_BONE_PARENTS[parent]
            offsets.append((ox, oy, oz))
        return offsets


_PROFILES: dict[str, VRMProfile] = {
    "upper_body_22": VRMProfile(
        name="upper_body_22",
        bones=UPPER_BODY_22_BONES,
        include_hips_position=True,
        include_foot_contact=False,
    ),
    "full_body_52": VRMProfile(
        name="full_body_52",
        bones=FULL_BODY_52_BONES,
        include_hips_position=True,
        include_foot_contact=True,
    ),
}


def get_vrm_profile(name: str = "upper_body_22") -> VRMProfile:
    if name not in _PROFILES:
        raise ValueError(f"Unknown VRM profile '{name}'. Choose from {sorted(_PROFILES)}.")
    return _PROFILES[name]
