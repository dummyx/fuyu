"""Deterministic retargeting from SMPL-X / FLAME (e.g., BEAT2, Seamless Interaction) to VRM 1.0.

SMPL-X shares the same right-handed +Y up, +Z forward, +X avatar-left T-pose convention as
VRM 1.0 (`VRMC_vrm`), making local joint rotations directly transferable after mapping joint
indices, aligning median root yaw to `+Z`, and extracting real FK foot contact labels.
"""

from __future__ import annotations

import numpy as np
import torch

from fuyu.vrm.kinematics import (
    forward_kinematics,
    identity_rot6d,
    matrix_to_rot6d,
    pack_motion_vector,
    rot6d_to_matrix,
    unpack_motion_vector,
)
from fuyu.vrm.spec import EMOTION_PRESETS, VRM_FRAME_RATE_HZ, VRMProfile, get_vrm_profile

# Standard SMPL-X 55-joint index -> VRM 1.0 Humanoid bone name
SMPLX_TO_VRM_JOINT_IDX: dict[str, int] = {
    "hips": 0,
    "leftUpperLeg": 1,
    "rightUpperLeg": 2,
    "spine": 3,
    "leftLowerLeg": 4,
    "rightLowerLeg": 5,
    "chest": 6,
    "leftFoot": 7,
    "rightFoot": 8,
    "upperChest": 9,
    "leftToes": 10,
    "rightToes": 11,
    "neck": 12,
    "leftShoulder": 13,
    "rightShoulder": 14,
    "head": 15,
    "leftUpperArm": 16,
    "rightUpperArm": 17,
    "leftLowerArm": 18,
    "rightLowerArm": 19,
    "leftHand": 20,
    "rightHand": 21,
    # Left fingers (SMPL-X indices 25..39: index, middle, pinky, ring, thumb)
    "leftIndexProximal": 25,
    "leftIndexIntermediate": 26,
    "leftIndexDistal": 27,
    "leftMiddleProximal": 28,
    "leftMiddleIntermediate": 29,
    "leftMiddleDistal": 30,
    "leftLittleProximal": 31,
    "leftLittleIntermediate": 32,
    "leftLittleDistal": 33,
    "leftRingProximal": 34,
    "leftRingIntermediate": 35,
    "leftRingDistal": 36,
    "leftThumbMetacarpal": 37,
    "leftThumbProximal": 38,
    "leftThumbDistal": 39,
    # Right fingers (SMPL-X indices 40..54)
    "rightIndexProximal": 40,
    "rightIndexIntermediate": 41,
    "rightIndexDistal": 42,
    "rightMiddleProximal": 43,
    "rightMiddleIntermediate": 44,
    "rightMiddleDistal": 45,
    "rightLittleProximal": 46,
    "rightLittleIntermediate": 47,
    "rightLittleDistal": 48,
    "rightRingProximal": 49,
    "rightRingIntermediate": 50,
    "rightRingDistal": 51,
    "rightThumbMetacarpal": 52,
    "rightThumbProximal": 53,
    "rightThumbDistal": 54,
}


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula: convert axis-angle `(..., 3)` (radians) to `(..., 3, 3)` rotation matrices."""
    theta = torch.linalg.norm(axis_angle, dim=-1, keepdim=True)
    small = theta < 1e-6
    safe_theta = torch.where(small, torch.ones_like(theta), theta)
    axis = axis_angle / safe_theta

    x, y, z = axis.unbind(dim=-1)
    zero = torch.zeros_like(x)
    K = torch.stack(
        (
            torch.stack((zero, -z, y), dim=-1),
            torch.stack((z, zero, -x), dim=-1),
            torch.stack((-y, x, zero), dim=-1),
        ),
        dim=-2,
    )

    sin_t = torch.sin(theta).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1)
    eye = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype).expand_as(K)
    rot = eye + sin_t * K + (1.0 - cos_t) * torch.matmul(K, K)
    return torch.where(small.unsqueeze(-1), eye, rot)


def clamp_upper_body_hips_delta(hips_delta: torch.Tensor) -> torch.Tensor:
    """Smoothly soft-clamp upper-body hips drift to `±0.12 m` XZ and `±0.06 m` Y via `tanh`."""
    limits = torch.tensor([0.12, 0.06, 0.12], device=hips_delta.device, dtype=hips_delta.dtype)
    return limits * torch.tanh(hips_delta / limits)


def compute_foot_contact_labels(
    local_rot_mats: torch.Tensor,
    profile: VRMProfile,
    hips_delta_pos: torch.Tensor | None = None,
    fps: float = VRM_FRAME_RATE_HZ,
    vel_thresh_mps: float = 0.18,
    height_margin_m: float = 0.06,
) -> torch.Tensor:
    """Compute binary `[left_contact, right_contact]` labels `(T, 2)` from VRM FK foot speed & height."""
    num_frames = local_rot_mats.shape[0]
    device = local_rot_mats.device
    dtype = local_rot_mats.dtype

    required = ("leftFoot", "leftToes", "rightFoot", "rightToes")
    if num_frames == 0 or not all(b in profile.bones for b in required):
        return torch.ones((num_frames, 2), device=device, dtype=dtype)

    joints = forward_kinematics(local_rot_mats, profile, hips_delta_pos=hips_delta_pos)  # (T, J, 3)
    lf_pos = 0.5 * (
        joints[:, profile.bone_index("leftFoot")] + joints[:, profile.bone_index("leftToes")]
    )
    rf_pos = 0.5 * (
        joints[:, profile.bone_index("rightFoot")] + joints[:, profile.bone_index("rightToes")]
    )

    contacts = []
    for foot_pos in (lf_pos, rf_pos):
        if num_frames >= 2:
            vel = torch.linalg.norm(foot_pos[1:] - foot_pos[:-1], dim=-1) * float(fps)
            speed = torch.cat((vel[:1], vel), dim=0)
        else:
            speed = torch.zeros((num_frames,), device=device, dtype=dtype)

        y = foot_pos[:, 1]
        floor_y = torch.quantile(y, 0.05) if num_frames >= 4 else y.min()
        raw = ((speed < vel_thresh_mps) & (y <= floor_y + height_margin_m)).to(dtype)

        # 3-frame temporal majority filter to suppress single-frame mocap flickers
        if num_frames >= 3:
            padded = torch.cat((raw[:1], raw, raw[-1:]), dim=0)
            stacked = torch.stack((padded[:-2], padded[1:-1], padded[2:]), dim=-1)
            raw = (stacked.sum(dim=-1) >= 2.0).to(dtype)
        contacts.append(raw)

    return torch.stack(contacts, dim=-1)


def slice_motion_profile(
    motion_30hz: torch.Tensor,
    src_profile_name: str,
    dst_profile_name: str,
    clamp_upper_body_hips: bool = True,
) -> torch.Tensor:
    """Slice a cached motion tensor (e.g. `full_body_52` -> `upper_body_22`) on the fly."""
    if src_profile_name == dst_profile_name:
        if dst_profile_name == "upper_body_22" and clamp_upper_body_hips:
            profile = get_vrm_profile(dst_profile_name)
            r6, hips, fc = unpack_motion_vector(motion_30hz, profile)
            if hips is not None:
                hips = clamp_upper_body_hips_delta(hips)
            return pack_motion_vector(r6, profile, hips_pos=hips, foot_contact=fc)
        return motion_30hz

    src_profile = get_vrm_profile(src_profile_name)
    dst_profile = get_vrm_profile(dst_profile_name)
    r6_src, hips_src, fc_src = unpack_motion_vector(motion_30hz, src_profile)

    gather_idx = [src_profile.bone_index(b) for b in dst_profile.bones]
    r6_dst = r6_src[..., gather_idx, :].contiguous()

    hips_dst = hips_src
    if dst_profile_name == "upper_body_22" and clamp_upper_body_hips and hips_dst is not None:
        hips_dst = clamp_upper_body_hips_delta(hips_dst)

    fc_dst = fc_src if dst_profile.include_foot_contact else None
    return pack_motion_vector(r6_dst, dst_profile, hips_pos=hips_dst, foot_contact=fc_dst)


def retarget_smplx_to_vrm_motion(
    smplx_poses: np.ndarray | torch.Tensor,
    hips_trans: np.ndarray | torch.Tensor | None = None,
    profile_name: str = "upper_body_22",
    align_root_yaw: bool = True,
    center_hips_median: bool = True,
    clamp_upper_body_hips: bool = True,
    root_pre_rot: torch.Tensor | None = None,
) -> torch.Tensor:
    """Retarget SMPL-X `(T, 55, 3)` (or `(T, 165)`) axis-angle poses to canonical VRM 1.0 tensor.

    Args:
        smplx_poses: SMPL-X axis-angle rotations `(T, 55, 3)` or `(T, 165)`.
        hips_trans: Optional root world translation `(T, 3)`.
        profile_name: Target VRM profile (`upper_body_22` or `full_body_52`).
        align_root_yaw: Remove the clip's median horizontal yaw from `hips` (joint 0) so the
            avatar faces canonical `+Z` while preserving all dynamic turning, pitch, and roll.
        center_hips_median: Center `hips` translation around the clip median instead of frame 0
            (prevents floating when a clip begins crouched/seated).
        clamp_upper_body_hips: For `upper_body_22` (anchored legs), smoothly soft-clamp large
            walking translation drift to `±0.12 m` XZ and `±0.06 m` Y via `tanh`.
        root_pre_rot: Optional `(3, 3)` world-frame conversion left-multiplied onto `hips`
            (e.g. `R_x(-pi/2)` for Z-up Motion-X++ or `diag(1, -1, -1)` for OpenCV Seamless).

    Returns:
        `(T, profile.frame_dim)` float32 motion tensor ready for Stage 0 `CausalVRMMotionVAE`.
    """
    profile = get_vrm_profile(profile_name)
    poses = torch.as_tensor(smplx_poses, dtype=torch.float32)
    if poses.ndim == 2:
        poses = poses.reshape(poses.shape[0], -1, 3)

    num_frames, num_src_joints, _ = poses.shape
    rot6d = identity_rot6d(num_frames, profile.num_bones, device=poses.device, dtype=poses.dtype)

    src_mats = axis_angle_to_matrix(poses)  # (T, J_src, 3, 3)
    if root_pre_rot is not None and num_src_joints > 0 and num_frames > 0:
        r_pre = root_pre_rot.to(device=poses.device, dtype=poses.dtype)
        src_mats = src_mats.clone()
        src_mats[:, 0] = torch.matmul(r_pre.unsqueeze(0), src_mats[:, 0])

    r_inv: torch.Tensor | None = None
    if align_root_yaw and num_src_joints > 0 and num_frames > 0:
        # Local +Z column of hips gives world horizontal facing direction
        fwd = src_mats[:, 0, :, 2]  # (T, 3)
        fx = fwd[:, 0].median()
        fz = fwd[:, 2].median()
        if float((fx * fx + fz * fz).item()) > 1e-6:
            yaw0 = torch.atan2(fx, fz)
            cy = torch.cos(-yaw0)
            sy = torch.sin(-yaw0)
            zero = torch.zeros_like(cy)
            one = torch.ones_like(cy)
            r_inv = torch.stack(
                (
                    torch.stack((cy, zero, sy)),
                    torch.stack((zero, one, zero)),
                    torch.stack((-sy, zero, cy)),
                ),
                dim=0,
            )  # (3, 3)
            src_mats = src_mats.clone()
            src_mats[:, 0] = torch.matmul(r_inv.unsqueeze(0), src_mats[:, 0])

    src_r6 = matrix_to_rot6d(src_mats)  # (T, J_src, 6)

    for vrm_idx, bone_name in enumerate(profile.bones):
        src_idx = SMPLX_TO_VRM_JOINT_IDX.get(bone_name)
        if src_idx is not None and src_idx < num_src_joints:
            rot6d[:, vrm_idx, :] = src_r6[:, src_idx, :]

    hips_delta = None
    if profile.include_hips_position:
        if hips_trans is not None:
            t_arr = torch.as_tensor(hips_trans, dtype=torch.float32, device=poses.device)
            anchor = t_arr.median(dim=0, keepdim=True).values if center_hips_median else t_arr[:1]
            hips_delta = t_arr - anchor
            if r_inv is not None:
                hips_delta = torch.matmul(hips_delta, r_inv.T)
            if clamp_upper_body_hips and profile_name == "upper_body_22":
                hips_delta = clamp_upper_body_hips_delta(hips_delta)
        else:
            hips_delta = torch.zeros(num_frames, 3, device=poses.device, dtype=torch.float32)

    foot_contact = None
    if profile.include_foot_contact:
        dst_mats = rot6d_to_matrix(rot6d)
        foot_contact = compute_foot_contact_labels(dst_mats, profile, hips_delta_pos=hips_delta)

    return pack_motion_vector(rot6d, profile, hips_pos=hips_delta, foot_contact=foot_contact)


def retarget_flame_to_vrm_expressions(
    arkit_or_flame_expr: np.ndarray | torch.Tensor,
    is_arkit_52: bool = False,
) -> torch.Tensor:
    """Map FLAME expression PCA coeffs `(T, >=10)` or ARKit-52 weights `(T, 52)` -> 5 VRM emotions.

    Output order matches `EMOTION_PRESETS`: `(happy, angry, sad, relaxed, surprised)` in `[0, 1]`.
    """
    x = torch.as_tensor(arkit_or_flame_expr, dtype=torch.float32)
    t_len = x.shape[0]
    out = torch.zeros(t_len, len(EMOTION_PRESETS), dtype=torch.float32, device=x.device)

    if is_arkit_52 and x.shape[-1] >= 52:
        smile = 0.5 * (x[:, 44] + x[:, 45])
        brow_down = 0.5 * (x[:, 0] + x[:, 1])
        frown = 0.5 * (x[:, 38] + x[:, 39])
        brow_up = x[:, 2]
        eye_wide = 0.5 * (x[:, 19] + x[:, 20])

        out[:, 0] = torch.clamp(smile, 0.0, 1.0)  # happy
        out[:, 1] = torch.clamp(brow_down * 0.8 + frown * 0.4, 0.0, 1.0)  # angry
        out[:, 2] = torch.clamp(frown * 0.9, 0.0, 1.0)  # sad
        out[:, 3] = torch.clamp(0.4 * smile * (1.0 - eye_wide), 0.0, 1.0)  # relaxed
        out[:, 4] = torch.clamp(0.5 * (brow_up + eye_wide), 0.0, 1.0)  # surprised
    else:
        pc0 = x[:, 0] if x.shape[-1] > 0 else torch.zeros(t_len, device=x.device)
        pc1 = x[:, 1] if x.shape[-1] > 1 else torch.zeros(t_len, device=x.device)
        pc2 = x[:, 2] if x.shape[-1] > 2 else torch.zeros(t_len, device=x.device)
        out[:, 0] = torch.sigmoid(pc0 - 0.5)
        out[:, 1] = torch.sigmoid(-pc1 - 1.0)
        out[:, 2] = torch.sigmoid(-pc0 - 0.8)
        out[:, 3] = torch.sigmoid(0.3 * pc0) * 0.4
        out[:, 4] = torch.sigmoid(pc2 - 0.8)

    return out


# Canonical unified 30 Hz face/expression feature vector for Native Fuyu v2 FaceVAE:
# [0:5] VRM 5 emotions | [5:15] FLAME/expr top-10 PCs | [15:24] 9 FAU micro-exprs | [24:26] gaze | [26:27] blink
FACE_FEATURE_DIM: int = 27

# World-frame conversion matrices verified against Motion-X++ (Z-up) and Seamless (OpenCV -Y up)
_R_ZUP_TO_YUP = torch.tensor(
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=torch.float32
)
_R_OPENCV_TO_YUP = torch.tensor(
    [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=torch.float32
)


def resample_motion_sequence(
    arr: np.ndarray,
    src_fps: float,
    dst_fps: float = VRM_FRAME_RATE_HZ,
) -> np.ndarray:
    """Linearly resample a temporal sequence `(T, ...)` from `src_fps` to `dst_fps`."""
    data = np.asarray(arr, dtype=np.float32)
    t_in = data.shape[0]
    if t_in <= 1 or abs(src_fps - dst_fps) < 1e-3:
        return data
    t_out = max(1, int(round(t_in * dst_fps / src_fps)))
    if t_out == t_in:
        return data
    orig_shape = data.shape[1:]
    flat = data.reshape(t_in, -1)
    src_t = np.linspace(0.0, 1.0, t_in, dtype=np.float64)
    dst_t = np.linspace(0.0, 1.0, t_out, dtype=np.float64)
    idx_hi = np.searchsorted(src_t, dst_t, side="right").clip(1, t_in - 1)
    idx_lo = idx_hi - 1
    alpha = ((dst_t - src_t[idx_lo]) / np.maximum(src_t[idx_hi] - src_t[idx_lo], 1e-8)).astype(
        np.float32
    )
    out = flat[idx_lo] * (1.0 - alpha[:, None]) + flat[idx_hi] * alpha[:, None]
    return out.reshape(t_out, *orig_shape)


def smplx322_to_vrm(
    smplx322: np.ndarray,
    src_fps: float = VRM_FRAME_RATE_HZ,
    profile_name: str = "full_body_52",
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Retarget Motion-X++ `(T, 322)` SMPL-X array into canonical VRM 1.0 (`+Y` up, `+Z` fwd).

    Verified column layout of Motion-X++ `smplx322`:
    - `0:3`   root global_orient (axis-angle, Z-up -> converted via `R_x(-pi/2)`)
    - `3:66`  body_pose (21 joints × 3)
    - `66:111` left_hand_pose (15 joints × 3)
    - `111:156` right_hand_pose (15 joints × 3)
    - `156:159` jaw_pose (3)
    - `159:209` FLAME expression (50 PCs)
    - `309:312` root translation (3, already Y-up meters)

    Returns `(motion_30hz, flame_top10, jaw_pose_3)`.
    """
    arr = resample_motion_sequence(np.asarray(smplx322, dtype=np.float32), src_fps, VRM_FRAME_RATE_HZ)
    if arr.ndim != 2 or arr.shape[1] < 312:
        raise ValueError(f"Expected smplx322 shape (T, 322), got {arr.shape}")

    t_len = arr.shape[0]
    root_orient = arr[:, 0:3].reshape(t_len, 1, 3)
    body_pose = arr[:, 3:66].reshape(t_len, 21, 3)
    lhand_pose = arr[:, 66:111].reshape(t_len, 15, 3)
    rhand_pose = arr[:, 111:156].reshape(t_len, 15, 3)
    jaw_pose = arr[:, 156:159].reshape(t_len, 1, 3)
    zero_eyes = np.zeros((t_len, 2, 3), dtype=np.float32)

    # Assemble canonical 55-joint SMPL-X tensor: [0..21 body, 22 jaw, 23..24 eyes, 25..39 Lhand, 40..54 Rhand]
    poses_55 = np.concatenate(
        [root_orient, body_pose, jaw_pose, zero_eyes, lhand_pose, rhand_pose], axis=1
    )
    transl = arr[:, 309:312].copy()
    motion_30hz = retarget_smplx_to_vrm_motion(
        poses_55,
        hips_trans=transl,
        profile_name=profile_name,
        align_root_yaw=True,
        center_hips_median=True,
        root_pre_rot=_R_ZUP_TO_YUP,
    )
    flame_top10 = arr[:, 159:169].astype(np.float32)
    return motion_30hz, flame_top10, arr[:, 156:159].astype(np.float32)


def smplh_to_vrm(
    global_orient: np.ndarray,
    body_pose: np.ndarray,
    left_hand_pose: np.ndarray,
    right_hand_pose: np.ndarray,
    transl: np.ndarray | None = None,
    src_fps: float = VRM_FRAME_RATE_HZ,
    profile_name: str = "full_body_52",
    opencv_camera_space: bool = True,
) -> torch.Tensor:
    """Retarget SMPL-H (e.g. Meta Seamless Interaction) into canonical VRM 1.0 (`+Y` up, `+Z` fwd).

    Explicitly inserts 3 zero placeholder joints (`jaw=22, left_eye=23, right_eye=24`) before
    `left_hand_pose` (`25..39`) and `right_hand_pose` (`40..54`) so all 30 finger bones align
    exactly with `SMPLX_TO_VRM_JOINT_IDX`.
    """
    go = resample_motion_sequence(np.asarray(global_orient, dtype=np.float32), src_fps)
    bp = resample_motion_sequence(np.asarray(body_pose, dtype=np.float32), src_fps)
    lh = resample_motion_sequence(np.asarray(left_hand_pose, dtype=np.float32), src_fps)
    rh = resample_motion_sequence(np.asarray(right_hand_pose, dtype=np.float32), src_fps)

    t_len = min(go.shape[0], bp.shape[0], lh.shape[0], rh.shape[0])
    go = go[:t_len].reshape(t_len, 1, 3)
    bp = bp[:t_len].reshape(t_len, 21, 3)
    lh = lh[:t_len].reshape(t_len, 15, 3)
    rh = rh[:t_len].reshape(t_len, 15, 3)
    zero_face_3 = np.zeros((t_len, 3, 3), dtype=np.float32)

    poses_55 = np.concatenate([go, bp, zero_face_3, lh, rh], axis=1)

    tr_conv = None
    if transl is not None:
        tr = resample_motion_sequence(np.asarray(transl, dtype=np.float32), src_fps)[:t_len]
        if opencv_camera_space:
            tr_conv = tr.copy()
            tr_conv[:, 1] = -tr_conv[:, 1]
            tr_conv[:, 2] = -tr_conv[:, 2]
        else:
            tr_conv = tr

    return retarget_smplx_to_vrm_motion(
        poses_55,
        hips_trans=tr_conv,
        profile_name=profile_name,
        align_root_yaw=True,
        center_hips_median=True,
        root_pre_rot=_R_OPENCV_TO_YUP if opencv_camera_space else None,
    )


def canonicalize_face_features(
    num_frames_30hz: int,
    emotion_5: np.ndarray | None = None,
    flame_top10: np.ndarray | None = None,
    fau_24: np.ndarray | None = None,
    gaze_deg_2: np.ndarray | None = None,
    blink_1: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack heterogeneous face/gaze streams into canonical `(num_frames_30hz, 27)` float32 + mask.

    Any input given at 7.5 Hz (`T`) or 30 Hz (`4T`) is cleanly resampled to `num_frames_30hz`.
    Returns `(face_30hz, has_face_mask_75hz)`.
    """
    out = np.zeros((num_frames_30hz, FACE_FEATURE_DIM), dtype=np.float32)
    has_any = False

    def _fit(arr: np.ndarray, dim: int) -> np.ndarray:
        x = np.asarray(arr, dtype=np.float32)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape[0] != num_frames_30hz:
            x = resample_motion_sequence(x, float(x.shape[0]), float(num_frames_30hz))
        buf = np.zeros((num_frames_30hz, dim), dtype=np.float32)
        c = min(dim, x.shape[1])
        buf[:, :c] = np.nan_to_num(x[:, :c], nan=0.0, posinf=0.0, neginf=0.0)
        return buf

    if emotion_5 is not None and emotion_5.size > 0:
        out[:, 0:5] = np.clip(_fit(emotion_5, 5), 0.0, 1.0)
        has_any = True
    if flame_top10 is not None and flame_top10.size > 0:
        out[:, 5:15] = np.tanh(_fit(flame_top10, 10) * 0.25)
        has_any = True
    if fau_24 is not None and fau_24.size > 0:
        # Select 9 expressive micro-FAU channels (brows, cheek raiser, lid tightener, lip corners, jaw)
        fau_full = _fit(fau_24, 24)
        idx9 = [0, 1, 2, 4, 5, 6, 9, 12, 19]
        out[:, 15:24] = np.clip(fau_full[:, idx9] * 0.5, 0.0, 1.0)
        has_any = True
    if gaze_deg_2 is not None and gaze_deg_2.size > 0:
        out[:, 24:26] = np.clip(_fit(gaze_deg_2, 2) / 30.0, -1.0, 1.0)
    if blink_1 is not None and blink_1.size > 0:
        out[:, 26:27] = np.clip(_fit(blink_1, 1), 0.0, 1.0)

    num_ticks = max(1, num_frames_30hz // 4)
    has_face_mask = np.full((num_ticks,), has_any, dtype=bool)
    return out, has_face_mask
