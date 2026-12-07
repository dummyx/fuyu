"""Continuous 6D rotation math, quaternion conversions, gaze angles, and differentiable VRM FK.

Conventions:
- Quaternions follow glTF / Three.js / VRM order: `[x, y, z, w]` (scalar last).
- 6D rotations follow Zhou et al. (CVPR 2019): first two columns of the 3x3 rotation matrix
  concatenated into shape `(..., 6)`, orthonormalized via Gram-Schmidt.
- All operations are pure PyTorch and fully differentiable for Stage 0 / Stage 1 training.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from fuyu.vrm.spec import VRMProfile


def rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    """Convert 6D continuous rotation `(..., 6)` to 3x3 rotation matrix `(..., 3, 3)`."""
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]

    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    dot = (b1 * a2).sum(dim=-1, keepdim=True)
    b2 = F.normalize(a2 - dot * b1, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def matrix_to_rot6d(matrix: torch.Tensor) -> torch.Tensor:
    """Extract 6D continuous rotation `(..., 6)` from 3x3 rotation matrix `(..., 3, 3)`."""
    return torch.cat((matrix[..., :, 0], matrix[..., :, 1]), dim=-1)


def matrix_to_quat(matrix: torch.Tensor) -> torch.Tensor:
    """Convert 3x3 rotation matrix `(..., 3, 3)` to unit quaternion `[x, y, z, w]` `(..., 4)`."""
    batch_shape = matrix.shape[:-2]
    m = matrix.reshape(-1, 3, 3)

    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]

    trace = m00 + m11 + m22

    # Four branch formulation (Shepperd's method) for numerical stability across SO(3)
    s0 = torch.sqrt(torch.clamp(1.0 + trace, min=1e-12)) * 2.0
    q0 = torch.stack(
        [(m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0, 0.25 * s0],
        dim=-1,
    )

    s1 = torch.sqrt(torch.clamp(1.0 + m00 - m11 - m22, min=1e-12)) * 2.0
    q1 = torch.stack(
        [0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1, (m21 - m12) / s1],
        dim=-1,
    )

    s2 = torch.sqrt(torch.clamp(1.0 + m11 - m00 - m22, min=1e-12)) * 2.0
    q2 = torch.stack(
        [(m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2, (m02 - m20) / s2],
        dim=-1,
    )

    s3 = torch.sqrt(torch.clamp(1.0 + m22 - m00 - m11, min=1e-12)) * 2.0
    q3 = torch.stack(
        [(m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3, (m10 - m01) / s3],
        dim=-1,
    )

    cond0 = trace > 0.0
    cond1 = (~cond0) & (m00 > m11) & (m00 > m22)
    cond2 = (~cond0) & (~cond1) & (m11 > m22)

    q = torch.where(cond0.unsqueeze(-1), q0, q3)
    q = torch.where(cond1.unsqueeze(-1), q1, q)
    q = torch.where(cond2.unsqueeze(-1), q2, q)

    q = F.normalize(q, dim=-1, eps=1e-8)
    # Canonicalize hemisphere (w >= 0) so quaternion trajectories avoid unnecessary sign flips
    sign = torch.where(q[..., 3:4] < 0.0, -1.0, 1.0)
    q = q * sign
    return q.reshape(*batch_shape, 4)


def quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """Convert quaternion `[x, y, z, w]` `(..., 4)` to 3x3 rotation matrix `(..., 3, 3)`."""
    q = F.normalize(quat, dim=-1, eps=1e-8)
    x, y, z, w = q.unbind(dim=-1)

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    row0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1)
    row1 = torch.stack((2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1)
    row2 = torch.stack((2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def rot6d_to_quat(rot6d: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation `(..., 6)` directly to canonical unit quaternion `[x, y, z, w]`."""
    return matrix_to_quat(rot6d_to_matrix(rot6d))


def quat_to_rot6d(quat: torch.Tensor) -> torch.Tensor:
    """Convert quaternion `[x, y, z, w]` `(..., 4)` to 6D continuous rotation `(..., 6)`."""
    return matrix_to_rot6d(quat_to_matrix(quat))


def identity_rot6d(
    *batch_shape: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return identity 6D rotation `[1, 0, 0, 0, 1, 0]` broadcast to `(*batch_shape, 6)`."""
    base = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=device, dtype=dtype)
    return base.expand(*batch_shape, 6).clone()


def look_at_angles_to_quat(yaw_deg: torch.Tensor, pitch_deg: torch.Tensor) -> torch.Tensor:
    """Convert VRM `lookAt` yaw/pitch (degrees) into a quaternion `[x, y, z, w]`.

    Per VRMC_vrm_animation 1.0: yaw rotates around +Y, pitch rotates around +X
    (extrinsic ZXY with roll=0 -> q = q_y(yaw) * q_x(pitch)).
    """
    half_yaw = torch.deg2rad(yaw_deg) * 0.5
    half_pitch = torch.deg2rad(pitch_deg) * 0.5

    cy, sy = torch.cos(half_yaw), torch.sin(half_yaw)
    cp, sp = torch.cos(half_pitch), torch.sin(half_pitch)

    # q_y * q_x = [cy*sp, sy*cp, -sy*sp, cy*cp]
    x = cy * sp
    y = sy * cp
    z = -sy * sp
    w = cy * cp
    return F.normalize(torch.stack((x, y, z, w), dim=-1), dim=-1, eps=1e-8)


def quat_to_look_at_angles(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover `(yaw_deg, pitch_deg)` from a `lookAt` quaternion `[x, y, z, w]`."""
    m = quat_to_matrix(quat)
    # Forward vector (+Z) rotated by q_y(yaw) * q_x(pitch):
    # [sin(yaw)*cos(pitch), -sin(pitch), cos(yaw)*cos(pitch)]
    fx = m[..., 0, 2]
    fy = m[..., 1, 2]
    fz = m[..., 2, 2]

    yaw_rad = torch.atan2(fx, fz)
    pitch_rad = torch.asin(torch.clamp(-fy, -1.0 + 1e-6, 1.0 - 1e-6))
    rad_to_deg = 180.0 / math.pi
    return yaw_rad * rad_to_deg, pitch_rad * rad_to_deg


def forward_kinematics(
    local_rot_mats: torch.Tensor,
    profile: VRMProfile,
    hips_delta_pos: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable Forward Kinematics in the canonical VRM 1.0 T-pose.

    Args:
        local_rot_mats: `(..., J, 3, 3)` local bone rotation matrices ordered by `profile.bones`.
        profile: Target `VRMProfile` defining bone hierarchy and T-pose offsets.
        hips_delta_pos: Optional `(..., 3)` translation offset added to `hips`.

    Returns:
        `(..., J, 3)` world-space joint positions (meters, +Y up, +Z forward).
    """
    device = local_rot_mats.device
    dtype = local_rot_mats.dtype
    batch_shape = local_rot_mats.shape[:-3]
    num_joints = profile.num_bones

    if local_rot_mats.shape[-3] != num_joints:
        raise ValueError(
            f"Expected {num_joints} joints for profile '{profile.name}', got {local_rot_mats.shape[-3]}"
        )

    parents = profile.parent_indices()
    offsets = torch.tensor(profile.tpose_offsets(), device=device, dtype=dtype)  # (J, 3)

    world_rots: list[torch.Tensor] = []
    world_pos: list[torch.Tensor] = []

    for j in range(num_joints):
        p = parents[j]
        local_r = local_rot_mats[..., j, :, :]
        offset = offsets[j].expand(*batch_shape, 3)

        if p < 0:
            pos = offset if hips_delta_pos is None else offset + hips_delta_pos
            rot = local_r
        else:
            parent_rot = world_rots[p]
            parent_pos = world_pos[p]
            pos = parent_pos + torch.matmul(parent_rot, offset.unsqueeze(-1)).squeeze(-1)
            rot = torch.matmul(parent_rot, local_r)

        world_rots.append(rot)
        world_pos.append(pos)

    return torch.stack(world_pos, dim=-2)


def unpack_motion_vector(
    motion_vec: torch.Tensor,
    profile: VRMProfile,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Split flat motion tensor `(..., frame_dim)` into `(rot6d, hips_pos, foot_contact)`."""
    rot_dim = profile.num_bones * 6
    rot6d = (
        motion_vec[..., :rot_dim]
        .contiguous()
        .reshape(*motion_vec.shape[:-1], profile.num_bones, 6)
    )
    cursor = rot_dim

    hips_pos = None
    if profile.include_hips_position:
        hips_pos = motion_vec[..., cursor : cursor + 3].contiguous()
        cursor += 3

    foot_contact = None
    if profile.include_foot_contact:
        foot_contact = motion_vec[..., cursor : cursor + 2].contiguous()

    return rot6d, hips_pos, foot_contact


def pack_motion_vector(
    rot6d: torch.Tensor,
    profile: VRMProfile,
    hips_pos: torch.Tensor | None = None,
    foot_contact: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack `(rot6d, hips_pos, foot_contact)` into flat `(..., frame_dim)` tensor."""
    parts = [rot6d.reshape(*rot6d.shape[:-2], profile.num_bones * 6)]
    if profile.include_hips_position:
        if hips_pos is None:
            hips_pos = torch.zeros(*rot6d.shape[:-2], 3, device=rot6d.device, dtype=rot6d.dtype)
        parts.append(hips_pos)
    if profile.include_foot_contact:
        if foot_contact is None:
            foot_contact = torch.ones(*rot6d.shape[:-2], 2, device=rot6d.device, dtype=rot6d.dtype)
        parts.append(foot_contact)
    return torch.cat(parts, dim=-1)
