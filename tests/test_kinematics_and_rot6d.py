import torch

from fuyu.data.retarget_smplx_vrm import (
    axis_angle_to_matrix,
    retarget_flame_to_vrm_expressions,
    retarget_smplx_to_vrm_motion,
)
from fuyu.vrm.kinematics import (
    forward_kinematics,
    identity_rot6d,
    look_at_angles_to_quat,
    matrix_to_quat,
    quat_to_look_at_angles,
    quat_to_matrix,
    quat_to_rot6d,
    rot6d_to_matrix,
    rot6d_to_quat,
)
from fuyu.vrm.spec import get_vrm_profile


def test_rot6d_matrix_quat_roundtrip() -> None:
    torch.manual_seed(42)
    raw = torch.randn(16, 22, 6)
    mat = rot6d_to_matrix(raw)

    # Orthonormality: R^T R == I and det(R) == +1
    eye = torch.eye(3).expand_as(mat)
    assert torch.allclose(torch.matmul(mat.transpose(-1, -2), mat), eye, atol=1e-5)
    assert torch.allclose(torch.det(mat), torch.ones(16, 22), atol=1e-5)

    # Matrix -> Quat -> Matrix -> 6D -> Quat roundtrip
    q = matrix_to_quat(mat)
    assert torch.allclose(torch.linalg.norm(q, dim=-1), torch.ones(16, 22), atol=1e-5)
    mat_rt = quat_to_matrix(q)
    assert torch.allclose(mat, mat_rt, atol=1e-5)

    r6_rt = quat_to_rot6d(q)
    q_rt = rot6d_to_quat(r6_rt)
    # Quaternions are canonicalized to w >= 0, so dot product should be ~1
    dots = (q * q_rt).sum(dim=-1).abs()
    assert torch.allclose(dots, torch.ones_like(dots), atol=1e-5)


def test_differentiable_vrm_forward_kinematics() -> None:
    for profile_name in ("upper_body_22", "full_body_52"):
        profile = get_vrm_profile(profile_name)
        r6 = identity_rot6d(4, profile.num_bones).requires_grad_(True)
        hips_delta = torch.zeros(4, 3, requires_grad=True)

        mats = rot6d_to_matrix(r6)
        joints = forward_kinematics(mats, profile, hips_delta_pos=hips_delta)
        assert joints.shape == (4, profile.num_bones, 3)

        # Head should be higher than hips in canonical T-pose (+Y up)
        head_y = joints[0, profile.bone_index("head"), 1]
        hips_y = joints[0, profile.bone_index("hips"), 1]
        assert head_y > hips_y + 0.5

        loss = joints.pow(2).mean()
        loss.backward()
        assert r6.grad is not None and torch.isfinite(r6.grad).all()
        assert hips_delta.grad is not None and torch.isfinite(hips_delta.grad).all()


def test_look_at_angles_roundtrip() -> None:
    yaw = torch.tensor([-25.0, 0.0, 18.5, 30.0])
    pitch = torch.tensor([-15.0, 0.0, 12.25, -8.5])
    q = look_at_angles_to_quat(yaw, pitch)
    yaw_rt, pitch_rt = quat_to_look_at_angles(q)
    assert torch.allclose(yaw, yaw_rt, atol=1e-3)
    assert torch.allclose(pitch, pitch_rt, atol=1e-3)


def test_smplx_and_flame_retargeting() -> None:
    poses = torch.randn(32, 55, 3) * 0.2
    hips = torch.randn(32, 3) * 0.05
    motion = retarget_smplx_to_vrm_motion(poses, hips, profile_name="upper_body_22")
    profile = get_vrm_profile("upper_body_22")
    assert motion.shape == (32, profile.frame_dim)

    # Check axis_angle_to_matrix at zero angle is exact identity
    zero_mat = axis_angle_to_matrix(torch.zeros(5, 3))
    assert torch.allclose(zero_mat, torch.eye(3).expand(5, 3, 3), atol=1e-6)

    arkit = torch.rand(32, 52)
    exprs = retarget_flame_to_vrm_expressions(arkit, is_arkit_52=True)
    assert exprs.shape == (32, 5)
    assert float(exprs.min()) >= 0.0 and float(exprs.max()) <= 1.0
