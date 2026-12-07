"""Data retargeting (SMPL-X/FLAME -> VRM 1.0) and synchronized duplex datasets."""

from fuyu.data.dataset import DuplexActingDataset, SyntheticDuplexMotionDataset
from fuyu.data.retarget_smplx_vrm import (
    SMPLX_TO_VRM_JOINT_IDX,
    axis_angle_to_matrix,
    retarget_flame_to_vrm_expressions,
    retarget_smplx_to_vrm_motion,
)

__all__ = [
    "SMPLX_TO_VRM_JOINT_IDX",
    "axis_angle_to_matrix",
    "retarget_smplx_to_vrm_motion",
    "retarget_flame_to_vrm_expressions",
    "DuplexActingDataset",
    "SyntheticDuplexMotionDataset",
]
