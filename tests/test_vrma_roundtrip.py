import json
import struct
from pathlib import Path

import numpy as np

from fuyu.vrm.spec import VRM_FRAME_RATE_HZ, VRM_TPOSE_OFFSETS, get_vrm_profile
from fuyu.vrm.vrma_io import CHUNK_JSON, GLB_MAGIC, VRMAnimationData, load_vrma, save_vrma


def test_vrma_spec_compliance_and_roundtrip(tmp_path: Path) -> None:
    profile = get_vrm_profile("upper_body_22")
    num_frames = 30
    timestamps = np.arange(num_frames, dtype=np.float32) / VRM_FRAME_RATE_HZ

    bone_rotations = {
        b: np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (num_frames, 1))
        for b in profile.bones
    }
    # Animate head nod around X axis
    theta = np.linspace(0.0, 0.4, num_frames, dtype=np.float32)
    bone_rotations["head"][:, 0] = np.sin(theta * 0.5)
    bone_rotations["head"][:, 3] = np.cos(theta * 0.5)

    hips_trans = np.tile(np.array(VRM_TPOSE_OFFSETS["hips"], dtype=np.float32), (num_frames, 1))
    hips_trans[:, 1] += 0.02 * np.sin(theta)

    expressions = {
        "happy": np.linspace(0.1, 0.85, num_frames, dtype=np.float32),
        "aa": np.linspace(0.0, 0.6, num_frames, dtype=np.float32),
        "blink": np.zeros(num_frames, dtype=np.float32),
    }
    look_at = np.stack(
        [np.linspace(-10.0, 12.0, num_frames), np.linspace(-5.0, 5.0, num_frames)], axis=-1
    ).astype(np.float32)

    anim = VRMAnimationData(
        fps=VRM_FRAME_RATE_HZ,
        profile_name=profile.name,
        timestamps=timestamps,
        bone_rotations=bone_rotations,
        hips_translations=hips_trans,
        expressions=expressions,
        look_at_angles=look_at,
    )

    out_file = tmp_path / "sample.vrma"
    save_vrma(anim, out_file)
    assert out_file.exists()

    # Inspect raw GLB JSON chunk for strict VRMC_vrm_animation 1.0 spec compliance
    raw = out_file.read_bytes()
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    assert magic == GLB_MAGIC and version == 2 and total_len == len(raw)

    chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
    assert chunk_type == CHUNK_JSON
    gltf = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))

    assert "VRMC_vrm_animation" in gltf["extensionsUsed"]
    ext = gltf["extensions"]["VRMC_vrm_animation"]
    assert ext["specVersion"] == "1.0"
    assert "head" in ext["humanoid"]["humanBones"]
    assert "happy" in ext["expressions"]["preset"]
    assert "lookAt" in ext and isinstance(ext["lookAt"]["node"], int)
    for forbidden in ("lookUp", "lookDown", "lookLeft", "lookRight"):
        assert forbidden not in ext["expressions"]["preset"]

    # Round-trip load and numerical comparison
    loaded = load_vrma(out_file)
    assert loaded.num_frames == num_frames
    assert np.allclose(loaded.timestamps, timestamps, atol=1e-5)
    assert np.allclose(loaded.bone_rotations["head"], bone_rotations["head"], atol=1e-5)
    assert loaded.hips_translations is not None
    assert np.allclose(loaded.hips_translations, hips_trans, atol=1e-5)
    assert np.allclose(loaded.expressions["happy"], expressions["happy"], atol=1e-5)
    assert loaded.look_at_angles is not None
    assert np.allclose(loaded.look_at_angles, look_at, atol=1e-2)
