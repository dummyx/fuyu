"""Spec-compliant `.vrma` (glTF 2.0 `.glb` + `VRMC_vrm_animation` 1.0) writer & reader.

Follows the official VRM Consortium `VRMC_vrm_animation` 1.0 specification:
- Humanoid bones are stored as a T-pose node hierarchy with `rotation` (VEC4 `[x, y, z, w]`)
  channels and optional `hips` `translation` (VEC3).
- Preset expressions (`happy`, `angry`, `sad`, `relaxed`, `surprised`, `aa..oh`, `blink*`)
  are stored as glTF nodes whose X-translation (`[weight, 0, 0]`, clamped to `[0, 1]`)
  drives expression intensity. (`lookUp/Down/Left/Right` are intentionally excluded.)
- Eye gaze (`lookAt`) is stored as a glTF node whose local `rotation` (VEC4 quaternion)
  represents yaw/pitch gaze direction.
"""

from __future__ import annotations

import argparse
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from fuyu.vrm.kinematics import look_at_angles_to_quat, quat_to_look_at_angles
from fuyu.vrm.protocol import DuplexActingPacket
from fuyu.vrm.spec import (
    ALL_VRM_EXPRESSIONS,
    VRM_BONE_PARENTS,
    VRM_FRAME_RATE_HZ,
    VRM_TPOSE_OFFSETS,
    VRMProfile,
    get_vrm_profile,
)

GLB_MAGIC = b"glTF"
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A  # "JSON"
CHUNK_BIN = 0x004E4942  # "BIN\0"
FLOAT_COMPONENT_TYPE = 5126  # glTF FLOAT


@dataclass
class VRMAnimationData:
    """In-memory representation of a VRM 1.0 animation clip (`.vrma`)."""

    fps: float = VRM_FRAME_RATE_HZ
    profile_name: str = "upper_body_22"
    timestamps: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    # Mapping bone_name -> (T, 4) float32 unit quaternions [x, y, z, w]
    bone_rotations: dict[str, np.ndarray] = field(default_factory=dict)
    # Optional (T, 3) float32 hips world/local translation (T-pose hips offset + delta)
    hips_translations: np.ndarray | None = None
    # Mapping expression_name -> (T,) float32 weights in [0, 1]
    expressions: dict[str, np.ndarray] = field(default_factory=dict)
    # Optional (T, 2) float32 [yaw_deg, pitch_deg]
    look_at_angles: np.ndarray | None = None

    @property
    def num_frames(self) -> int:
        return int(self.timestamps.shape[0])

    @classmethod
    def from_packets(
        cls,
        packets: list[DuplexActingPacket],
        profile_name: str = "upper_body_22",
    ) -> VRMAnimationData:
        """Assemble a `.vrma` clip from a sequence of `fuyu.duplex.v1` streaming packets."""
        profile = get_vrm_profile(profile_name)
        subframes = [sf for pkt in packets for sf in pkt.vrm_subframes]
        num_frames = len(subframes)
        if num_frames == 0:
            return cls(profile_name=profile_name)

        dt = 1.0 / VRM_FRAME_RATE_HZ
        timestamps = np.arange(num_frames, dtype=np.float32) * dt

        hips_base = np.array(VRM_TPOSE_OFFSETS["hips"], dtype=np.float32)
        hips_translations = np.zeros((num_frames, 3), dtype=np.float32)
        bone_rotations: dict[str, np.ndarray] = {
            bone: np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (num_frames, 1))
            for bone in profile.bones
        }
        expressions: dict[str, np.ndarray] = {
            expr: np.zeros((num_frames,), dtype=np.float32) for expr in ALL_VRM_EXPRESSIONS
        }
        look_at_angles = np.zeros((num_frames, 2), dtype=np.float32)

        for i, sf in enumerate(subframes):
            hips_translations[i] = hips_base + np.asarray(sf.hips_position, dtype=np.float32)
            for bone, quat in sf.bones_quat.items():
                if bone in bone_rotations:
                    q = np.asarray(quat, dtype=np.float32)
                    norm = float(np.linalg.norm(q))
                    bone_rotations[bone][i] = q / norm if norm > 1e-8 else np.array([0, 0, 0, 1], np.float32)
            for expr, weight in sf.expressions.items():
                if expr in expressions:
                    expressions[expr][i] = float(np.clip(weight, 0.0, 1.0))
            look_at_angles[i, 0] = sf.look_at.yaw_deg
            look_at_angles[i, 1] = sf.look_at.pitch_deg

        # Drop completely unused expression tracks to keep .vrma compact
        active_expressions = {
            k: v for k, v in expressions.items() if float(np.max(np.abs(v))) > 1e-5
        }
        return cls(
            fps=VRM_FRAME_RATE_HZ,
            profile_name=profile_name,
            timestamps=timestamps,
            bone_rotations=bone_rotations,
            hips_translations=hips_translations,
            expressions=active_expressions,
            look_at_angles=look_at_angles,
        )


def _append_accessor(
    bin_buf: bytearray,
    buffer_views: list,
    accessors: list,
    array: np.ndarray,
    accessor_type: str,
) -> int:
    """Append a float32 numpy array into the GLB binary chunk and register bufferView + accessor."""
    arr = np.ascontiguousarray(array, dtype="<f4")
    # 4-byte align start offset
    pad = (4 - (len(bin_buf) % 4)) % 4
    if pad:
        bin_buf.extend(b"\x00" * pad)

    byte_offset = len(bin_buf)
    raw = arr.tobytes()
    bin_buf.extend(raw)

    bv_idx = len(buffer_views)
    buffer_views.append(
        {
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": len(raw),
        }
    )

    acc: dict = {
        "bufferView": bv_idx,
        "componentType": FLOAT_COMPONENT_TYPE,
        "count": int(arr.shape[0]),
        "type": accessor_type,
    }
    if arr.size > 0:
        if arr.ndim == 1:
            acc["min"] = [float(np.min(arr))]
            acc["max"] = [float(np.max(arr))]
        else:
            acc["min"] = [float(x) for x in np.min(arr, axis=0)]
            acc["max"] = [float(x) for x in np.max(arr, axis=0)]

    acc_idx = len(accessors)
    accessors.append(acc)
    return acc_idx


def _build_bone_chain(bones: list[str]) -> list[str]:
    """Ensure every animated bone's ancestors up to `hips` exist for valid VRM hierarchy."""
    included = set(bones)
    for b in list(included):
        parent = VRM_BONE_PARENTS.get(b)
        while parent is not None:
            included.add(parent)
            parent = VRM_BONE_PARENTS.get(parent)
    # Preserve canonical topological order from VRM_BONE_PARENTS
    return [b for b in VRM_BONE_PARENTS if b in included]


def save_vrma(anim: VRMAnimationData, path: str | Path) -> Path:
    """Write `VRMAnimationData` to a binary `.vrma` (glTF 2.0 + `VRMC_vrm_animation` 1.0) file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if anim.num_frames == 0:
        raise ValueError("Cannot save an empty VRMAnimationData with 0 frames.")

    nodes: list = []
    root_children: list[int] = []
    human_bones_ext: dict = {}
    expressions_preset_ext: dict = {}

    # 1. Build humanoid bone nodes in topological T-pose hierarchy
    ordered_bones = _build_bone_chain(list(anim.bone_rotations.keys()))
    bone_node_idx: dict[str, int] = {}
    for bone in ordered_bones:
        idx = len(nodes)
        bone_node_idx[bone] = idx
        ox, oy, oz = VRM_TPOSE_OFFSETS[bone]
        nodes.append(
            {
                "name": bone,
                "translation": [float(ox), float(oy), float(oz)],
                "rotation": [0.0, 0.0, 0.0, 1.0],
            }
        )
        human_bones_ext[bone] = {"node": idx}

    for bone in ordered_bones:
        parent = VRM_BONE_PARENTS.get(bone)
        idx = bone_node_idx[bone]
        if parent is None:
            root_children.append(idx)
        else:
            p_idx = bone_node_idx[parent]
            nodes[p_idx].setdefault("children", []).append(idx)

    # 2. Build expression nodes (translation.x encodes weight in [0, 1])
    expr_node_idx: dict[str, int] = {}
    for expr_name in sorted(anim.expressions.keys()):
        if expr_name not in ALL_VRM_EXPRESSIONS:
            continue
        idx = len(nodes)
        expr_node_idx[expr_name] = idx
        nodes.append({"name": f"expr_{expr_name}", "translation": [0.0, 0.0, 0.0]})
        root_children.append(idx)
        expressions_preset_ext[expr_name] = {"node": idx}

    # 3. Build optional lookAt node (local rotation encodes yaw/pitch)
    look_at_node_idx: int | None = None
    if anim.look_at_angles is not None:
        look_at_node_idx = len(nodes)
        nodes.append({"name": "lookAt", "rotation": [0.0, 0.0, 0.0, 1.0]})
        root_children.append(look_at_node_idx)

    # 4. Pack binary accessors & animation channels
    bin_buf = bytearray()
    buffer_views: list = []
    accessors: list = []
    samplers: list = []
    channels: list = []

    time_acc = _append_accessor(bin_buf, buffer_views, accessors, anim.timestamps, "SCALAR")

    # Hips translation track
    if anim.hips_translations is not None and "hips" in bone_node_idx:
        trans_acc = _append_accessor(
            bin_buf, buffer_views, accessors, anim.hips_translations, "VEC3"
        )
        sampler_idx = len(samplers)
        samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": trans_acc})
        channels.append(
            {
                "sampler": sampler_idx,
                "target": {"node": bone_node_idx["hips"], "path": "translation"},
            }
        )

    # Bone quaternion rotation tracks
    for bone in ordered_bones:
        if bone not in anim.bone_rotations:
            continue
        quats = np.asarray(anim.bone_rotations[bone], dtype=np.float32)
        norms = np.linalg.norm(quats, axis=-1, keepdims=True)
        quats = np.where(norms > 1e-8, quats / np.maximum(norms, 1e-8), np.array([0, 0, 0, 1], np.float32))
        rot_acc = _append_accessor(bin_buf, buffer_views, accessors, quats, "VEC4")
        sampler_idx = len(samplers)
        samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": rot_acc})
        channels.append(
            {
                "sampler": sampler_idx,
                "target": {"node": bone_node_idx[bone], "path": "rotation"},
            }
        )

    # Expression weight tracks ([weight, 0, 0] translation per VRMC_vrm_animation 1.0)
    for expr_name, node_idx in expr_node_idx.items():
        w = np.clip(np.asarray(anim.expressions[expr_name], dtype=np.float32), 0.0, 1.0)
        vec3 = np.zeros((anim.num_frames, 3), dtype=np.float32)
        vec3[:, 0] = w
        expr_acc = _append_accessor(bin_buf, buffer_views, accessors, vec3, "VEC3")
        sampler_idx = len(samplers)
        samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": expr_acc})
        channels.append(
            {
                "sampler": sampler_idx,
                "target": {"node": node_idx, "path": "translation"},
            }
        )

    # LookAt gaze rotation track
    if look_at_node_idx is not None and anim.look_at_angles is not None:
        yaw = torch.from_numpy(anim.look_at_angles[:, 0].astype(np.float32))
        pitch = torch.from_numpy(anim.look_at_angles[:, 1].astype(np.float32))
        look_quats = look_at_angles_to_quat(yaw, pitch).numpy()
        look_acc = _append_accessor(bin_buf, buffer_views, accessors, look_quats, "VEC4")
        sampler_idx = len(samplers)
        samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": look_acc})
        channels.append(
            {
                "sampler": sampler_idx,
                "target": {"node": look_at_node_idx, "path": "rotation"},
            }
        )

    # Pad BIN chunk to 4 bytes
    bin_pad = (4 - (len(bin_buf) % 4)) % 4
    if bin_pad:
        bin_buf.extend(b"\x00" * bin_pad)

    vrma_ext: dict = {
        "specVersion": "1.0",
        "humanoid": {"humanBones": human_bones_ext},
    }
    if expressions_preset_ext:
        vrma_ext["expressions"] = {"preset": expressions_preset_ext}
    if look_at_node_idx is not None:
        vrma_ext["lookAt"] = {"node": look_at_node_idx}

    gltf_doc = {
        "asset": {"version": "2.0", "generator": "fuyu-vrma-exporter-0.1.0"},
        "extensionsUsed": ["VRMC_vrm_animation"],
        "extensions": {"VRMC_vrm_animation": vrma_ext},
        "scene": 0,
        "scenes": [{"name": "FuyuVRMAnimation", "nodes": root_children}],
        "nodes": nodes,
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "animations": [
            {
                "name": "FuyuDuplexActing",
                "samplers": samplers,
                "channels": channels,
            }
        ],
    }

    json_bytes = json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    if json_pad:
        json_bytes += b" " * json_pad

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<4sII", GLB_MAGIC, GLB_VERSION, total_length)
    json_chunk = struct.pack("<II", len(json_bytes), CHUNK_JSON) + json_bytes
    bin_chunk = struct.pack("<II", len(bin_buf), CHUNK_BIN) + bytes(bin_buf)

    out_path.write_bytes(header + json_chunk + bin_chunk)
    return out_path


def _read_accessor(gltf: dict, bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    type_dims = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    dims = type_dims[acc["type"]]
    arr = np.frombuffer(bin_data, dtype="<f4", count=count * dims, offset=offset)
    return arr.reshape(count) if dims == 1 else arr.reshape(count, dims)


def load_vrma(path: str | Path) -> VRMAnimationData:
    """Load a `.vrma` (`VRMC_vrm_animation` 1.0) binary glTF file into `VRMAnimationData`."""
    raw = Path(path).read_bytes()
    magic, version, _ = struct.unpack_from("<4sII", raw, 0)
    if magic != GLB_MAGIC or version != GLB_VERSION:
        raise ValueError(f"Invalid GLB/VRMA header in {path}")

    cursor = 12
    gltf: dict | None = None
    bin_data = b""
    while cursor < len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, cursor)
        cursor += 8
        chunk_payload = raw[cursor : cursor + chunk_len]
        cursor += chunk_len
        if chunk_type == CHUNK_JSON:
            gltf = json.loads(chunk_payload.decode("utf-8"))
        elif chunk_type == CHUNK_BIN:
            bin_data = chunk_payload

    if gltf is None:
        raise ValueError(f"Missing JSON chunk in {path}")

    ext = gltf.get("extensions", {}).get("VRMC_vrm_animation")
    if ext is None:
        raise ValueError(f"Missing VRMC_vrm_animation extension in {path}")

    node_to_bone: dict[int, str] = {
        info["node"]: name for name, info in ext.get("humanoid", {}).get("humanBones", {}).items()
    }
    node_to_expr: dict[int, str] = {
        info["node"]: name
        for name, info in ext.get("expressions", {}).get("preset", {}).items()
    }
    look_at_node: int | None = ext.get("lookAt", {}).get("node")

    anim_def = gltf["animations"][0]
    samplers = anim_def["samplers"]

    timestamps: np.ndarray | None = None
    bone_rotations: dict[str, np.ndarray] = {}
    hips_translations: np.ndarray | None = None
    expressions: dict[str, np.ndarray] = {}
    look_at_angles: np.ndarray | None = None

    for ch in anim_def["channels"]:
        target = ch["target"]
        node_idx = target["node"]
        prop = target["path"]
        sampler = samplers[ch["sampler"]]

        if timestamps is None:
            timestamps = _read_accessor(gltf, bin_data, sampler["input"]).copy()

        values = _read_accessor(gltf, bin_data, sampler["output"]).copy()
        if node_idx in node_to_bone:
            bone_name = node_to_bone[node_idx]
            if prop == "rotation":
                bone_rotations[bone_name] = values
            elif prop == "translation" and bone_name == "hips":
                hips_translations = values
        elif node_idx in node_to_expr and prop == "translation":
            expressions[node_to_expr[node_idx]] = np.clip(values[:, 0], 0.0, 1.0)
        elif look_at_node is not None and node_idx == look_at_node and prop == "rotation":
            yaw, pitch = quat_to_look_at_angles(torch.from_numpy(values))
            look_at_angles = np.stack([yaw.numpy(), pitch.numpy()], axis=-1).astype(np.float32)

    if timestamps is None:
        timestamps = np.zeros((0,), dtype=np.float32)

    fps = VRM_FRAME_RATE_HZ
    if len(timestamps) >= 2 and (timestamps[1] - timestamps[0]) > 1e-6:
        fps = float(round(1.0 / (timestamps[1] - timestamps[0]), 2))

    return VRMAnimationData(
        fps=fps,
        timestamps=timestamps,
        bone_rotations=bone_rotations,
        hips_translations=hips_translations,
        expressions=expressions,
        look_at_angles=look_at_angles,
    )


def cli_main() -> None:
    """CLI utility to inspect or generate a demo `.vrma` file."""
    parser = argparse.ArgumentParser(description="Fuyu VRMA inspector & demo generator")
    parser.add_argument("--demo-out", type=Path, help="Generate a 4-second demo nodding/wave .vrma")
    parser.add_argument("--inspect", type=Path, help="Inspect an existing .vrma file")
    args = parser.parse_args()

    if args.demo_out:
        profile: VRMProfile = get_vrm_profile("upper_body_22")
        num_frames = int(4.0 * VRM_FRAME_RATE_HZ)
        t = np.arange(num_frames, dtype=np.float32) / VRM_FRAME_RATE_HZ
        bone_rotations = {
            b: np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (num_frames, 1))
            for b in profile.bones
        }
        # Gentle head nod (X-axis pitch oscillation) + cheerful expression
        nod_angle = 0.18 * np.sin(2.0 * np.pi * 1.2 * t)
        bone_rotations["head"][:, 0] = np.sin(nod_angle * 0.5)
        bone_rotations["head"][:, 3] = np.cos(nod_angle * 0.5)

        anim = VRMAnimationData(
            fps=VRM_FRAME_RATE_HZ,
            profile_name=profile.name,
            timestamps=t,
            bone_rotations=bone_rotations,
            hips_translations=np.tile(
                np.array(VRM_TPOSE_OFFSETS["hips"], dtype=np.float32), (num_frames, 1)
            ),
            expressions={"happy": 0.65 * (0.5 + 0.5 * np.sin(np.pi * t / 2.0))},
            look_at_angles=np.stack([5.0 * np.sin(t), 2.0 * np.cos(t)], axis=-1).astype(np.float32),
        )
        saved = save_vrma(anim, args.demo_out)
        print(f"Wrote demo VRMA ({num_frames} frames @ {VRM_FRAME_RATE_HZ} Hz) to {saved}")

    if args.inspect:
        loaded = load_vrma(args.inspect)
        print(
            f"VRMA: {args.inspect} | frames={loaded.num_frames} @ {loaded.fps} Hz | "
            f"bones={len(loaded.bone_rotations)} | expressions={list(loaded.expressions.keys())} | "
            f"lookAt={'yes' if loaded.look_at_angles is not None else 'no'}"
        )
