import * as THREE from "three";
import type { VRMAnimation } from "@pixiv/three-vrm-animation";
import type { VRMSubframe } from "./types";

const BONE_PARENTS: Record<string, string | null> = {
  hips: null,
  spine: "hips",
  chest: "spine",
  upperChest: "chest",
  neck: "upperChest",
  head: "neck",
  leftShoulder: "upperChest",
  leftUpperArm: "leftShoulder",
  leftLowerArm: "leftUpperArm",
  leftHand: "leftLowerArm",
  leftIndexProximal: "leftHand",
  leftMiddleProximal: "leftHand",
  leftThumbProximal: "leftHand",
  rightShoulder: "upperChest",
  rightUpperArm: "rightShoulder",
  rightLowerArm: "rightUpperArm",
  rightHand: "rightLowerArm",
  rightIndexProximal: "rightHand",
  rightMiddleProximal: "rightHand",
  rightThumbProximal: "rightHand",
  leftUpperLeg: "hips",
  leftLowerLeg: "leftUpperLeg",
  leftFoot: "leftLowerLeg",
  rightUpperLeg: "hips",
  rightLowerLeg: "rightUpperLeg",
  rightFoot: "rightLowerLeg",
};

const TPOSE_OFFSETS: Record<string, [number, number, number]> = {
  hips: [0.0, 0.92, 0.0],
  spine: [0.0, 0.10, 0.0],
  chest: [0.0, 0.14, 0.0],
  upperChest: [0.0, 0.14, 0.0],
  neck: [0.0, 0.13, 0.0],
  head: [0.0, 0.09, 0.0],
  leftShoulder: [0.06, 0.09, 0.0],
  leftUpperArm: [0.11, 0.0, 0.0],
  leftLowerArm: [0.26, 0.0, 0.0],
  leftHand: [0.24, 0.0, 0.0],
  leftIndexProximal: [0.08, 0.0, 0.025],
  leftMiddleProximal: [0.085, 0.0, 0.005],
  leftThumbProximal: [0.06, -0.01, 0.05],
  rightShoulder: [-0.06, 0.09, 0.0],
  rightUpperArm: [-0.11, 0.0, 0.0],
  rightLowerArm: [-0.26, 0.0, 0.0],
  rightHand: [-0.24, 0.0, 0.0],
  rightIndexProximal: [-0.08, 0.0, 0.025],
  rightMiddleProximal: [-0.085, 0.0, 0.005],
  rightThumbProximal: [-0.06, -0.01, 0.05],
  leftUpperLeg: [0.09, -0.04, 0.0],
  leftLowerLeg: [0.0, -0.41, 0.0],
  leftFoot: [0.0, -0.40, 0.0],
  rightUpperLeg: [-0.09, -0.04, 0.0],
  rightLowerLeg: [0.0, -0.41, 0.0],
  rightFoot: [0.0, -0.40, 0.0],
};

function sampleQuatTrack(
  track: THREE.QuaternionKeyframeTrack,
  timeSec: number,
  out: THREE.Quaternion
): void {
  const times = track.times;
  const vals = track.values;
  const n = times.length;
  if (n === 0) {
    out.identity();
    return;
  }
  if (timeSec <= times[0] || n === 1) {
    out.set(vals[0], vals[1], vals[2], vals[3]).normalize();
    return;
  }
  if (timeSec >= times[n - 1]) {
    const base = (n - 1) * 4;
    out.set(vals[base], vals[base + 1], vals[base + 2], vals[base + 3]).normalize();
    return;
  }
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (times[mid] <= timeSec) lo = mid;
    else hi = mid;
  }
  const span = Math.max(1e-6, times[hi] - times[lo]);
  const alpha = (timeSec - times[lo]) / span;
  const q0 = new THREE.Quaternion(vals[lo * 4], vals[lo * 4 + 1], vals[lo * 4 + 2], vals[lo * 4 + 3]);
  const q1 = new THREE.Quaternion(vals[hi * 4], vals[hi * 4 + 1], vals[hi * 4 + 2], vals[hi * 4 + 3]);
  out.copy(q0).slerp(q1, alpha).normalize();
}

function sampleVec3Track(
  track: THREE.VectorKeyframeTrack,
  timeSec: number,
  out: THREE.Vector3
): void {
  const times = track.times;
  const vals = track.values;
  const n = times.length;
  if (n === 0) return;
  if (timeSec <= times[0] || n === 1) {
    out.set(vals[0], vals[1], vals[2]);
    return;
  }
  if (timeSec >= times[n - 1]) {
    const base = (n - 1) * 3;
    out.set(vals[base], vals[base + 1], vals[base + 2]);
    return;
  }
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (times[mid] <= timeSec) lo = mid;
    else hi = mid;
  }
  const span = Math.max(1e-6, times[hi] - times[lo]);
  const alpha = (timeSec - times[lo]) / span;
  out.set(
    vals[lo * 3] + (vals[hi * 3] - vals[lo * 3]) * alpha,
    vals[lo * 3 + 1] + (vals[hi * 3 + 1] - vals[lo * 3 + 1]) * alpha,
    vals[lo * 3 + 2] + (vals[hi * 3 + 2] - vals[lo * 3 + 2]) * alpha
  );
}

/**
 * Built-in VRM 1.0 canonical 3D debug skeleton rig (`+Y` up, `+Z` forward, `+X` avatar-left).
 * Lets users and visual QA verify bone axes, arm drops, elbow bends, and facing direction
 * immediately — both standalone (before dropping a `.vrm`) and overlaid on a `.vrm` avatar.
 */
export class DebugSkeletonRig {
  public readonly root = new THREE.Group();
  private readonly nodes = new Map<string, THREE.Object3D>();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpVec = new THREE.Vector3();

  constructor() {
    this.root.name = "FuyuDebugSkeleton";

    const jointMat = new THREE.MeshStandardMaterial({
      color: 0x6ee7b7,
      roughness: 0.35,
      metalness: 0.15,
    });
    const limbMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      roughness: 0.45,
      metalness: 0.1,
    });
    const legMat = new THREE.MeshStandardMaterial({
      color: 0x475569,
      roughness: 0.6,
    });
    const headMat = new THREE.MeshStandardMaterial({
      color: 0x93c5fd,
      roughness: 0.35,
    });

    for (const [name, offset] of Object.entries(TPOSE_OFFSETS)) {
      const node = new THREE.Object3D();
      node.name = `dbg_${name}`;
      node.position.set(offset[0], offset[1], offset[2]);
      this.nodes.set(name, node);

      const isFinger = name.includes("Index") || name.includes("Middle") || name.includes("Thumb");
      const isLeg = name.includes("Leg") || name.includes("Foot");
      const radius = name === "head" ? 0.085 : isFinger ? 0.012 : 0.024;
      const sphere = new THREE.Mesh(
        new THREE.SphereGeometry(radius, 12, 10),
        name === "head" ? headMat : isLeg ? legMat : jointMat
      );
      if (name === "head") {
        sphere.position.set(0, 0.06, 0);
        // Add small nose cone pointing +Z on head so head yaw/pitch is unmistakable
        const nose = new THREE.Mesh(
          new THREE.ConeGeometry(0.022, 0.06, 10),
          new THREE.MeshStandardMaterial({ color: 0xf472b6 })
        );
        nose.rotation.x = Math.PI / 2;
        nose.position.set(0, 0.06, 0.095);
        node.add(nose);
      }
      node.add(sphere);
    }

    // Build parent-child hierarchy & connecting bone capsules
    const upAxis = new THREE.Vector3(0, 1, 0);
    for (const [name, parentName] of Object.entries(BONE_PARENTS)) {
      const child = this.nodes.get(name)!;
      if (parentName === null) {
        this.root.add(child);
      } else {
        const parent = this.nodes.get(parentName)!;
        parent.add(child);

        const off = TPOSE_OFFSETS[name];
        const vec = new THREE.Vector3(off[0], off[1], off[2]);
        const len = vec.length();
        if (len > 0.01) {
          const isFinger =
            name.includes("Index") || name.includes("Middle") || name.includes("Thumb");
          const isLeg = name.includes("Leg") || name.includes("Foot");
          const boneMesh = new THREE.Mesh(
            new THREE.CylinderGeometry(isFinger ? 0.007 : 0.014, isFinger ? 0.007 : 0.014, len, 8),
            isLeg ? legMat : limbMat
          );
          boneMesh.position.copy(vec).multiplyScalar(0.5);
          boneMesh.quaternion.setFromUnitVectors(upAxis, vec.clone().normalize());
          parent.add(boneMesh);
        }
      }
    }

    // Bright +Z forward facing arrow attached to hips
    const hipsNode = this.nodes.get("hips")!;
    const fwdArrow = new THREE.ArrowHelper(
      new THREE.Vector3(0, 0, 1),
      new THREE.Vector3(0, 0.02, 0.05),
      0.28,
      0x22d3ee,
      0.07,
      0.04
    );
    hipsNode.add(fwdArrow);
  }

  setVisible(visible: boolean): void {
    this.root.visible = visible;
  }

  resetPose(): void {
    for (const [name, node] of this.nodes.entries()) {
      node.quaternion.identity();
      const off = TPOSE_OFFSETS[name];
      node.position.set(off[0], off[1], off[2]);
    }
  }

  applySubframe(sf: VRMSubframe, slerpAlpha: number): void {
    for (const [boneName, qArr] of Object.entries(sf.bones_quat)) {
      const node = this.nodes.get(boneName);
      if (!node) continue;
      this.tmpQuat.set(qArr[0], qArr[1], qArr[2], qArr[3]).normalize();
      node.quaternion.slerp(this.tmpQuat, slerpAlpha);
    }
    const hips = this.nodes.get("hips");
    if (hips && sf.hips_position) {
      const base = TPOSE_OFFSETS.hips;
      hips.position.set(
        base[0] + sf.hips_position[0],
        base[1] + sf.hips_position[1],
        base[2] + sf.hips_position[2]
      );
    }
  }

  applyVRMAnimation(vrmAnim: VRMAnimation, timeSec: number): void {
    for (const [boneName, track] of vrmAnim.humanoidTracks.rotation.entries()) {
      const node = this.nodes.get(boneName);
      if (!node) continue;
      sampleQuatTrack(track, timeSec, this.tmpQuat);
      node.quaternion.copy(this.tmpQuat);
    }
    const hipsTrack = vrmAnim.humanoidTracks.translation.get("hips");
    const hips = this.nodes.get("hips");
    if (hips && hipsTrack) {
      sampleVec3Track(hipsTrack, timeSec, this.tmpVec);
      const restY = vrmAnim.restHipsPosition.y > 0.05 ? vrmAnim.restHipsPosition.y : 0.92;
      const scale = 0.92 / restY;
      hips.position.set(this.tmpVec.x * scale, this.tmpVec.y * scale, this.tmpVec.z * scale);
    }
  }
}
