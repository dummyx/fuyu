import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { VRM, VRMHumanBoneName, VRMLoaderPlugin, VRMUtils } from "@pixiv/three-vrm";
import {
  createVRMAnimationClip,
  VRMAnimation,
  VRMAnimationLoaderPlugin,
  VRMLookAtQuaternionProxy,
} from "@pixiv/three-vrm-animation";
import { DebugSkeletonRig } from "./skeleton_preview";
import type { VRMSubframe } from "./types";

const VISEME_KEYS = new Set(["aa", "ih", "ou", "ee", "oh"]);
const CANONICAL_HIPS_Y = 0.92;

export type ViewerMode = "live" | "vrma";

export interface VRMAPlaybackState {
  loaded: boolean;
  label: string;
  paused: boolean;
  time: number;
  duration: number;
  speed: number;
  expressions: Record<string, number>;
}

function sampleNumberTrack(track: THREE.NumberKeyframeTrack, timeSec: number): number {
  const times = track.times;
  const vals = track.values;
  const n = times.length;
  if (n === 0) return 0;
  if (timeSec <= times[0] || n === 1) return vals[0];
  if (timeSec >= times[n - 1]) return vals[n - 1];
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (times[mid] <= timeSec) lo = mid;
    else hi = mid;
  }
  const span = Math.max(1e-6, times[hi] - times[lo]);
  const alpha = (timeSec - times[lo]) / span;
  return vals[lo] + (vals[hi] - vals[lo]) * alpha;
}

/**
 * Drives a VRM 1.0 or VRM 0.x avatar (and/or the built-in 3D debug skeleton rig) smoothly
 * at display refresh rate (60–120 FPS) in two modes:
 * - `"live"`: real-time 30 Hz `fuyu.duplex.v1` subframes with VRM 0.x sign adaptation,
 *   quaternion SLERP, clamped emotion/viseme mixing, eye LookAt, and SpringBone physics.
 * - `"vrma"`: offline `.vrma` (`VRMC_vrm_animation` 1.0) inspector with scrub/pause/speed controls.
 */
export class VRMAvatarController {
  private vrm: VRM | null = null;
  private loader: GLTFLoader;
  private scene: THREE.Scene;
  private lookAtObject = new THREE.Object3D();
  private skeletonRig = new DebugSkeletonRig();
  private userSkeletonOverride: boolean | null = null;

  private mode: ViewerMode = "live";

  // Live duplex streaming state
  private subframeQueue: VRMSubframe[] = [];
  private activeSubframe: VRMSubframe | null = null;
  private subframeElapsed = 0;
  private readonly subframeDt = 1 / 30;

  // Offline .vrma playback state
  private vrma: VRMAnimation | null = null;
  private vrmaLabel = "";
  private mixer: THREE.AnimationMixer | null = null;
  private vrmaAction: THREE.AnimationAction | null = null;
  private vrmaTime = 0;
  private vrmaPaused = false;
  private vrmaSpeed = 1.0;

  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpFootPos = new THREE.Vector3();
  private readonly hipsBasePos = new THREE.Vector3(0, CANONICAL_HIPS_Y, 0);
  private restFootMinY = 0;
  private smoothedFloorOffsetY = 0;

  constructor(scene: THREE.Scene) {
    this.scene = scene;
    this.loader = new GLTFLoader();
    this.loader.register((parser) => new VRMLoaderPlugin(parser));
    this.loader.register((parser) => new VRMAnimationLoaderPlugin(parser));
    this.lookAtObject.position.set(0, 1.45, 2.0);
    this.scene.add(this.lookAtObject);
    this.scene.add(this.skeletonRig.root);
    this.syncSkeletonVisibility();
  }

  hasVRM(): boolean {
    return this.vrm !== null;
  }

  getVRMMetaVersion(): string | null {
    return this.vrm?.meta?.metaVersion ?? null;
  }

  getMode(): ViewerMode {
    return this.mode;
  }

  setMode(mode: ViewerMode): void {
    this.mode = mode;
    if (mode === "live") {
      if (this.vrm?.lookAt) {
        this.vrm.lookAt.target = this.lookAtObject;
      }
      if (this.vrmaAction) {
        this.vrmaAction.stop();
      }
    } else if (this.vrma) {
      if (this.vrm?.lookAt) {
        this.vrm.lookAt.target = null;
      }
      this.bindVRMAToCurrentVRM();
    }
  }

  setShowSkeleton(visible: boolean): void {
    this.userSkeletonOverride = visible;
    this.syncSkeletonVisibility();
  }

  isSkeletonVisible(): boolean {
    return this.skeletonRig.root.visible;
  }

  private syncSkeletonVisibility(): void {
    const show = this.userSkeletonOverride !== null ? this.userSkeletonOverride : this.vrm === null;
    this.skeletonRig.setVisible(show);
  }

  async loadVRMFromUrl(url: string): Promise<VRM> {
    const gltf = await this.loader.loadAsync(url);
    const vrm = gltf.userData.vrm as VRM;

    if (this.vrm) {
      this.mixer?.stopAllAction();
      this.mixer = null;
      this.vrmaAction = null;
      this.scene.remove(this.vrm.scene);
      VRMUtils.deepDispose(this.vrm.scene);
    }

    // Automatically adapt VRM 0.x (-Z forward) scene root to VRM 1.0 (+Z forward)
    VRMUtils.rotateVRM0(vrm);
    VRMUtils.removeUnnecessaryVertices(gltf.scene);
    VRMUtils.combineSkeletons(gltf.scene);

    if (vrm.lookAt) {
      // Attach named VRMLookAtQuaternionProxy so createVRMAnimationClip binds eye gaze cleanly
      const lookAtProxy = new VRMLookAtQuaternionProxy(vrm.lookAt);
      lookAtProxy.name = "VRMLookAtQuaternionProxy";
      vrm.scene.add(lookAtProxy);
      if (this.mode === "live") {
        vrm.lookAt.target = this.lookAtObject;
      }
    }

    const hipsNode = vrm.humanoid?.getNormalizedBoneNode("hips");
    if (hipsNode) {
      this.hipsBasePos.copy(hipsNode.position);
    } else {
      this.hipsBasePos.set(0, CANONICAL_HIPS_Y, 0);
    }

    this.vrm = vrm;
    this.scene.add(vrm.scene);
    vrm.scene.updateMatrixWorld(true);
    this.restFootMinY = this.measureMinFootWorldY(vrm);
    this.smoothedFloorOffsetY = 0;
    this.syncSkeletonVisibility();

    // Auto-bind previously loaded .vrma animation onto the newly dropped avatar
    if (this.vrma && this.mode === "vrma") {
      this.bindVRMAToCurrentVRM();
    }
    return vrm;
  }

  async loadVRMAFromUrl(
    url: string,
    label = "clip.vrma"
  ): Promise<{ duration: number; boneTracks: number; exprTracks: number }> {
    const gltf = await this.loader.loadAsync(url);
    const vrmAnimations = gltf.userData.vrmAnimations as VRMAnimation[] | undefined;
    if (!vrmAnimations || vrmAnimations.length === 0) {
      throw new Error("File does not contain a valid VRMC_vrm_animation clip.");
    }
    this.vrma = vrmAnimations[0];
    this.vrmaLabel = label;
    this.vrmaTime = 0;
    this.vrmaPaused = false;
    this.setMode("vrma");

    return {
      duration: this.vrma.duration,
      boneTracks: this.vrma.humanoidTracks.rotation.size,
      exprTracks: this.vrma.expressionTracks.preset.size,
    };
  }

  private bindVRMAToCurrentVRM(): void {
    if (!this.vrm || !this.vrma) return;
    this.mixer?.stopAllAction();
    this.mixer = new THREE.AnimationMixer(this.vrm.scene);
    const clip = createVRMAnimationClip(this.vrma, this.vrm);
    const action = this.mixer.clipAction(clip);
    action.reset();
    action.play();
    this.vrmaAction = action;
    this.mixer.setTime(this.vrmaTime);
  }

  setVRMAPaused(paused: boolean): void {
    this.vrmaPaused = paused;
  }

  seekVRMA(timeSec: number): void {
    if (!this.vrma) return;
    const dur = Math.max(this.vrma.duration, 1e-4);
    this.vrmaTime = Math.max(0, Math.min(dur, timeSec));
    if (this.mixer) {
      this.mixer.setTime(this.vrmaTime);
    }
    if (this.skeletonRig.root.visible) {
      this.skeletonRig.applyVRMAnimation(this.vrma, this.vrmaTime);
    }
  }

  setVRMASpeed(speed: number): void {
    this.vrmaSpeed = Math.max(0.1, Math.min(3.0, speed));
  }

  getVRMAState(): VRMAPlaybackState {
    const expressions: Record<string, number> = {};
    if (this.vrma) {
      for (const [name, track] of this.vrma.expressionTracks.preset.entries()) {
        expressions[name] = Math.max(0, Math.min(1, sampleNumberTrack(track, this.vrmaTime)));
      }
    }
    return {
      loaded: this.vrma !== null,
      label: this.vrmaLabel,
      paused: this.vrmaPaused,
      time: this.vrmaTime,
      duration: this.vrma?.duration ?? 0,
      speed: this.vrmaSpeed,
      expressions,
    };
  }

  resetPose(): void {
    this.subframeQueue = [];
    this.activeSubframe = null;
    this.smoothedFloorOffsetY = 0;
    this.skeletonRig.resetPose();
    if (!this.vrm) return;
    this.mixer?.stopAllAction();
    this.vrm.humanoid?.resetNormalizedPose();
    const hips = this.vrm.humanoid?.getNormalizedBoneNode("hips");
    if (hips) {
      hips.position.copy(this.hipsBasePos);
    }
    if (this.vrm.expressionManager) {
      for (const expr of this.vrm.expressionManager.expressions) {
        this.vrm.expressionManager.setValue(expr.expressionName, 0);
      }
    }
    this.vrm.update(0.016);
  }

  enqueueSubframes(subframes: VRMSubframe[]): void {
    for (const sf of subframes) {
      this.subframeQueue.push(sf);
    }
    if (this.subframeQueue.length > 10) {
      this.subframeQueue.splice(0, this.subframeQueue.length - 6);
    }
  }

  update(deltaTime: number): void {
    if (this.mode === "vrma") {
      if (this.vrma) {
        const dur = Math.max(this.vrma.duration, 1e-4);
        if (!this.vrmaPaused) {
          this.vrmaTime = (this.vrmaTime + deltaTime * this.vrmaSpeed) % dur;
        }
        if (this.mixer) {
          this.mixer.setTime(this.vrmaTime);
        }
        if (this.skeletonRig.root.visible) {
          this.skeletonRig.applyVRMAnimation(this.vrma, this.vrmaTime);
        }
      }
      this.vrm?.update(deltaTime);
      return;
    }

    // Live duplex mode
    if (this.subframeQueue.length === 0) {
      // Never let idle elapsed time accumulate and burst-skip newly arriving subframes
      this.subframeElapsed = Math.min(this.subframeElapsed, this.subframeDt);
    } else {
      this.subframeElapsed += deltaTime;
      while (this.subframeElapsed >= this.subframeDt && this.subframeQueue.length > 0) {
        this.activeSubframe = this.subframeQueue.shift() ?? null;
        this.subframeElapsed -= this.subframeDt;
      }
    }

    if (this.activeSubframe) {
      const slerpAlpha = 1.0 - Math.exp(-18.0 * deltaTime);
      if (this.skeletonRig.root.visible) {
        this.skeletonRig.applySubframe(this.activeSubframe, slerpAlpha);
      }
      if (this.vrm) {
        this.applySubframeToVRM(this.activeSubframe, slerpAlpha);
      }
    }

    this.vrm?.update(deltaTime);
  }

  private measureMinFootWorldY(vrm: VRM): number {
    const footBones: VRMHumanBoneName[] = ["leftFoot", "rightFoot", "leftToes", "rightToes"];
    let minY = Infinity;
    for (const b of footBones) {
      const node =
        vrm.humanoid?.getNormalizedBoneNode(b) ?? vrm.humanoid?.getRawBoneNode(b);
      if (!node) continue;
      node.getWorldPosition(this.tmpFootPos);
      if (Number.isFinite(this.tmpFootPos.y) && this.tmpFootPos.y < minY) {
        minY = this.tmpFootPos.y;
      }
    }
    return Number.isFinite(minY) ? minY : 0;
  }

  private applySubframeToVRM(sf: VRMSubframe, slerpAlpha: number): void {
    if (!this.vrm) return;
    // VRMUtils.rotateVRM0 rotates scene.y by PI while normalized bone space stays in VRM 0.x (-Z).
    // Conjugate (x, y, z, w) -> (-x, y, -z, w) and hips (x, y, z) -> (-x, y, -z) to match three-vrm-animation.
    const isVrm0 = this.vrm.meta?.metaVersion === "0";
    const xzSign = isVrm0 ? -1 : 1;

    // 1. Humanoid normalized bone rotations (proportion-independent across VRM 1.0 & 0.x avatars)
    if (this.vrm.humanoid) {
      for (const [boneName, qArr] of Object.entries(sf.bones_quat)) {
        const node = this.vrm.humanoid.getNormalizedBoneNode(boneName as VRMHumanBoneName);
        if (!node) continue;
        this.tmpQuat.set(qArr[0] * xzSign, qArr[1], qArr[2] * xzSign, qArr[3]).normalize();
        node.quaternion.slerp(this.tmpQuat, slerpAlpha);
      }

      const hips = this.vrm.humanoid.getNormalizedBoneNode("hips");
      if (hips && sf.hips_position) {
        const hipsScale = this.hipsBasePos.y > 0.05 ? this.hipsBasePos.y / CANONICAL_HIPS_Y : 1.0;
        const maxXZ = 0.1 * hipsScale;
        const dx = THREE.MathUtils.clamp(sf.hips_position[0] * xzSign * hipsScale, -maxXZ, maxXZ);
        const dz = THREE.MathUtils.clamp(sf.hips_position[2] * xzSign * hipsScale, -maxXZ, maxXZ);
        let hx = this.hipsBasePos.x + dx;
        const hy = this.hipsBasePos.y + sf.hips_position[1] * hipsScale;
        let hz = this.hipsBasePos.z + dz;

        // Home-anchored horizontal grounding when both feet are planted (no ratcheting drift)
        if (sf.foot_contact && sf.foot_contact[0] && sf.foot_contact[1]) {
          hx = THREE.MathUtils.lerp(hx, this.hipsBasePos.x, 0.28);
          hz = THREE.MathUtils.lerp(hz, this.hipsBasePos.z, 0.28);
        }

        hips.position.set(hx, hy + this.smoothedFloorOffsetY, hz);

        // True world-space floor grounding for full_body_52 so lowest foot stays cleanly on y = restFootMinY
        if (sf.foot_contact) {
          this.vrm.scene.updateMatrixWorld(true);
          const curMinFootY = this.measureMinFootWorldY(this.vrm);
          const errY = THREE.MathUtils.clamp(this.restFootMinY - curMinFootY, -0.18, 0.18);
          this.smoothedFloorOffsetY = THREE.MathUtils.lerp(
            this.smoothedFloorOffsetY,
            THREE.MathUtils.clamp(this.smoothedFloorOffsetY + errY, -0.22, 0.22),
            0.35
          );
          hips.position.y = hy + this.smoothedFloorOffsetY;
        }
      }
    }

    // 2. Semantic emotions + decoupled 30 Hz lip-sync visemes
    const exprMgr = this.vrm.expressionManager;
    if (exprMgr) {
      let maxViseme = 0;
      for (const [key, val] of Object.entries(sf.expressions)) {
        if (VISEME_KEYS.has(key)) maxViseme = Math.max(maxViseme, val);
      }
      const emotionMouthScale = 1.0 - 0.35 * maxViseme;

      for (const [key, val] of Object.entries(sf.expressions)) {
        const scaled = VISEME_KEYS.has(key) || key === "blink" ? val : val * emotionMouthScale;
        exprMgr.setValue(key, Math.max(0, Math.min(1, scaled)));
      }
    }

    // 3. Eye gaze (`lookAt` yaw/pitch -> world target in front of avatar head)
    if (sf.look_at) {
      const yawRad = THREE.MathUtils.degToRad(sf.look_at.yaw_deg);
      const pitchRad = THREE.MathUtils.degToRad(sf.look_at.pitch_deg);
      const dist = 2.0;
      this.lookAtObject.position.set(
        Math.sin(yawRad) * dist,
        1.45 - Math.sin(pitchRad) * dist,
        Math.cos(yawRad) * dist
      );
    }
  }
}
