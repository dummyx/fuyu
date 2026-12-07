/** TypeScript types mirroring the canonical `fuyu.duplex.v1` wire protocol. */

export type DuplexState = "listening" | "speaking" | "backchannel" | "interrupted";

export interface AudioChunk {
  sample_rate: number;
  samples: number;
  encoding: "pcm_f32le" | "pcm_s16le" | "silence";
  data_b64: string;
}

export interface LookAtTarget {
  yaw_deg: number;
  pitch_deg: number;
}

export interface SemanticActingState {
  act_tag: string;
  act_confidence: number;
  valence: number;
  arousal: number;
  emotion: Record<string, number>;
}

export interface VRMSubframe {
  subframe_idx: number;
  offset_ms: number;
  hips_position: [number, number, number];
  bones_quat: Record<string, [number, number, number, number]>;
  expressions: Record<string, number>;
  look_at: LookAtTarget;
  foot_contact?: [boolean, boolean] | null;
}

export interface DuplexActingPacket {
  schema: "fuyu.duplex.v1";
  seq: number;
  timestamp_ms: number;
  profile: string;
  duplex_state: DuplexState;
  text_delta: string;
  audio: AudioChunk;
  semantic: SemanticActingState;
  vrm_subframes: VRMSubframe[];
}
