import type { AudioChunk, DuplexActingPacket } from "./types";

export interface DuplexCallbacks {
  onPacket: (pkt: DuplexActingPacket, interPacketMs: number) => void;
  onStatus: (status: string) => void;
  onMicLevel?: (rms: number, sentFrames: number) => void;
  onMicState?: (active: boolean, mode: "worklet" | "script" | "off", info?: string) => void;
  onMicWarning?: (message: string) => void;
}

export interface SessionConfigOptions {
  system_prompt?: string;
  speak_first?: boolean;
  eop_bias?: number;
}

const TARGET_SAMPLE_RATE = 24000;
const SEND_FRAME_SAMPLES = 1600; // ~66.7 ms @ 24 kHz

/**
 * Anti-aliased resampler to 24 kHz:
 * - Downsampling (e.g. 48 kHz -> 24 kHz): boxcar-averages every input bin [i*ratio, (i+1)*ratio),
 *   matching official haru_mlx pairwise averaging so high-frequency mic noise does not alias.
 * - Upsampling: linear interpolation.
 */
function resampleTo24k(input: Float32Array, srcRate: number, dstRate: number): Float32Array {
  if (srcRate === dstRate || input.length === 0) return input;
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(outLen);
  if (ratio > 1.0) {
    for (let i = 0; i < outLen; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.min(input.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
      let sum = 0;
      for (let j = start; j < end; j++) {
        sum += input[j];
      }
      out[i] = sum / (end - start);
    }
  } else {
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const lo = Math.floor(pos);
      const hi = Math.min(input.length - 1, lo + 1);
      const frac = pos - lo;
      out[i] = input[lo] * (1 - frac) + input[hi] * frac;
    }
  }
  return out;
}

/**
 * WebSocket + WebAudio client for Fuyu's 7.5 Hz `fuyu.duplex.v1` stream.
 * Captures echo-cancelled mic via `AudioWorkletNode` (resampling to 24 kHz PCM16)
 * and schedules jitter-buffered 24 kHz model audio downstream.
 */
export class FuyuDuplexClient {
  private ws: WebSocket | null = null;
  private audioCtx: AudioContext | null = null;
  private nextPlayTime = 0;
  private micStream: MediaStream | null = null;
  private micSource: MediaStreamAudioSourceNode | null = null;
  private micWorklet: AudioWorkletNode | null = null;
  private micScriptFallback: ScriptProcessorNode | null = null;
  private micMuteGain: GainNode | null = null;
  private micMode: "worklet" | "script" | "off" = "off";
  private workletLoaded = false;
  private micSentFrames = 0;
  private micChunkCount = 0;
  private micPeakRms = 0;
  private micSilentWarned = false;
  private activeSources = new Set<AudioBufferSourceNode>();
  private pending24k: number[] = [];
  private lastPacketPerfMs = 0;
  private callbacks: DuplexCallbacks;

  static async listAudioInputs(): Promise<MediaDeviceInfo[]> {
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.enumerateDevices !== "function") {
      return [];
    }
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      return devices.filter((d) => d.kind === "audioinput");
    } catch {
      return [];
    }
  }

  constructor(callbacks: DuplexCallbacks) {
    this.callbacks = callbacks;
  }

  isConnected(): boolean {
    return this.ws !== null && this.ws.readyState === WebSocket.OPEN;
  }

  getMicMode(): "worklet" | "script" | "off" {
    return this.micMode;
  }

  isMicActive(): boolean {
    return this.micStream !== null;
  }

  private ensureAudioContext(): AudioContext {
    if (!this.audioCtx || this.audioCtx.state === "closed") {
      // Use native OS sample rate (typically 48 kHz on macOS) so WebRTC AEC & mic capture
      // never fail on hardware sample-rate mismatch; playback & capture resample cleanly.
      this.audioCtx = new AudioContext();
      this.workletLoaded = false;
      this.nextPlayTime = this.audioCtx.currentTime + 0.05;
    }
    return this.audioCtx;
  }

  connect(url = "ws://127.0.0.1:8765/ws/duplex?format=json"): void {
    this.disconnect();
    const ctx = this.ensureAudioContext();
    void ctx.resume();
    this.nextPlayTime = ctx.currentTime + 0.05;
    this.lastPacketPerfMs = 0;

    const ws = new WebSocket(url);
    ws.onopen = () => this.callbacks.onStatus("connected");
    ws.onclose = () => this.callbacks.onStatus("disconnected");
    ws.onerror = () => this.callbacks.onStatus("error");
    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        const now = performance.now();
        const deltaMs = this.lastPacketPerfMs > 0 ? now - this.lastPacketPerfMs : 0;
        this.lastPacketPerfMs = now;
        const pkt = JSON.parse(ev.data) as DuplexActingPacket;
        this.playAudioChunk(pkt.audio);
        this.callbacks.onPacket(pkt, deltaMs);
      }
    };
    this.ws = ws;
  }

  flushPlayback(): void {
    for (const src of this.activeSources) {
      try {
        src.stop();
      } catch {
        // Already stopped
      }
      src.disconnect();
    }
    this.activeSources.clear();
    if (this.audioCtx) {
      this.nextPlayTime = this.audioCtx.currentTime + 0.06;
    }
  }

  disconnect(): void {
    this.stopMic();
    this.flushPlayback();
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    if (this.audioCtx) {
      void this.audioCtx.close();
      this.audioCtx = null;
      this.workletLoaded = false;
    }
  }

  resetSession(): void {
    this.flushPlayback();
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "reset" }));
    }
  }

  configureSession(opts: string | SessionConfigOptions): void {
    this.flushPlayback();
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      const payload = typeof opts === "string" ? { system_prompt: opts } : opts;
      this.ws.send(JSON.stringify({ type: "configure", ...payload }));
    }
  }

  simulateUserSpeech(): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "simulate_user_speech" }));
    }
  }

  private pushMicFloat32(samples: Float32Array, srcRate: number): void {
    if (samples.length === 0) return;
    let sumSq = 0;
    for (let i = 0; i < samples.length; i++) {
      const s = samples[i];
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / samples.length);
    this.micChunkCount += 1;
    if (rms > this.micPeakRms) this.micPeakRms = rms;
    if (!this.micSilentWarned && this.micChunkCount >= 45 && this.micPeakRms < 1e-5) {
      this.micSilentWarned = true;
      this.callbacks.onMicState?.(true, this.micMode, "silent (0.000)!");
      this.callbacks.onMicWarning?.(
        "Mic is sending pure digital silence (0.000 RMS). Pick a different Mic Input above, check macOS mute, or open http://localhost:5173 in Chrome/Safari.",
      );
    }
    this.callbacks.onMicLevel?.(rms, this.micSentFrames);

    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    const pcm24 = resampleTo24k(samples, srcRate, TARGET_SAMPLE_RATE);
    for (let i = 0; i < pcm24.length; i++) {
      this.pending24k.push(pcm24[i]);
    }
    while (this.pending24k.length >= SEND_FRAME_SAMPLES) {
      const chunk = this.pending24k.splice(0, SEND_FRAME_SAMPLES);
      const pcm16 = new Int16Array(SEND_FRAME_SAMPLES);
      for (let i = 0; i < SEND_FRAME_SAMPLES; i++) {
        const clamped = Math.max(-1, Math.min(1, chunk[i]));
        pcm16[i] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
      }
      this.ws.send(pcm16.buffer);
      this.micSentFrames += 1;
    }
  }

  async toggleMic(deviceId?: string): Promise<boolean> {
    if (this.micStream) {
      this.stopMic();
      return false;
    }
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      throw new Error(
        "Microphone API unavailable in this browser/origin. Open http://localhost:5173 in Chrome or Safari.",
      );
    }

    const ctx = this.ensureAudioContext();
    await ctx.resume();

    try {
      const audioConstraints: MediaTrackConstraints = {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      };
      if (deviceId) {
        audioConstraints.deviceId = { exact: deviceId };
      }
      try {
        this.micStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
      } catch (err) {
        if (err instanceof DOMException && err.name === "OverconstrainedError") {
          this.micStream = await navigator.mediaDevices.getUserMedia({
            audio: deviceId ? { deviceId: { ideal: deviceId } } : true,
          });
        } else {
          throw err;
        }
      }

      for (const track of this.micStream.getAudioTracks()) {
        track.onended = () => this.stopMic();
      }

      const src = ctx.createMediaStreamSource(this.micStream);
      this.micSource = src;
      this.pending24k = [];
      this.micSentFrames = 0;
      this.micChunkCount = 0;
      this.micPeakRms = 0;
      this.micSilentWarned = false;

      // Zero-gain sink keeps graph active without EVER looping mic audio to speakers
      const muteGain = ctx.createGain();
      muteGain.gain.value = 0;
      muteGain.connect(ctx.destination);
      this.micMuteGain = muteGain;

      const actualRate = ctx.sampleRate;
      if (ctx.audioWorklet) {
        try {
          if (!this.workletLoaded) {
            await ctx.audioWorklet.addModule("/mic-processor.js");
            this.workletLoaded = true;
          }
          const worklet = new AudioWorkletNode(ctx, "fuyu-mic-processor");
          worklet.port.onmessage = (ev: MessageEvent<Float32Array>) => {
            this.pushMicFloat32(ev.data, actualRate);
          };
          src.connect(worklet);
          worklet.connect(muteGain);
          this.micWorklet = worklet;
          this.micMode = "worklet";
          const rateKhz = Math.round(actualRate / 1000);
          this.callbacks.onMicState?.(true, "worklet", `${rateKhz} kHz · worklet`);
          return true;
        } catch {
          // Fall back to ScriptProcessorNode if AudioWorklet fails to initialize
        }
      }

      const proc = ctx.createScriptProcessor(2048, 1, 1);
      proc.onaudioprocess = (ev) => {
        this.pushMicFloat32(ev.inputBuffer.getChannelData(0), actualRate);
      };
      src.connect(proc);
      proc.connect(muteGain);
      this.micScriptFallback = proc;
      this.micMode = "script";
      const rateKhz = Math.round(actualRate / 1000);
      this.callbacks.onMicState?.(true, "script", `${rateKhz} kHz · script`);
      return true;
    } catch (err) {
      this.stopMic();
      throw err;
    }
  }

  private stopMic(): void {
    const wasActive = this.micStream !== null || this.micMode !== "off";
    if (this.micWorklet) {
      this.micWorklet.port.onmessage = null;
      this.micWorklet.disconnect();
      this.micWorklet = null;
    }
    if (this.micScriptFallback) {
      this.micScriptFallback.onaudioprocess = null;
      this.micScriptFallback.disconnect();
      this.micScriptFallback = null;
    }
    if (this.micSource) {
      this.micSource.disconnect();
      this.micSource = null;
    }
    if (this.micMuteGain) {
      this.micMuteGain.disconnect();
      this.micMuteGain = null;
    }
    if (this.micStream) {
      for (const track of this.micStream.getTracks()) {
        track.onended = null;
        track.stop();
      }
      this.micStream = null;
    }
    this.pending24k = [];
    this.micSentFrames = 0;
    this.micMode = "off";
    if (wasActive) {
      this.callbacks.onMicState?.(false, "off");
      this.callbacks.onMicLevel?.(0, 0);
    }
  }

  private playAudioChunk(chunk: AudioChunk): void {
    if (!this.audioCtx || chunk.encoding === "silence" || !chunk.data_b64) return;
    if (this.audioCtx.state === "suspended") {
      void this.audioCtx.resume();
    }
    const raw = atob(chunk.data_b64);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);

    const floatData = new Float32Array(chunk.samples);
    if (chunk.encoding === "pcm_s16le") {
      const view = new DataView(bytes.buffer);
      for (let i = 0; i < chunk.samples; i++) {
        floatData[i] = view.getInt16(i * 2, true) / 32767.0;
      }
    } else {
      floatData.set(new Float32Array(bytes.buffer));
    }

    const buf = this.audioCtx.createBuffer(1, floatData.length, chunk.sample_rate);

    const now = this.audioCtx.currentTime;
    let discontinuous = false;
    // Underrun recovery (80 ms cushion) OR upper lag cap (snap back if > 380 ms behind)
    if (this.nextPlayTime < now || this.nextPlayTime - now > 0.38) {
      this.nextPlayTime = now + 0.08;
      discontinuous = true;
    }
    if (discontinuous && floatData.length > 72) {
      for (let i = 0; i < 72; i++) {
        floatData[i] *= i / 72;
      }
    }
    buf.copyToChannel(floatData, 0);

    const src = this.audioCtx.createBufferSource();
    src.buffer = buf;
    src.connect(this.audioCtx.destination);
    this.activeSources.add(src);
    src.onended = () => {
      this.activeSources.delete(src);
      src.disconnect();
    };
    src.start(this.nextPlayTime);
    this.nextPlayTime += buf.duration;
  }
}
