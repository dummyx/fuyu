import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { VRMAvatarController, type ViewerMode } from "./avatar_controller";
import { FuyuDuplexClient } from "./duplex_socket";
import type { DuplexActingPacket } from "./types";

const SERVER_HTTP = "http://127.0.0.1:8765";
const SERVER_WS = "ws://127.0.0.1:8765/ws/duplex?format=json";
const EMOTIONS = ["happy", "angry", "sad", "relaxed", "surprised"];

interface CardPreset {
  id: string;
  label: string;
  lang: string;
  prompt: string;
}

interface VRMAPreset {
  id: string;
  label: string;
  url: string;
  size_bytes: number;
}

interface VoicePreset {
  id: string;
  label: string;
  filename: string;
}

// 1. Setup Three.js Viewport
const canvas = document.getElementById("viewport") as HTMLCanvasElement;
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0e14);

const camera = new THREE.PerspectiveCamera(32, window.innerWidth / window.innerHeight, 0.1, 20.0);
camera.position.set(-0.22, 1.38, 2.05);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(-0.22, 1.24, 0.0);
controls.enableDamping = true;
controls.update();

const dirLight = new THREE.DirectionalLight(0xffffff, 1.8);
dirLight.position.set(1.2, 2.2, 1.8);
scene.add(dirLight);
scene.add(new THREE.AmbientLight(0xdbeafe, 0.75));
scene.add(new THREE.GridHelper(6, 12, 0x263248, 0x18202f));
scene.add(new THREE.AxesHelper(0.35));

const avatar = new VRMAvatarController(scene);

// 2. Build Emotion Meters & HUD references
const barsContainer = document.getElementById("emotion-bars")!;
const barFills: Record<string, HTMLDivElement> = {};
for (const emo of EMOTIONS) {
  const row = document.createElement("div");
  row.className = "bar-row";
  row.innerHTML = `<span class="bar-label">${emo}</span><div class="bar-track"><div class="bar-fill"></div></div>`;
  barsContainer.appendChild(row);
  barFills[emo] = row.querySelector(".bar-fill") as HTMLDivElement;
}

const stateEl = document.getElementById("hud-state")!;
const actEl = document.getElementById("hud-act")!;
const latencyEl = document.getElementById("hud-latency")!;
const vaEl = document.getElementById("hud-va")!;
const transcriptEl = document.getElementById("transcript")!;

const tabLive = document.getElementById("tab-live") as HTMLButtonElement;
const tabVrma = document.getElementById("tab-vrma") as HTMLButtonElement;
const panelLive = document.getElementById("panel-live") as HTMLDivElement;
const panelVrma = document.getElementById("panel-vrma") as HTMLDivElement;
const chkSkeleton = document.getElementById("chk-skeleton") as HTMLInputElement;

const btnConnect = document.getElementById("btn-connect") as HTMLButtonElement;
const btnMic = document.getElementById("btn-mic") as HTMLButtonElement;
const micStatusEl = document.getElementById("mic-status")!;
const micLevelFill = document.getElementById("mic-level-fill") as HTMLDivElement;
const micDeviceSel = document.getElementById("mic-device") as HTMLSelectElement;
const chkSpeakFirst = document.getElementById("chk-speak-first") as HTMLInputElement;
const voiceSelect = document.getElementById("voice-select") as HTMLSelectElement;
const btnVrmaPlay = document.getElementById("btn-vrma-play") as HTMLButtonElement;
const vrmaScrub = document.getElementById("vrma-scrub") as HTMLInputElement;
const vrmaTimeEl = document.getElementById("vrma-time")!;
const vrmaSpeedSel = document.getElementById("vrma-speed") as HTMLSelectElement;
const vrmaPresetsRow = document.getElementById("vrma-presets-row")!;

const cardSelect = document.getElementById("card-select") as HTMLSelectElement;
const cardPrompt = document.getElementById("card-prompt") as HTMLTextAreaElement;

let transcriptText = "";
let emaLatencyMs = 0;
let cardPresets: CardPreset[] = [];

function setEmotionBars(emotions: Record<string, number>): void {
  for (const emo of EMOTIONS) {
    const w = emotions[emo] ?? 0;
    barFills[emo].style.width = `${Math.round(Math.max(0, Math.min(1, w)) * 100)}%`;
  }
}

function switchMode(mode: ViewerMode): void {
  avatar.setMode(mode);
  tabLive.classList.toggle("active", mode === "live");
  tabVrma.classList.toggle("active", mode === "vrma");
  panelLive.classList.toggle("hidden", mode !== "live");
  panelVrma.classList.toggle("hidden", mode !== "vrma");
  if (mode === "vrma") {
    stateEl.textContent = "vrma-inspector";
  }
}

tabLive.addEventListener("click", () => switchMode("live"));
tabVrma.addEventListener("click", () => switchMode("vrma"));

chkSkeleton.addEventListener("change", () => {
  avatar.setShowSkeleton(chkSkeleton.checked);
});

document.getElementById("btn-tpose")!.addEventListener("click", () => {
  avatar.resetPose();
  transcriptEl.textContent = "Reset avatar to canonical VRM 1.0 T-pose (+Z forward).";
});

// 3. Connect Fuyu Duplex WebSocket Client
const client = new FuyuDuplexClient({
  onStatus: (status) => {
    if (avatar.getMode() === "live") {
      stateEl.textContent = status;
    }
    btnConnect.textContent = status === "connected" ? "Disconnect" : "Connect";
  },
  onMicState: (active, mode, info) => {
    btnMic.textContent = active ? `Stop Mic (${mode})` : "Start Mic (AEC)";
    btnMic.classList.toggle("active-mic", active);
    micStatusEl.textContent = active ? `Mic: ${info ?? mode}` : "Mic: off";
    if (!active) {
      micLevelFill.style.width = "0%";
    }
  },
  onMicLevel: (rms) => {
    const pct = Math.min(100, Math.round(Math.sqrt(Math.max(0, rms)) * 220));
    micLevelFill.style.width = `${pct}%`;
  },
  onMicWarning: (msg) => {
    transcriptEl.textContent = msg;
  },
  onPacket: (pkt: DuplexActingPacket, interPacketMs: number) => {
    if (avatar.getMode() !== "live") return;
    avatar.enqueueSubframes(pkt.vrm_subframes);
    stateEl.textContent = pkt.duplex_state;
    actEl.textContent = pkt.semantic.act_tag;
    setEmotionBars(pkt.semantic.emotion);

    const vSign = pkt.semantic.valence >= 0 ? "+" : "";
    const aSign = pkt.semantic.arousal >= 0 ? "+" : "";
    vaEl.textContent = `Valence: ${vSign}${pkt.semantic.valence.toFixed(2)} · Arousal: ${aSign}${pkt.semantic.arousal.toFixed(2)}`;

    if (interPacketMs > 0 && interPacketMs < 2000) {
      emaLatencyMs = emaLatencyMs === 0 ? interPacketMs : 0.85 * emaLatencyMs + 0.15 * interPacketMs;
      latencyEl.textContent = `${Math.round(emaLatencyMs)} ms/tick`;
    }

    if (pkt.text_delta) {
      transcriptText = (transcriptText + pkt.text_delta).slice(-280);
      transcriptEl.textContent = transcriptText;
    }
  },
});

btnConnect.addEventListener("click", () => {
  if (client.isConnected()) {
    client.disconnect();
    btnConnect.textContent = "Connect";
    btnMic.textContent = "Start Mic (AEC)";
    btnMic.classList.remove("active-mic");
  } else {
    switchMode("live");
    client.connect(SERVER_WS);
  }
});

document.getElementById("btn-sim")!.addEventListener("click", () => {
  client.simulateUserSpeech();
});

document.getElementById("btn-reset")!.addEventListener("click", () => {
  client.resetSession();
  transcriptText = "";
  transcriptEl.textContent = "Session reset.";
});

async function refreshMicDevices(): Promise<void> {
  const inputs = await FuyuDuplexClient.listAudioInputs();
  const prev = micDeviceSel.value;
  micDeviceSel.innerHTML = `<option value="">Default Microphone</option>`;
  inputs.forEach((dev, idx) => {
    const opt = document.createElement("option");
    opt.value = dev.deviceId;
    opt.textContent = dev.label || `Microphone ${idx + 1}`;
    micDeviceSel.appendChild(opt);
  });
  if (prev && inputs.some((d) => d.deviceId === prev)) {
    micDeviceSel.value = prev;
  }
}

btnMic.addEventListener("click", async () => {
  try {
    if (!client.isMicActive() && !client.isConnected()) {
      switchMode("live");
      client.connect(SERVER_WS);
    }
    const active = await client.toggleMic(micDeviceSel.value || undefined);
    if (active) {
      void refreshMicDevices();
    }
  } catch (err) {
    const name = err instanceof Error ? err.name : "Error";
    const msg = err instanceof Error ? err.message : String(err);
    micStatusEl.textContent = "Mic: blocked";
    micLevelFill.style.width = "0%";
    btnMic.textContent = "Start Mic (AEC)";
    btnMic.classList.remove("active-mic");
    const hint =
      name === "NotAllowedError" || name === "PermissionDeniedError" || msg.includes("unavailable")
        ? " Open http://localhost:5173 in Chrome or Safari and allow macOS Microphone access (embedded IDE tabs often block getUserMedia)."
        : "";
    transcriptEl.textContent = `Mic error (${name}): ${msg}.${hint}`;
  }
});

micDeviceSel.addEventListener("change", async () => {
  if (!client.isMicActive()) return;
  try {
    await client.toggleMic(); // stop current track
    await client.toggleMic(micDeviceSel.value || undefined);
  } catch (err) {
    transcriptEl.textContent = `Failed to switch microphone: ${String(err)}`;
  }
});

chkSpeakFirst.addEventListener("change", () => {
  if (client.isConnected()) {
    client.configureSession({
      system_prompt: cardPrompt.value.trim() || undefined,
      speak_first: chkSpeakFirst.checked,
    });
    transcriptText = "";
    transcriptEl.textContent = chkSpeakFirst.checked
      ? "Speak-first enabled & Haru-4B session reset."
      : "Listen-first enabled & Haru-4B session reset.";
  }
});

// 4. Server Character Cards, Voice Reference WAV Upload, and .VRMA QA Presets
async function fetchServerMetadata(): Promise<void> {
  try {
    const cardsResp = await fetch(`${SERVER_HTTP}/api/cards`);
    if (cardsResp.ok) {
      const data = (await cardsResp.json()) as { cards: CardPreset[] };
      cardPresets = data.cards;
      cardSelect.innerHTML = "";
      for (const c of cardPresets) {
        const opt = document.createElement("option");
        opt.value = c.id;
        opt.textContent = c.label;
        cardSelect.appendChild(opt);
      }
      if (cardPresets.length > 0) {
        cardPrompt.value = cardPresets[0].prompt;
      }
    }
  } catch {
    cardSelect.innerHTML = `<option value="">Start fuyu-server to load cards</option>`;
  }

  try {
    const voicesResp = await fetch(`${SERVER_HTTP}/api/voices`);
    if (voicesResp.ok) {
      const data = (await voicesResp.json()) as {
        active: string;
        active_duration_s: number;
        voices: VoicePreset[];
      };
      voiceSelect.innerHTML = `<option value="none">Voice: Unconditioned (none)</option>`;
      for (const v of data.voices) {
        const opt = document.createElement("option");
        opt.value = v.id;
        opt.textContent = `Voice: ${v.label}`;
        voiceSelect.appendChild(opt);
      }
      if (data.active === "custom") {
        const opt = document.createElement("option");
        opt.value = "custom";
        opt.textContent = `Voice: Custom (${data.active_duration_s}s)`;
        voiceSelect.appendChild(opt);
      }
      voiceSelect.value = data.active || "none";
    }
  } catch {
    // Ignore when server is offline
  }

  try {
    const vrmaResp = await fetch(`${SERVER_HTTP}/api/vrma-presets`);
    if (vrmaResp.ok) {
      const data = (await vrmaResp.json()) as { presets: VRMAPreset[] };
      vrmaPresetsRow.innerHTML = "";
      for (const preset of data.presets) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = preset.label;
        btn.addEventListener("click", () => {
          void loadVRMAUrl(`${SERVER_HTTP}${preset.url}`, preset.label);
        });
        vrmaPresetsRow.appendChild(btn);
      }
    }
  } catch {
    // Offline local .vrma file loading still works without the server
  }
}

cardSelect.addEventListener("change", () => {
  const found = cardPresets.find((c) => c.id === cardSelect.value);
  if (found) cardPrompt.value = found.prompt;
});

document.getElementById("btn-apply-card")!.addEventListener("click", () => {
  const prompt = cardPrompt.value.trim();
  if (!prompt) return;
  client.configureSession({ system_prompt: prompt, speak_first: chkSpeakFirst.checked });
  transcriptText = "";
  transcriptEl.textContent = "Applied new character card and reset Haru-4B session.";
});

voiceSelect.addEventListener("change", async () => {
  const vid = voiceSelect.value;
  if (!vid || vid === "custom") return;
  try {
    const resp = await fetch(`${SERVER_HTTP}/api/voices/${encodeURIComponent(vid)}`, {
      method: "POST",
    });
    if (!resp.ok) {
      transcriptEl.textContent = `Failed to select voice: ${await resp.text()}`;
      return;
    }
    const info = (await resp.json()) as { active: string; duration_s: number };
    client.resetSession();
    transcriptText = "";
    transcriptEl.textContent =
      info.active === "none"
        ? "Cleared voice reference (unconditioned) & reset session."
        : `Voice reference set to ${info.active} (${info.duration_s}s) & session reset.`;
  } catch (err) {
    transcriptEl.textContent = `Voice selection error: ${String(err)}`;
  }
});

document.getElementById("ref-wav-file")!.addEventListener("change", async (ev) => {
  const file = (ev.target as HTMLInputElement).files?.[0];
  if (!file) return;
  transcriptEl.textContent = `Uploading voice reference: ${file.name}...`;
  try {
    const buf = await file.arrayBuffer();
    const resp = await fetch(`${SERVER_HTTP}/api/reference-audio`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: buf,
    });
    if (!resp.ok) {
      const err = await resp.text();
      transcriptEl.textContent = `Voice reference upload failed: ${err}`;
      return;
    }
    const info = (await resp.json()) as { duration_s: number; warning?: string };
    client.resetSession();
    const warn = info.warning ? ` Note: ${info.warning}` : "";
    transcriptEl.textContent = `Voice reference loaded (${info.duration_s}s @ 24 kHz) & session reset.${warn}`;
    void fetchServerMetadata();
  } catch (err) {
    transcriptEl.textContent = `Voice reference upload error: ${String(err)}`;
  }
});

// 5. .VRM & .VRMA File Loaders + Drag-and-Drop
async function handleVRMFile(file: File): Promise<void> {
  const url = URL.createObjectURL(file);
  try {
    await avatar.loadVRMFromUrl(url);
    chkSkeleton.checked = avatar.isSkeletonVisible();
    const ver = avatar.getVRMMetaVersion() ?? "?";
    transcriptEl.textContent = `Loaded VRM ${ver} avatar: ${file.name}`;
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function loadVRMAUrl(url: string, label: string): Promise<void> {
  try {
    const info = await avatar.loadVRMAFromUrl(url, label);
    switchMode("vrma");
    vrmaScrub.max = String(Math.max(info.duration, 0.01));
    vrmaScrub.value = "0";
    btnVrmaPlay.textContent = "Pause";
    actEl.textContent = label;
    transcriptEl.textContent = `Loaded .VRMA (${label}): ${info.duration.toFixed(2)}s · ${info.boneTracks} bones · ${info.exprTracks} expressions`;
  } catch (err) {
    transcriptEl.textContent = `Failed to load .VRMA: ${String(err)}`;
  }
}

async function handleVRMAFile(file: File): Promise<void> {
  const url = URL.createObjectURL(file);
  try {
    await loadVRMAUrl(url, file.name);
  } finally {
    URL.revokeObjectURL(url);
  }
}

document.getElementById("vrm-file")!.addEventListener("change", (ev) => {
  const file = (ev.target as HTMLInputElement).files?.[0];
  if (file) void handleVRMFile(file);
});

document.getElementById("vrma-file")!.addEventListener("change", (ev) => {
  const file = (ev.target as HTMLInputElement).files?.[0];
  if (file) void handleVRMAFile(file);
});

btnVrmaPlay.addEventListener("click", () => {
  const st = avatar.getVRMAState();
  const nextPaused = !st.paused;
  avatar.setVRMAPaused(nextPaused);
  btnVrmaPlay.textContent = nextPaused ? "Play" : "Pause";
});

vrmaScrub.addEventListener("input", () => {
  avatar.seekVRMA(parseFloat(vrmaScrub.value));
});

vrmaSpeedSel.addEventListener("change", () => {
  avatar.setVRMASpeed(parseFloat(vrmaSpeedSel.value));
});

window.addEventListener("dragover", (ev) => ev.preventDefault());
window.addEventListener("drop", (ev) => {
  ev.preventDefault();
  const files = ev.dataTransfer?.files;
  if (!files) return;
  for (const file of Array.from(files)) {
    const low = file.name.toLowerCase();
    if (low.endsWith(".vrm")) void handleVRMFile(file);
    else if (low.endsWith(".vrma") || low.endsWith(".glb")) void handleVRMAFile(file);
  }
});

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

window.addEventListener("pagehide", () => client.disconnect());
window.addEventListener("beforeunload", () => client.disconnect());

void fetchServerMetadata();
void refreshMicDevices();

// 6. Render Loop (60–120 FPS)
const clock = new THREE.Clock();
function animate(): void {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.1);
  controls.update();
  avatar.update(dt);

  if (avatar.getMode() === "vrma") {
    const st = avatar.getVRMAState();
    if (st.loaded) {
      vrmaScrub.value = st.time.toFixed(2);
      vrmaTimeEl.textContent = `${st.time.toFixed(2)} / ${st.duration.toFixed(2)}s`;
      setEmotionBars(st.expressions);
    }
  }

  renderer.render(scene, camera);
}
animate();
