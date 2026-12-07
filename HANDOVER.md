# Fuyu v2 — Colab Training Handover

**Prepared:** 2026-12-07 (on local Apple Silicon M5 Max)
**Status:** **Phase 0 + Phase 1 COMPLETE & VERIFIED** → Ready for **Phase 2 → Phase 5** training on Google Colab CUDA.

---

## 1. Objective & Architecture

Upgrade **Fuyu** from a frozen-backbone co-speech generator (`upper_body_22`, 1-tick MLP) into **Native Fuyu v2**: a single-pass, native 4-stream embodied full-duplex acting model on `higurashi-ai/Haru-4B` (`7.5 Hz` backbone / `30 Hz` VRM output, `full_body_52` 317-D + `27-D` face/gaze) where meaningful acting — spontaneous greetings/waves, iconic gestures (*big/small*, *left/right*), shrugs, attentive stillness, empathetic backchannels, and explicit requests — **emerges natively from the LLM's multimodal representation**, with **zero runtime ASR, command router, or clip library**.

```text
7.5 Hz step t (133.3 ms):
  token[t-1]        ──► lm.embed_tokens (2560)  ──┐
  model_audio[t-1]  ──► model_audio_proj (2560) ──┼─► (+) ──► Qwen3_5TextModel (+ LoRA r=16) ──► h_t (2560)
  user_audio[t]     ──► user_audio_proj (2560)  ──┤               │
  z_body_face[t-1]  ──► motion_proj (0-init fc2) ─┘               ├─► Text logits + Haru Audio MeanFlow (unchanged)
                                                                  ├─► [Train-only aux] Contrastive align(proj(h_t), caption_emb)
                                                                  └─► ActionChunkMeanFlowDiT (H=12 ticks = 1.6s, d=512, 6L)
                                                                        • Outputs z_{t:t+12} ∈ R^{12 × 80} (2–4 dual-CFG steps)
                                                                        • Executes tick 0 immediately (133 ms barge-in)
                                                                          │
                                                                          ▼
                                                              Factored Causal 30 Hz VRM VAE (ChannelLayerNorm)
                                                                ├─► BodyVAE (64-D) -> 4 × 317-D (52 bones 6D + hips + 2 foot contacts)
                                                                └─► FaceVAE (16-D) -> 4 × 27-D  (5 VRM emo + 10 FLAME + 9 FAU + 2 gaze + 1 blink)
```

### Target Metrics (v1 Verified Baseline vs. v2 Targets)

| Metric | Verified v1 (`upper_body_22`) | Native Fuyu v2 Target (`full_body_52 + face`) |
| :--- | :---: | :---: |
| **Live latency (`Haru-4B` MLX, M5 Max)** | `50.2 ms` avg / `58.5 ms` p95 (`60.1 ms` max) | **`< 80 ms` avg / `< 110 ms` p95** (`< 133.3 ms`) |
| **30 s silent idle root drift** | Fixed in Phase 0 | **`< 1.5 cm` XZ drift, `< 3°` yaw drift** |
| **Body VAE MPJPE / Geodesic Rot** | `20.744 mm` / `9.755°` (22 bones) | **`<= 25 mm` / `<= 11°`** (all 52 bones incl. 30 fingers) |
| **VAE boundary / inner vel & recon jerk** | `0.1817 / 0.1827 m/s` (`0.99×`), `38.038 m/s³` | **`0.90–1.15×`**, **`<= 45 m/s³`** |
| **Generated jerk ratio (gen / GT)** | `34.842 / 31.501` (`1.11×`) | **`0.80–1.30×`** |
| **BEAT2 FK diversity / Beat Consistency** | `0.9098×` / `0.5553` | Preserved or improved |
| **Interruption hand speed drop ratio** | `0.7189` (jerk `31.833 m/s³`) | Preserved (`< 0.80`) |
| **Motion-X++ text-to-motion retrieval (R@3)** | N/A | **`> 50%`** on 32-way held-out batch |
| **Voice fluency after Phase 4 LoRA** | Base `Haru-4B` | No regression (KL-bounded logit drift) |

---

## 2. Current State (Verified on Mac M5 Max, 2026-12-07)

- **v1 Baseline Checkpoints (local Mac, gitignored):**
  - `checkpoints/stage0_motion_vae.pt` (`52 MB`) — 100-epoch `upper_body_22` `CausalVRMMotionVAE` with `ChannelLayerNorm` + causal 30 Hz refiner.
  - `checkpoints/stage1_acting_heads.pt` (`193 MB`) — `SemanticActingHead` + `MotionMeanFlowHead` (batched CFG sampler `steps=4, cfg=1.5, noise=0.75`, `interrupt_noise_scale_mult=0.35`).
  - Evaluated on **6 unseen speakers** (`987` files, `2,961` windows, `outputs/eval_metrics.json`): `emotion_mae=0.0796`, `emotion_macro_f1=0.426`, `act_accuracy=0.8239`, `act_macro_f1=0.3876`.
- **Phase 0 — Idle Drift Fix & Foot-Pinning (DONE):**
  - `src/fuyu/modeling/fuyu_for_acting.py`: added `idle_noise_scale_mult=0.20`, `idle_recenter_strength=0.85` to `FuyuConfig`, `idle_blend` in `FuyuStreamState`, smooth noise damping + `hips` XZ soft-centering & root yaw recentering during quiet `LISTENING`.
  - `web/src/avatar_controller.ts`: lightweight horizontal slip damping (`pinnedHipsXZ`) when `sf.foot_contact` (`full_body_52`) has a planted foot (no-op on `upper_body_22`).
- **Phase 1 — Multi-Dataset Retargeting & Unified Loader (DONE):**
  - `src/fuyu/data/retarget_smplx_vrm.py`: added `root_pre_rot`, `FACE_FEATURE_DIM = 27`, `resample_motion_sequence`, `smplx322_to_vrm` (`_R_ZUP_TO_YUP`), `smplh_to_vrm` (`_R_OPENCV_TO_YUP` + explicit 3-zero-joint insertion at SMPL-X indices `22..24` before fingers `25..54`), and `canonicalize_face_features`.
  - `src/fuyu/modeling/haru_backbone.py`: added `HaruMLXBackbone.extract_text_embedding(text, max_tokens=128) -> np.ndarray (2560,) fp16`.
  - `src/fuyu/data/prepare_motionx.py` & `src/fuyu/data/prepare_seamless.py`: crash-safe, resumable `.npz` builders.
  - `src/fuyu/data/dataset.py`: updated `DuplexActingDataset` (100% backwards-compatible with legacy BEAT2 `.npz` files; broadcasts `caption_emb -> haru_hidden` when `haru_hidden` is absent) + added `extract_source_group_id`, `split_source_files`, and `MultiSourceActingDataset`.
  - `src/fuyu/runtime/server.py`: registered optional `VRMA_QA_PRESETS` entries `motionx_wave` and `seamless_actor`.
  - **Calibrated `.vrma` QA previews verified:**
    - `outputs/preview_motionx_wave.vrma` (`haa500__arm_wave_13_clip1.npz`, 4.13 s): unit quats `[1.0, 1.0]`, `head - hips Y = +0.582 m`, hands forward `+Z`, right hand max `+0.601 m`, 30 finger bones active (`46.2°` mean / `74.7°` max ROM).
    - `outputs/preview_seamless_dyadic.vrma` (`seamless__V00_S0696_I00000542_P0847__c02.npz`, 15.0 s): unit quats `[1.0, 1.0]`, `head - hips Y = +0.464 m`, hands forward `+Z`, 30 finger bones active (`55.7°` mean / `104.2°` max ROM).
- **Test & Build Status:**
  - `uv run ruff check src tests` → **All checks passed**
  - `uv run pytest -v` → **27 / 27 passed** (includes 30 s idle drift bound, SMPLX-322 & SMPL-H 30-finger retargeting, and `MultiSourceActingDataset` compat/masks tests)
  - `npm --prefix web run build` → **`tsc --noEmit && vite build` passed**

---

## 3. Cached Dataset Inventory & Unified Tensor Contract

**Total cached:** `7,723` `.npz` files | `86.16 h` | `21.97 GiB`

| Source | Local Path | Clips | Hours | Size | Split Group Key | License |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **BEAT2** | `data/beat2_vrm/` | 4,098 | 79.11 h | 20.97 GiB (`21G`) | Speaker-disjoint (19 train / 6 val) | Non-commercial research |
| **Motion-X++** | `data/motionx_vrm/` | 3,495 | 5.82 h | 0.72 GiB (`740M`) | Clip-stem (`base_clip_stem`) | `CC-BY-NC-SA 4.0` |
| **Seamless Interaction** (dev) | `data/seamless_vrm/` | 130 | 1.23 h (73.8 min) | 0.28 GiB (`285M`) | Session-disjoint (`S####`) | `CC-BY-NC 4.0` |

> **Keep all uploaded dataset mirrors private** due to the non-commercial licenses above.

### `MultiSourceActingDataset` Batch Contract (`src/fuyu/data/dataset.py`)

Every sample returned by `DuplexActingDataset` and `MultiSourceActingDataset` (with `profile_name="full_body_52"`, `window_ticks=T`, `4T` 30 Hz frames) exposes identical keys:

- `motion_30hz`: `(4T, 317)` float32 — 52 bones × 6D rotation (`312`) + hips delta XYZ (`3`) + L/R foot contact (`2`)
- `face_30hz`: `(4T, 27)` float32 — canonical face/gaze tensor:
  - `0:5`: VRM emotion presets `[happy, angry, sad, relaxed, surprised]` in `[0, 1]`
  - `5:15`: `tanh(0.25 * flame_top10)`
  - `15:24`: 9 expressive micro-FAU channels (indices `[0, 1, 2, 4, 5, 6, 9, 12, 19]` from 24-D `FAUValue`, scaled `× 0.5`, clamped `[0, 1]`)
  - `24:26`: gaze `[yaw_deg, pitch_deg] / 30.0` clamped `[-1, 1]`
  - `26:27`: blink in `[0, 1]`
- `haru_hidden`: `(T, 2560)` float32 (real 7.5 Hz `Haru-4B` hidden states on BEAT2/Seamless; broadcast `caption_emb` on Motion-X++)
- `audio_latent`: `(T, 64)` float32 (zeros on Motion-X++)
- `user_audio_latent`: `(T, 64)` float32
- `has_audio_mask`: `(T,)` bool (`True` on BEAT2 & Seamless, `False` on Motion-X++)
- `has_face_mask`: `(T,)` bool
- `caption_emb`: `(2560,)` float32 (frozen `Haru-4B` text embedding; zeros on legacy BEAT2)
- `source_id`: `()` long (`0=beat2`, `1=motionx`, `2=seamless`)
- Semantic targets: `emotion (T, 5)`, `valence_arousal (T, 2)`, `act_idx (T,)`, `look_at_deg (T, 2)`, `blink (T, 1)`, `duplex_role (T,)`

### Known Data Caveats
1. **`Motion-X++` `"bow"` false positives (~1,039 clips):** `_ACT_PATTERNS` in `src/fuyu/data/prepare_motionx.py:39` matched `"bow"` on string-instrument clips (`music__Play_Viola*`, `Play_the_violin*`, `Play_Bass*`, `Play_Gaohu*`). Continuous `motion_30hz`, `face_30hz`, `caption_text`, and `caption_emb` are completely clean. Fix the regex and run a fast metadata-only `act_idx` relabel pass before Phase 3/4.
2. **`Seamless` dev slice is single-participant (`paired=0`):** `0000.tar` + `0001.tar` from `facebook/seamless-interaction` `improvised/dev` had 22 distinct interactions (shuffled WebDataset shards), so `user_audio_latent` is zero while `duplex_role` carries real speech-energy speaking vs. listening tags.
3. **Never rewrite legacy `data/beat2_vrm/*.npz` (`21 GiB`):** `DuplexActingDataset` already synthesizes missing v2 keys (`face_30hz`, `has_audio_mask`, `has_face_mask`, `caption_emb`, `source_id`) on the fly.

---

## 4. Moving Code & Data to Colab + Environment Setup

> **Repo note:** `.gitignore` intentionally excludes `data/`, `checkpoints/`, `outputs/`, `third_party/`, `*.pt`, `*.safetensors`, `*.vrm`, and `*.vrma`. The 22 GiB cached datasets (`beat2_vrm.tar`, `motionx_vrm.tar`, `seamless_vrm.tar`) are already uploaded to Google Drive at **`My Drive/fuyu/datasets`** (`/content/drive/MyDrive/fuyu/datasets` once mounted in Colab).

### A. Colab Runtime Setup (Linux + CUDA)
1. Mount Google Drive in Colab (if not already mounted):
   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   ```
   Verify GPU, local SSD space, and Drive tar files:
   ```bash
   nvidia-smi && df -h /content && ls -lh /content/drive/MyDrive/fuyu/datasets
   ```
2. Install repo dependencies (**do NOT install `mlx` on Linux/CUDA** — `mlx` is Apple Silicon only):
   ```bash
   pip install -U uv
   uv pip install --system -e ".[dev,haru]"
   # Verify tests pass before editing:
   ruff check src tests && pytest -v
   ```
3. Untar datasets from Google Drive onto **Colab local SSD** (`data/` inside the repo — **never** train directly over `/content/drive` FUSE, which stalls on 7,723 small `.npz` files):
   ```bash
   mkdir -p data
   tar -xf /content/drive/MyDrive/fuyu/datasets/beat2_vrm.tar -C data
   tar -xf /content/drive/MyDrive/fuyu/datasets/motionx_vrm.tar -C data
   tar -xf /content/drive/MyDrive/fuyu/datasets/seamless_vrm.tar -C data
   ```
4. Set up persistent checkpoint backups on Google Drive so Colab disconnects never lose training progress:
   ```bash
   export BACKUP_DIR=/content/drive/MyDrive/fuyu/checkpoints
   mkdir -p "$BACKUP_DIR"
   ```
5. **Only needed for Phase 4 (or optional Phase 1 CUDA data prep):** clone `higurashi-ai/Haru` at the verified commit used locally and install the PyTorch `haru` package (note `haru-speech` requires `torch>=2.6` and `transformers>=5.16`):
   ```bash
   git clone https://github.com/higurashi-ai/Haru.git third_party/Haru
   git -C third_party/Haru checkout 69442f20726c72d72c43e8ed09328dfe2aec1772
   uv pip install --system -e third_party/Haru/haru
   ```

---

## 5. Execution Plan for Colab (Phases 2 → 5)

Execute in order. Every training script MUST support `--device auto`, CUDA `bf16` AMP (fallback `fp16`/fp32 on T4), `--resume`, EMA weights, and periodic checkpoint backup to `BACKUP_DIR`.

### Step A — Quick Data QA Fix (Before Phase 3)
- Tighten `_ACT_PATTERNS` for `"bow"` in `src/fuyu/data/prepare_motionx.py` so string-instrument clips (`music` subset or violin/viola/cello/bass/gaohu/erhu bow mentions) are NOT tagged as greeting `bow`.
- Run a fast metadata-only script over `data/motionx_vrm/*.npz` to update `act_idx` in place (atomic write) without re-running Haru-4B or retargeting.

### Step B — Optional Phase 1 Scale-Up (Skip unless user asks)
- Current `86.16 h` (`4,098` BEAT2 + `3,495` Motion-X++ + `130` Seamless) is sufficient to train and validate Phases 2–5 first.
- If scaling up Motion-X++ (up to `24,830` clips) or Seamless (`improvised` matched A/B pairs) on Colab, add a `--backend torch` flag to `src/fuyu/data/prepare_motionx.py` and `src/fuyu/data/prepare_seamless.py` backed by `Haru4BBackbone` (`src/fuyu/modeling/haru_backbone.py:585`).

### Step C — Phase 2: Factored Causal `full_body_52 + Face` VRM VAE v2
- **Pure PyTorch (works on T4 / L4 / A100; fastest in `bf16` on L4/A100).**
- Build `FactoredCausalVRMVAE` (keeping legacy `CausalVRMMotionVAE` intact for backwards compatibility with `checkpoints/stage0_motion_vae.pt`):
  - `BodyVAE`: `64-D` latent (`7.5 Hz`) ↔ `4 × 317-D` (`30 Hz`, 52 bones incl. 30 fingers + hips delta + 2 foot contacts), `ChannelLayerNorm` + causal 30 Hz refiner.
  - `FaceVAE`: `16-D` latent (`7.5 Hz`) ↔ `4 × 27-D` (`30 Hz`), loss masked by `has_face_mask`.
  - Losses: geodesic/rot6d + sharpened FK joint positions (with explicit wrist/finger & foot-contact weighting) + velocity/jerk smoothness + KL warmup.
- Train jointly via `MultiSourceActingDataset` + leak-free `split_source_files` (`beat2: 0.45`, `motionx: 0.35`, `seamless: 0.20`).
- Save to `checkpoints/v2_stage0_factored_vae.pt` (plus `_latest.pt` & Drive backup).
- **Acceptance gates:**
  - Held-out `full_body_52` `MPJPE <= 25 mm`, geodesic rotation `<= 11°` across all 52 bones.
  - Tick-boundary / inner velocity ratio in `[0.90, 1.15]`, recon jerk `<= 45 m/s³`.
  - Unit test verifying causal streaming decode == offline batch decode on `FactoredCausalVRMVAE`.

### Step D — Phase 3: Receding-Horizon Action-Chunk MeanFlow DiT (`H=12` ticks = `1.6 s`)
- **Pure PyTorch (works on T4 / L4 / A100; fastest in `bf16` on L4/A100).**
- Build `ActionChunkMeanFlowDiT` (`d=512`, `6` layers, `H=12` ticks = `1.6 s` chunk, latent dim `80 = 64 body + 16 face`):
  - Predicts `z_{t:t+12} ∈ R^{12 × 80}` in `2–4` MeanFlow steps; at runtime executes tick 0 immediately (`133 ms` barge-in latency) while conditioning on sliding `z_history`.
  - Independent modality dropout during training: `audio_ctx` 40%, `z_history` 50%, `h_t` 15% (plus `has_audio_mask` zeroing audio conditioning on Motion-X++ clips).
  - Disentangled dual-CFG at inference (`s_sem` for semantic/text-hidden guidance vs. `s_aud` for audio-prosody guidance).
  - Train-only auxiliary InfoNCE contrastive alignment `align(proj(h_t), caption_emb)` on Motion-X++ & captioned Seamless clips.
  - 2-step receding-horizon rollout consistency loss so multi-tick generation stays stable without drifting.
  - Wire into `FuyuForDuplexActing` (preserving legacy v1 checkpoint loading path).
- Save to `checkpoints/v2_stage1_action_dit.pt` (plus `_latest.pt` & Drive backup).
- **Acceptance gates:**
  - `Motion-X++` 32-way held-out text-to-motion retrieval **`R@3 > 50%`**.
  - Generated / GT jerk ratio in `[0.80, 1.30]`; `BEAT2` FK diversity & Beat Consistency preserved.
  - 30 s silent `LISTENING` idle drift `< 1.5 cm` XZ and `< 3°` yaw.

### Step E — Phase 4: Native 4th Stream (`motion_proj`) + `Haru-4B` LoRA (`r=16`)
- **GPU requirement:** **A100 (40/80 GB) / H100 recommended**; feasible on L4 (24 GB) with gradient checkpointing + CPU/4-bit frozen teacher; **skip on T4 (16 GB)** and stop after Phase 3 + Phase 5 eval.
- Implement full PyTorch CUDA `bf16` + `peft` training in `src/fuyu/train/train_joint_lora.py` (currently a config stub) on `third_party/Haru/haru` (`HaruModel`):
  - Add 4th stream `motion_proj` (`80 -> hidden -> 2560`, zero-initialized `fc2`) summed into `Haru-4B`'s 7.5 Hz input embedding alongside `embed_tokens + model_audio_proj + user_audio_proj`.
  - Rank-16 LoRA on Qwen3.5 projections (`q_proj, k_proj, v_proj, o_proj`), gradient checkpointing enabled.
  - Frozen-teacher KL voice-preservation loss on text/audio logits + 50% audio-only duplex replay mix so Haru's spoken fluency does not regress.
  - **Export for Mac `haru_mlx`:** save PEFT adapter (`checkpoints/v2_haru_lora_adapter/`), `motion_proj` weights (`checkpoints/v2_motion_proj.pt`), **and** a merged standard Hugging Face `safetensors` directory (`checkpoints/v2_haru_lora_merged/`) so local Mac inference loads natively in `haru_mlx` + `model.lm.compile()` with zero MLX backward-pass issues.

### Step F — Phase 5: Eval Suite, QA `.vrma` Export & Verification
- Extend `src/fuyu/eval/metrics.py`:
  - Per-source evaluation (`BEAT2`, `Motion-X++` 32-way R@3, `Seamless` dyadic).
  - 7-scenario semantic canary suite (`wave`, `shrug`, `nod`, `big/small`, `point left/right`, `attentive idle`, `barge-in`).
- Save `outputs/v2_eval_metrics.json` and export calibrated `full_body_52` `.vrma` previews (`outputs/v2_canary_wave.vrma`, `outputs/v2_canary_shrug.vrma`, `outputs/v2_beat2_gen.vrma`) with FK + finger ROM verification.
- Keep `fuyu.duplex.v1` WebSocket protocol, `.vrma` 1.0 export, `web/` viewer, and v1 `stage0`/`stage1` checkpoint loading backwards-compatible.
- Update `README.md` with v2 training/eval results and run `ruff check src tests && pytest -v`.

---

## 6. Returning Artifacts to Local Mac

Live real-time serving (`fuyu-server --backend mlx` + Vite VRM viewer) remains on the Mac. After Colab training finishes, push code changes via git and download only these compact artifacts back to `<repo-root>/`:

- `checkpoints/v2_stage0_factored_vae.pt`
- `checkpoints/v2_stage1_action_dit.pt`
- `checkpoints/v2_motion_proj.pt` and `checkpoints/v2_haru_lora_merged/` *(if Phase 4 ran)*
- `outputs/v2_eval_metrics.json`
- `outputs/v2_*.vrma` (for visual inspection in the local `.VRMA Inspector`)

---

## 7. Repository File Map

| Path | Role |
| :--- | :--- |
| `src/fuyu/data/retarget_smplx_vrm.py` | SMPL-X / SMPLX-322 / SMPL-H (30 fingers) → VRM 1.0 + `FACE_FEATURE_DIM=27` |
| `src/fuyu/data/prepare_{beat2,motionx,seamless}.py` | Offline `.npz` dataset builders |
| `src/fuyu/data/dataset.py` | `DuplexActingDataset`, `MultiSourceActingDataset`, leak-free `split_source_files` |
| `src/fuyu/modeling/motion_vae.py` | v1 `CausalVRMMotionVAE` (keep intact; add v2 factored VAE alongside or in new module) |
| `src/fuyu/modeling/motion_meanflow.py` | v1 `MotionMeanFlowHead` (add v2 `ActionChunkMeanFlowDiT` alongside or in new module) |
| `src/fuyu/modeling/semantic_head.py` | Causal 7.5 Hz emotion / act / gaze / blink head |
| `src/fuyu/modeling/fuyu_for_acting.py` | Top-level model, Phase 0 idle recentering, streaming state |
| `src/fuyu/modeling/haru_backbone.py` | `HaruMLXBackbone` (Mac), `Haru4BBackbone` (CUDA PyTorch), `MockHaruBackbone` |
| `src/fuyu/train/train_motion_vae.py` | Stage 0 VAE training (`select_device`, `ModelEMA`, cosine scheduler) |
| `src/fuyu/train/train_acting_heads.py` | Stage 1 acting heads training |
| `src/fuyu/train/train_joint_lora.py` | Stage 2 / Phase 4 `Haru-4B` PEFT LoRA stub (implement in Phase 4) |
| `src/fuyu/eval/metrics.py` | Evaluation harness (`evaluate_checkpoint`) |
| `src/fuyu/runtime/server.py` | FastAPI + WebSocket `fuyu.duplex.v1` server & `VRMA_QA_PRESETS` |
| `src/fuyu/vrm/{spec,kinematics,protocol,vrma_io}.py` | VRM profiles (`upper_body_22`, `full_body_52`), FK, rot6d, `.vrma` 1.0 I/O |
| `tests/test_upgrades.py` (+ 4 test files) | 27 passing unit tests |
| `web/src/avatar_controller.ts` | Three.js VRM viewer controller (incl. Phase 0 `full_body_52` foot-pinning) |

---

## 8. Guardrails & Verification Commands

- **GPU tier check first:** Run `nvidia-smi`. On **A100/H100**, run Steps A → C → D → E → F. On **L4 (24 GB)**, run Steps A → C → D → F (and Step E only with gradient checkpointing + offloaded KL teacher). On **T4 (16 GB)**, run Steps A → C → D → F and skip Step E (Phase 4).
- **Disconnect safety:** Always save `_latest.pt` + best checkpoint to persistent storage (Drive or private HF) every few epochs and support `--resume`.
- **Backwards compatibility:** Never break `fuyu.duplex.v1`, `.vrma` 1.0 roundtrip, `upper_body_22` v1 checkpoints, or legacy `data/beat2_vrm/*.npz` loading.
- **After every code change:**
  ```bash
  ruff check src tests && pytest -v
  ```
