# Fuyu

**Fuyu** is a native **7.5 Hz full-duplex acting model** built on [`higurashi-ai/Haru-4B`](https://huggingface.co/higurashi-ai/Haru-4B) that generates synchronized speech, semantically coherent emotion, communicative acts, gaze, lip-sync visemes, and 30 Hz 3D humanoid motion tailored directly for **VRM 1.0 / 0.x** avatars.

## Where the Motion & Emotion Come From

1. **Real `higurashi-ai/Haru-4B` Backbone (`HaruMLXBackbone`)**:
   Runs natively on Apple Silicon Metal via `haru_mlx` (~51.5 ms avg / 62.9 ms p95 per 133.3 ms frame on M5 Max with 4-step batched CFG + 512-dim 30 Hz-refined VAE + CPU multilingual teacher), exposing the real 7.5 Hz Qwen3.5-4B unified duplex state `h_t` (2560-D), 64-D model & user audio latents, 24 kHz speech, and live text tokens.
2. **Cache-Once `full_body_52` Multilingual Human Mocap + Full-Duplex Pairs (`haiyangliu0/BEAT2` -> VRM 1.0)**:
   [`prepare_beat2.py`](src/fuyu/data/prepare_beat2.py) downloads real 30 FPS human SMPL-X 55-joint body/hand mocap, FLAME facial expressions, `.TextGrid` word timestamps, `sem/*.txt` gesture spans, and audio from `haiyangliu0/BEAT2` (`2,048` paired clips across English, Japanese, Chinese, Spanish). It stores **all 52 VRM 1.0 bones + real FK foot contacts** once (`full_body_52`), slices `upper_body_22` on the fly in [`dataset.py`](src/fuyu/data/dataset.py), saves raw `user_audio_latent`, `ser_emotion`, `text_emotion`, `script_emotion`, `flame_top_pcs`, and `text_tokens`, uses parallel HF prefetching + batched SER/text inference + atomic crash-safe skip-on-resume, and builds **speaker-disjoint** listening (`role="user"`) and interruption (`role="duplex"`) sequences using language-matched official Haru character cards.
3. **Real Pretrained Multilingual Semantic Emotion Engine (`RealSemanticEmotionEngine`)**:
   Fuses pretrained **Acoustic Speech Emotion Recognition** (`superb/wav2vec2-base-superb-er`) on both Haru's speech and the user's speech with **Multilingual Text Emotion Classification** (`AnasAlokla/multilingual_go_emotions`, with automatic offline fallback to `j-hartmann/emotion-english-distilroberta-base`) and EN/JA/ZH/ES discourse-act cues.
4. **Trained Neural Acting Heads**:
   - **Stage 0 (`CausalVRMMotionVAE`)**: 512-dim, 4-ResBlock strictly causal VAE with per-timestep `ChannelLayerNorm` (infinite-stream causality) and a strictly causal 30 Hz temporal refinement head, compressing 30 Hz VRM 6D rotations into 7.5 Hz 64-D latents with hand/head-weighted differentiable VRM Forward Kinematics + physical-unit velocity/acceleration/jerk and tick-boundary continuity losses, speaker-disjoint validation, warmup cosine LR, EMA weights, and `--resume` support.
   - **Stage 1 (`SemanticActingHead` + `MotionMeanFlowHead`)**: Causal temporal GRU semantic head (salience-weighted emotion + focal act loss + rare-act weighted window sampling) paired with a CFG-capable `MotionMeanFlowHead` conditioned on `h_t`, `audio_latent`, `user_audio_latent`, semantic signals, and 4-tick motion history `z_{t-4:t-1}` with temporal velocity smoothness loss.

## Standardized Output Formats

1. **Real-Time Duplex Stream (`fuyu.duplex.v1`)**: WebSocket MessagePack / JSON packets emitted every `133.33 ms`, containing `duplex_state`, `text_delta`, 24 kHz `audio`, `semantic` state, and 4 `vrm_subframes` @ 30 Hz.
2. **Offline / Engine Animation Export (`.vrma`)**: Spec-compliant glTF 2.0 binary + `VRMC_vrm_animation` 1.0 (`humanoid.humanBones`, `expressions.preset` via X-translation, `lookAt` rotation node), compatible with `@pixiv/three-vrm-animation`, Unity `UniVRM`, and Blender.

## Quick Start (Local Apple Silicon MLX + MPS)

### 1. Environment Setup

```bash
uv sync --extra mlx --extra dev
git clone --depth 1 https://github.com/higurashi-ai/Haru third_party/Haru
uv pip install --no-deps -e third_party/Haru/haru_mlx
```

### 2. Prepare `full_body_52` BEAT2 Data (Resumable), Train & Evaluate

```bash
# Quick bilingual subset (36 EN + 18 JA + duplex pairs; ~3 min on M5 Max, instant resume)
uv run python -m fuyu.data.prepare_beat2 \
  --subsets beat_english_v2.0.0 beat_japanese_v2.0.0 \
  --max-clips 36 18 --storage-profile full_body_52 \
  --include-duplex --prefetch-workers 6 --out-dir data/beat2_vrm

# Full 4-language BEAT2 scale-up (all 2,048 speaking clips across 25 speakers + duplex pairs; crash-safe resumable)
uv run python -m fuyu.data.prepare_beat2 \
  --subsets beat_english_v2.0.0 beat_japanese_v2.0.0 beat_chinese_v2.0.0 beat_spanish_v2.0.0 \
  --max-clips 1620 66 310 52 --storage-profile full_body_52 \
  --include-duplex --prefetch-workers 6 --out-dir data/beat2_vrm

# Stage 0: Train Causal VRM Motion VAE (slices upper_body_22 or full_body_52 on the fly; supports --resume [--reset-schedule])
uv run python -m fuyu.train.train_motion_vae \
  --data-dir data/beat2_vrm --out checkpoints/stage0_motion_vae.pt \
  --profile upper_body_22 --hidden-dim 512 --res-blocks 4 \
  --epochs 100 --batch-size 64 --lr 3e-4 --window-ticks 30 --samples-per-clip 3 --device mps

# Stage 1: Train Temporal GRU Semantic & CFG Motion MeanFlow heads (supports --resume)
uv run python -m fuyu.train.train_acting_heads \
  --data-dir data/beat2_vrm --vae-ckpt checkpoints/stage0_motion_vae.pt \
  --out checkpoints/stage1_acting_heads.pt --profile upper_body_22 \
  --epochs 40 --batch-size 32 --lr 2e-4 --window-ticks 24 --samples-per-clip 3 --vel-loss-weight 0.15 --weighted-sampling --device mps

# Optional: Train full-body 52-bone checkpoints directly from the same cached data/beat2_vrm/
# uv run python -m fuyu.train.train_motion_vae --data-dir data/beat2_vrm --out checkpoints/stage0_motion_vae_full52.pt --profile full_body_52 --hidden-dim 512 --res-blocks 4 --epochs 60 --batch-size 64 --lr 3e-4 --window-ticks 30 --samples-per-clip 3 --device mps && uv run python -m fuyu.train.train_acting_heads --data-dir data/beat2_vrm --vae-ckpt checkpoints/stage0_motion_vae_full52.pt --out checkpoints/stage1_acting_heads_full52.pt --profile full_body_52 --epochs 40 --batch-size 32 --lr 2e-4 --window-ticks 24 --samples-per-clip 3 --vel-loss-weight 0.15 --weighted-sampling --device mps

# Objective Evaluation Harness on held-out speaker-disjoint validation split
uv run python -m fuyu.eval.metrics \
  --data-dir data/beat2_vrm --ckpt checkpoints/stage1_acting_heads.pt \
  --steps 4 --cfg-scale 1.5 --noise-scale 0.75 \
  --device mps --out outputs/eval_metrics.json
```

### 3. Run the Live Duplex Server, `.VRMA` Inspector & VRM Web Viewer

```bash
# Terminal 1: Start Fuyu with real Haru-4B (MLX) + trained Stage 1 checkpoint + CPU SER/Text teacher
uv run fuyu-server --backend mlx --ckpt checkpoints/stage1_acting_heads.pt --port 8765

# Terminal 2: Start the Three.js + @pixiv/three-vrm viewer
cd web && npm install && npm run dev
```

Open `http://localhost:5173`:
- **Live Duplex tab**: Uses `AudioWorkletNode` with echo cancellation (`echoCancellation: true`), multilingual **Character Card** selector (`/api/cards`), **Voice Reference `.WAV`** upload (`/api/reference-audio`), and live `.VRMA` export.
- **`.VRMA Inspector` tab**: Drop any `.vrm` (VRM 1.0 or VRM 0.x) and/or `.vrma` file — or click the server QA presets (`BEAT2 Ground Truth`, `Fuyu Live Neural`) — with Play/Pause, timeline scrubbing, playback speed, and a built-in **3D Debug Skeleton (`+Z`)**.

### 4. Run Tests

```bash
uv run ruff check src tests
uv run pytest -v
```
