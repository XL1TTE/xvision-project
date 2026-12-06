<div align="center">

# 🎯 XVISION

**A unified MLOps forge and live vision dashboard — train YOLO detectors, benchmark them, export ONNX artifacts, and run real-time person tracking in one place.**

[![Python Version](https://img.shields.io/badge/python-3.11-blue?logo=python)](https://www.python.org/)
[![Ultralytics](https://img.shields.io/badge/engine-YOLOv8-yellow?logo=ultralytics)](https://docs.ultralytics.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/Export-ONNX-005CED?logo=onnx)](https://onnx.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<p align="center">
  <a href="#key-features">Key Features</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#web-dashboard">Web Dashboard</a> •
  <a href="#cli-usage">CLI Usage</a> •
  <a href="#live-inference">Live Inference</a> •
  <a href="#dataset-formats">Dataset Formats</a> •
  <a href="#architecture">Architecture</a>
</p>

---

</div>

## 💡 What is XVISION?

**XVISION** is a unified computer vision workbench built around two halves:

1. **Forge** — an isolated, session-driven environment to **train, fine-tune, evaluate ($mAP$), and export** YOLOv8 person detectors as standardized **`.onnx`** artifacts.
2. **Vision** — a live inference pipeline consuming video files (or YouTube streams via an optional extra) with **BoT-SORT tracking** and optional appearance Re-Identification, rendered straight into the browser.

One project, one web dashboard, one CLI. Everything is artifact-driven: the live pipeline consumes any ONNX detector that proves itself valid — nothing is hard-wired to a specific model.

---

## ✨ Key Features

- ⚡ **Zero-Config Hardware Selection**: Automatically detects NVIDIA CUDA GPUs and falls back to CPU; ONNX Runtime picks the best execution provider for live inference.
- 🧠 **YOLO-Only Forge**: Ultralytics YOLOv8-n/s variants fine-tuned from COCO-pretrained weights; single-class (person) training out of the box.
- 📁 **Isolated MLOps Sessions**: Every run lives under `.xvisor/sessions/<session_id>/` with independent checkpoints, metrics, and exports. Session state is **derived from artifacts on read** — the training tool's own files are the single source of truth.
- 🔁 **Additional-Epoch Resumption**: Continue a session from its latest checkpoint for any number of extra epochs (weights carry over; the optimizer restarts fresh — the UI auto-lowers LR to avoid the bump).
- 🎯 **Decoupled Accuracy Testing**: Evaluates $AP_{50}$, $AP_{75}$, $mAP_{50:95}$, precision and recall using standard 11-point interpolated Precision-Recall curves, with a live Frame Inspector.
- 📦 **Multi-Format Ingestion**: Training imagery from loose image directories, video files (`.mp4`, `.avi`, `.mov`, `.mkv`), or `.zip` / `.tar` archives — uploaded straight through the browser.
- 🏷️ **Dual Annotation Support**: Transparently parses **COCO JSON** and **MOTChallenge TXT**.
- 🔌 **Purpose-Validated Artifacts**: Any user-supplied ONNX is accepted after behavioral validation (graph contract + probe inference) — no metadata manifests required.
- 🏃 **BoT-SORT Tracking**: ByteTrack-style cascade + camera-motion compensation, with appearance association activated by any validated ReID encoder — or geometry-only without one.
- 🖥️ **Single Web Dashboard**: One FastAPI app serves the built SPA, forge events (`/ws/forge`), and the live stream (`/ws/live`) on one port. Local-only by design; one instance per machine.

---

## 🚀 Quick Start

```bash
# 1. Clone repository
git clone https://github.com/XL1TTE/xvision-project.git
cd xvision-project

# 2. Install dependencies (Python 3.11, Poetry)
poetry install

# 3. (Optional) YouTube live-source support
poetry install --extras youtube

# 4. Build the frontend (outputs into src/xvision/web/static)
cd frontend
npm install
npm run build
cd ..

# 5. Launch the dashboard
poetry run xvision dashboard
```

Open **http://localhost:8000**. You can also prefix commands with `poetry run xvision ...`, or activate the virtualenv once (`.\.venv\Scripts\Activate.ps1`) to run `xvision` directly.

> **CUDA:** PyTorch is pinned to the `pytorch-cu121` source. Training automatically uses `cuda:0` when available, otherwise CPU.

---

## 🖥️ Web Dashboard

```bash
xvision dashboard            # backend + built frontend on http://localhost:8000
xvision dashboard --port 9000
```

Five tabs:

- **SESSIONS**: create and select training sessions (YOLOv8-Nano / YOLOv8-Small).
- **TRAINING**: upload a dataset (video or archive) + annotations (COCO/MOT), tune epochs/batch/LR, launch — live console, loss curves (`box / cls / dfl`), GPU memory, and step latency. Interrupting preserves an emergency checkpoint; re-launch with *resume* to continue.
- **BENCHMARK**: evaluate a session checkpoint — color-banded $AP$ scorecard, per-batch telemetry, and a Frame Inspector showing detection samples.
- **EXPORT**: export `human_detector.onnx` per session, or a fresh torchvision-pretrained `person_reid.onnx` (standalone, never trained here) — downloads over HTTP.
- **LIVE**: pick a source (uploaded video file, or YouTube URL when the extra is installed), select a detector artifact (and optionally a ReID encoder), and watch tracked persons render with per-ID colors, FPS, and track telemetry.

The **LIVE** tab disappears while a forge task runs — training owns the GPU, and the dashboard enforces it in both directions.

---

## 🛠️ CLI Usage

```bash
# Sessions
xvision session create --name "cctv_experiment" --arch yolo_v8_n
xvision session list

# Train (synchronous; SIGINT cancels gracefully with exit code 130)
xvision train \
  --session <session_id> \
  --data path/to/video_or_archive \
  --annotations path/to/annotations.json \
  --epochs 20 \
  --batch-size 4 \
  --lr 0.01

# Resume for additional epochs
xvision train --session <id> --data ... --annotations ... --epochs 10 --resume

# Benchmark
xvision test --session <id> --data ... --annotations ... --conf 0.25

# Export
xvision export --session <id> -o ./exports --reid
```

### Machine-Readable IPC Mode

Every train/test command accepts `--json`, streaming one structured event per line over stdout:

```bash
xvision train --session <id> --data ./data --annotations ./gt.json --json
```

```json
{"type": "train_start", "session_id": "...", "total_epochs": 20, "device": "cuda:0", "architecture": "yolo_v8_n"}
{"type": "step_end", "epoch": 1, "batch": 14, "loss": 0.3421, "loss_breakdown": {"box_loss": 0.12, "cls_loss": 0.18, "dfl_loss": 0.05}}
{"type": "train_end", "status": "completed", "epochs_completed": 20}
```

---

## 🏃 Live Inference

The live pipeline is **artifact-driven**:

- **Detector**: any ONNX with a static `[1, 3, H, W]` input and a YOLO-shaped output — either NMS-baked (`[1, N, 6]` rows `[x1, y1, x2, y2, score, cls]`, as our exports produce) or a raw head (`[1, 4+nc, K]`). Artifacts are validated by probing the graph and running a dummy forward pass; invalid files are rejected with the reason.
- **ReID (optional)**: any ONNX embedder with a `[batch, 3, H, W]` input and a rank-2 output of dim ≥ 64. Embeddings power BoT-SORT's appearance association (gallery EMA, cosine fusion). Without one, tracking stays geometry-only — still full BoT-SORT.
- **Sources**: local video files by default; YouTube via the `xvision[youtube]` extra (SABR streaming bridge for VODs, HLS for live).

Frame rendering, JPEG encoding, and WebSocket broadcast follow the demo architecture: capture thread → inference worker (latest-frame semantics) → asyncio broadcast loop.

---

## 📂 Dataset Formats Supported

### 1. COCO Format (`.json`)

```json
{
  "images": [{"id": 1, "file_name": "frame_001.jpg"}],
  "categories": [{"id": 1, "name": "person"}],
  "annotations": [
    {"image_id": 1, "category_id": 1, "bbox": [100.0, 150.0, 40.0, 80.0]}
  ]
}
```

### 2. MOTChallenge Format (`.txt` / `.csv`)

```text
<frame_id>, <track_id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <class>, <visibility>
1, 101, 100.0, 150.0, 40.0, 80.0, 1, 1, 1.0
1, 102, 320.0, 180.0, 50.0, 95.0, 1, 1, 1.0
2, 101, 105.0, 152.0, 40.0, 80.0, 1, 1, 1.0
```

Frames are converted into a YOLO-format dataset (`images/`, `labels/`, `data.yaml`) inside the session directory, with a 90/10 train/val split (small datasets point `val` at `train`).

---

## 🏗️ Architecture

```
xvision/
├── src/xvision/
│   ├── core/          # shared vocabulary: Event[T], CancellationToken, EventCodec, device
│   ├── forge/         # training: data ingestion, sessions, YOLO trainer/evaluator, export
│   ├── inference/     # live: artifact validation, ORT detector, ReID, BoT-SORT, streams
│   ├── cli/           # client 1: single entrypoint (xvision ...); spawns the dashboard
│   └── web/           # client 2: FastAPI app, forge + live endpoints, static SPA
├── frontend/          # Vue 3 + Tailwind SPA (builds into src/xvision/web/static)
└── tests/
```

Layering is enforced by an import-lint test: `core` imports nothing; `inference` never imports `forge` (lightweight, ONNX-only); `cli`/`web` are thin wrappers that call the pipelines directly — control flow lives in the clients, business logic stays in pure job functions.

### Licensing

Tracker logic is vendored/adapted from permissive (MIT) sources — ByteTrack, BoT-SORT, and the onnxruntime-only PINTO implementation — with headers preserved. No copyleft dependencies; ultralytics' AGPL code is confined to the training engine and never imported by the inference path.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
