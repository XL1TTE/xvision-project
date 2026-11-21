# HANDOFF PLAN: Unified XVisor refactor — YOLO-only forge + inference in one project

## 0. GRILL DELTAS (2026-11-20) — these supersede any conflicting text below

Grilled with the user to shared understanding. Decisions locked:

1. **Project**: folder `xvision\` (this dir). Package, CLI command, frontend title: `xvision` everywhere. Git initialized by user; agent creates `.gitignore` (`.venv/`, `.xvisor/`, `.exports/`, uploads, `node_modules/`, ONNX/weights).
2. **`rcnn_triple` dropped.** `output.kind` enum is `nms_dets | yolo_raw | embeddings` only.
3. **ReID export is optional and standalone** (supersedes §2.7 and §A7's "forge exports a fresh ReID with the detector"): detector export produces detector ONNX only by default. Export page has a separate card calling `POST /api/export/reid {output written server-side}` — ReID is never session-bound (fresh pretrained torchvision weights every time). User-supplied ReID ONNX is also accepted.
4. **Manifest code lives in `core\manifest.py`** (single copy used by forge, inference, stamper) — replaces §A7's "duplicated ~40 lines" note.
5. **Stamping module** `xvision\tools\reidstamp.py`, invoked only via the web server. Upload of a bare (manifest-less) ONNX → 422 → popup asks permission → server stamps after graph validation: input rank-4, 3 channels, static H/W; output rank-2, dim ≥ 64. **No JWT** — protection is double probe validation: structural check at stamp time + one dummy ORT inference at every load time (shape matches manifest, values finite). The `embed-reid` CLI is dropped.
6. **Discovery never auto-picks.** Scans [managed artifacts uploads dir, latest session export dir], lists findings in a picker for explicit selection. "Load from disk" = browser upload (browsers never expose absolute paths; uploads are byte copies).
7. **GPU exclusivity, asymmetric:** `POST /api/live/start` → 409 while training runs; frontend hides the Live tab during training and the page shows a blocking message. Training has priority: starting training while streaming gracefully stops the stream and proceeds, but only after a frontend popup confirms with the user.
8. **Stream module split:** `inference\stream\{videolocal, youtube, common}`. `pytubefix` behind the `xvision[youtube]` extra; clean "install xvision[youtube]" error otherwise. Capability probe `GET /api/live/capabilities` → `{"youtube": bool}`; frontend renders the Youtube URL source block only on `true`. Live sources: **File** (video upload, ≤ 256 MB) always; **Youtube URL** conditional. Images-as-source = future feature, not built. Build order: videolocal first, SABR second.
9. **Intake = uploads only.** No Tk pickers anywhere: `dialogs.py` and `POST /api/pick-folder` / `pick-file` are dropped. Managed dirs: artifacts (ONNX, manifest-validated at upload), live media (≤ 256 MB), training data (video or zip ≤ **2 GB**, annotations inside the zip or as separate upload, streamed to disk in chunks; larger datasets get split across training runs). Exports written server-side, downloaded via `/api/download/{id}/{file}`; no output-dir pickers.
10. **Code style (user rule): embrace union types with pattern matching** — model variants as tagged unions (dataclasses/enums) and dispatch with `match`/`case` wherever branching over variants occurs: `output.kind` postprocess dispatch, artifact kinds, source kinds, stream status lifecycle, worker dispatch.
11. **Sessions derive state on read (2026-11-20, supersedes parts of §A4/§A5/§A8):** `metadata.json` holds identity only — `{session_id, name, architecture, created_at}`. `current_epoch` / `last_loss` / `best_loss` are **derived from ultralytics artifacts on read** (`last.pt["epoch"] + 1`, `results.csv`, best fitness in checkpoint). The per-epoch session-sync subscriber is dropped entirely. Per-epoch checkpoint copies use ultralytics' native `save_period` (`epoch{e}.pt` in `weights/`); the only session-mutation logic left is the cancel-time `checkpoint_interrupted_epoch_{e}.pt` copy (copied from `last.pt`, which the trainer updates even mid-epoch). A session is a thin identity wrapper around one ultralytics run dir (`project=<session checkpoints dir>`, `name="yolo"`, `exist_ok=True`).
12. **Resume formula corrected (supersedes §A5):** without `resume=True`, `model.train(epochs=N)` runs exactly N epochs in this run on loaded weights — so resume passes `epochs = additional`, not `current + additional`. Cumulative counts live in session-derived state and `TrainStartEvent.resumed_from_epoch`.
13. **Manifest dropped entirely → purpose validation (2026-11-20; supersedes §2.3, §2.4, §0.4, §0.5 and the Q8a/Q17/Q19 stamping flow):** no `xvis.manifest` anywhere. ONNX artifacts are validated **by role at upload and re-probed at every live start**: `onnx.checker.check_model(full_check=True)`; input read from the graph (any static 3-channel H×W accepted — letterbox adapts to the declared size, boxes inverse-mapped); output layout classified by shape + column semantics (`[1,N,6]` → `nms_dets` rows `[x1,y1,x2,y2,score,cls]` letterboxed; `[1,4+nc,8400]` → `yolo_raw`); `person_class` = 0 when nc==1, else read from ultralytics' own `names` metadata (missing → reject naming file); dummy forward for finite outputs; detector preprocessing chosen empirically (0–1 vs ImageNet sanity probe on a bundled person image — the one thing the graph cannot declare); embedder preprocessing fixed by our ImageNet convention (self-consistent under cosine); SHA-256 of the accepted file recorded with the validation result. `core\manifest.py`, `tools\reidstamp.py`, the stamp-permission popup, and forge-side manifest embedding are all gone. Forge export = ultralytics export + checker verify. Embedder role criteria: static `[N,3,H,W]` input from graph, rank-2 output with dim ≥ 64, finite.
14. **Licensing: no copyleft; permissive family (MIT / BSD-3 / Apache-2.0) acceptable (2026-11-20).** Vendored tracker comes from the original ByteTrack repo (MIT) with license headers preserved — never from ultralytics trackers or BoxMOT (AGPL-3.0). scipy (BSD) stays for the Hungarian assignment. ultralytics' AGPL is confined to the forge training path; `inference` never imports it.
15. **Tracker: vendored BoT-SORT confirmed** (not the `roboflow/trackers` dependency — Apache-2.0 but adds the supervision ecosystem and its ReID integration targets its own preset encoders). `roboflow/trackers` serves as a reference implementation to validate our port against.
16. **No cumulative epoch tracking (2026-11-20, supersedes delta 11's epoch-derived state):** ultralytics deletes `results.csv` on every non-resume run (trainer.py:220) and strips `epoch` to −1 in `last.pt`/`best.pt` after each run — artifacts do not accumulate, and fighting that with a session ledger would be a vanity parallel truth. Training progress lives in the **weights** (which do accumulate); numbers stay per-run. Therefore: no `current_epoch` in session state, no "12/50" display; session shows the latest run's facts (losses from `results.csv`, checkpoints, exports). `SessionRecord.checkpoint_epoch()` = epoch inside `last.pt` when ≥ 0 (knowable only for interrupted/crashed runs) feeds `TrainStartEvent.resumed_from_epoch` display only; otherwise 0. `TrainEndEvent.total_epochs_completed` = epochs completed in that run.
17. **(SUPERSEDED by delta 18)** — machine-level worker pool via named mutex held by the spawned worker process.
18. **(AMENDED by delta 19)** — single server instance via named mutex + in-process background tasks; the spawn-worker machinery (mp.Queue, spawn child, cross-process cancellation bridge) is deleted.
19. **Client-wrappers rule (2026-11-20; user architecture decision): business logic = simple job-to-be-done; control flow lives in the clients.** `forge.pipeline.run_*` are pure jobs (config + event sink + cancellation token in → result out), knowing nothing about threads, queues, or processes. The CLI calls pipelines synchronously in the foreground (SIGINT → token → exit 130). The web server owns the only background-execution concern: a small thread-holder + busy flag + WS event bridging in its own layer. `forge\runtime\` is deleted entirely (TaskRunner/WorkerManager/worker/protocols/mutex); the server-instance mutex moves to the web layer with C1. Kept: `WorkerStarted/WorkerExited` wire events (console contract), all core events, per-epoch checkpoints.

Endpoint table §5/C1 amendment: drop `pick-folder`/`pick-file`; add `POST /api/artifacts/upload`, `POST /api/artifacts/stamp`, `GET /api/live/capabilities`, `POST /api/export/reid`.

---

Written for a fresh agent session with no memory. Read this file fully before doing anything.
Work dir: `D:\Development\University\MachineLearning` (Windows, **no git repo** — no commits possible; the old projects stay untouched as reference, do not delete or edit them).

- `xvision\.exports\`, `xvision\uploads\` — server-managed (deltas §0.9).

### Verified API facts (ultralytics 8.4.216, torch 2.5.1+cu121 — recorded 2026-11-20)

- **Early stop**: set `trainer.stop = True` from the `on_train_batch_end` callback → trainer breaks between batches (trainer.py:644, RANK == -1 path). The interrupted epoch still runs `on_train_epoch_end` → validation → `save_model` → `on_fit_epoch_end` → outer break → `final_eval` → `on_train_end`. So **suppression rule**: when cancellation was ours, do NOT emit `EpochEndEvent` for that epoch (it would over-count `current_epoch`); emit `CancelledEvent` + emergency checkpoint instead.
- **Loss state**: `trainer.tloss` is a **dict** keyed by loss names; `trainer.loss_names` is derived from the criterion's loss dict on first batch; `loss_items` is also a dict. Expect keys `box_loss / cls_loss / dfl_loss`.
- **Checkpoint**: `last.pt` stores `"epoch": self.epoch` (0-based index of the epoch just trained, trainer.py:823); resume does `start_epoch = ckpt["epoch"] + 1`. Pretrained weights carry `epoch = -1`. Per-period epoch checkpoints are named `epoch{e}.pt` by ultralytics itself. **Copy hook**: `on_model_save` fires right after `last.pt` is written (trainer.py:687) — use it for `checkpoint_epoch_{e}.pt` copies, not `on_train_epoch_end` (which runs *before* the save).
- **Resume**: without `resume=True`, `model.train(epochs=N)` runs exactly N epochs in this run starting from loaded weights (fresh optimizer/schedule). Therefore the A5 formula `epochs = current + additional` **over-trains**; use `epochs = additional` and carry cumulative counts in session metadata / `TrainStartEvent.resumed_from_epoch`.
- **Export `nms=True`** → single output `output0 [1, 300, 6]`, rows `[x1, y1, x2, y2, score, cls]` in letterboxed 640×640 pixel coords (verified on bus.jpg: persons cls 0 @ 0.87). NMS/conf thresholds are **baked into the graph at export** — live-config threshold for `nms_dets` is a post-hoc score filter only.
- **Export `nms=False`** → `output0 [1, 84, 8400]` raw head (4 box + nc cls), decoder + NMS on consumer side.
- **Ultralytics ONNX metadata keys**: `args, author, batch, channels, date, description, docs, end2end, head, imgsz, license, names, stride, task, version` — no collision with `xvis.manifest`.
- **`simplify=False`** (deviation from §A7): `simplify=True` pulls `onnxslim`, which requires `sympy >= 1.13.3` while torch 2.5.1+cu121 pins `sympy == 1.13.1` — unsolvable in one poetry lock. Simplification is cosmetic for ORT; dropped. Keep venv synced to lock (`poetry install --sync`) after any stray pip auto-install.
20. **Project layout: src-style single distribution (2026-11-20; user decision).** Repo root holds ONE distribution `xvision`; library code lives in `src\xvision\{core, forge, inference}`, clients are thin subpackages `src\xvision\cli\` (entry point `xvision = "xvision.cli.main:main"`; the **`dashboard`** command spawns the web server — user renamed from `serve`) and `src\xvision\web\` (FastAPI app + routers). No separate client distributions. Layering: `core` ⊁ others; `inference` ⊁ `forge`; `forge` ⊁ `inference`; `web` → {core, forge, inference}; `cli` → {core, forge, inference, web}.

## 1. Context: what exists and what is being replaced

| Path | Status in refactor |
|---|---|
| `xvisor\` | Old forge (torchvision Faster R-CNN + ReID, FastAPI, Vue SPA). **Reference only.** Copy from it; never edit it. |
| `xvisor-demo\` | Old live consumer (YouTube/SABR ingest → ONNX → greedy tracker → WebSocket). **Reference only.** Its theory is documented in `report\REPORT of inference demo.md` — read that instead of re-deriving mechanisms. |
| `report\` | Reports; a Russian HTML report exists (`ОТЧЕТ по проекту XVisor.html`) — will need updating after the refactor (§9). |
| `<NEW>\` | The new unified project, created by this plan. Default name: `xvisor-unified\` — **confirm name/location with user before creating anything.** |

### Verified facts worth reusing (from full source exploration on 2026-11-18)

**From old xvisor:**
- Weakref multicast `Event[T]` (`xvisor\xvisor\engine\events\emitter.py`): `+=`/`-=` subscription, dedup, dead-ref pruning, callbacks fired outside lock, `ExceptionGroup` aggregation. Reusable verbatim.
- `CancellationTokenSource[T]` / `CancellationToken[T]` (`engine\cancellation.py`): idempotent cancel, callbacks outside lock, `none()`. Reusable verbatim.
- `EventCodec` (`engine\events\codec.py`): frozen dataclass events → JSON with `"type"` discriminator, 0-based internally / +1 on serialize, losses/AP rounded 4dp, durations 2dp, dual-discriminator deserialize. Reusable; event set will shrink.
- `SessionManager` (`session\manager.py`): `.xvisor/sessions/<uuid4>/` with `metadata.json`, `checkpoints/`, `exports/`; latest checkpoint by `st_mtime` (not filename sort); corrupt dirs skipped silently. Reusable with simplifications (§A4).
- Data ingestion (`xvisor\data`): chain-of-responsibility source detection (`is_dir` → `is_file`), extension-set media classification (`IMAGE_EXTENSIONS = {.jpg,.jpeg,.png,.bmp,.webp}`, `VIDEO_...`, `ARCHIVE_...`), pickleable `FrameProvider(total_frames, get_frame)` backends (directory / video-open-per-frame / zip with `__MACOSX` filter), COCO + MOT parsers normalizing to corner boxes `[x1,y1,x2,y2]`, `category_id=1` (person), **dense 0-based frame-index invariant** with empty frames materialized. Reusable almost verbatim — it feeds the YOLO dataset bridge.
- AP metrics (`engine\evaluation\metrics.py`): `compute_iou` (broadcast, `clamp(min=1e-8)`), `calculate_ap_for_iou` (score-desc greedy one-GT-one-pred matching, 11-point interpolated AP). Model-agnostic — reuse for YOLO evaluation.
- ONNX verify (`export\exporter.py`): `onnx.checker.check_model`, degrades to file-exists check when `onnx` package missing.
- Web server (`web\server.py`): FastAPI + `ConnectionManager` (snapshot iteration, dead-client pruning), `WorkerManager` (`runtime\manager.py`): single `mp.get_context("spawn")` child, asyncio-lock serialization, 409 on busy, executor-pumped `mp.Queue` poll (0.2 s), 4-phase stop (cancel → join(10s) → terminate+2s → kill), synthesized `CancelledEvent` if none observed, post-stop checkpoint reconciliation. Reusable.
- Worker process (`runtime\worker.py`): daemon thread bridges `mp.Event` → local `CancellationToken`; dispatches train/test config dicts; emits `WorkerStartedEvent`/`WorkerExitedEvent` sentinel through the queue.
- Vue frontend (`xvisor\frontend\src\`): App.vue global-state container + WS reconnect (2 s), TrainingView (4-step wizard), TestingView (metric scorecard + FrameInspector), SessionsView, ExportView, `services/api.ts` (relative URLs), `services/history.ts` (MRU paths, max 10, 3-segment display), LossChart (Chart.js, 150-point window, animation off), ConsoleDrawer (filter bar), FrameInspector (canvas overlay GT emerald `#10b981` / pred sky `#38bdf8`, `/api/sample-frame?data_path=&frame_idx=` JPEG q85).

**From old xvisor-demo (theory in the demo report, code must be read before porting):**
- SABR bridge: pytubefix `ServerAbrStream` chunks → ring buffer (~200 KB pre-buffer for MP4 container header) → local `BaseHTTPRequestHandler` on 127.0.0.1 answering `206 Partial Content` with ≤5 s blocking → fake URL for FFmpeg/`VideoCapture`. Plus browser UA injection (`OPENCV_FFMPEG_CAPTURE_OPTIONS`) and `CAP_PROP_BUFFERSIZE=1`.
- Latest-value concurrency: capture thread (latest frame + monotonic `frame_id`) / inference worker thread (skip stale by ID) / asyncio render+broadcast loop; JPEG q60; telemetry JSON ≤10 Hz; per-socket exception isolation.
- Detector wrapper is output-polymorphic (torchvision triple vs YOLO `[1,N,5+C]`); ReID extractor: crop (min 10×10), resize 128×64, ImageNet-mean normalization, batched single session call, L2-normalized outputs.
- Old tracker (being replaced by BoT-SORT, see §B3): 2-pass greedy, affinity `0.5·IoU + 0.5·cos`, gate 0.25, EMA embedding 0.8/0.2, `max_lost=15`, anti-blink (`hits≥2`, miss ≤2), EMA velocity 0.6/0.4 clamped ±35 px/frame, decayed forward projection.

## 2. Decisions locked (do not relitigate)

1. **YOLO-only training.** Ultralytics YOLO is the sole training engine. All torchvision Faster R-CNN training/head-transfer/eval code is dropped from the new project. No adapter to the old Trainer.
2. **One project, one frontend, modular backend.** Single SPA served by a single FastAPI app. Backend split into strictly separated modules: `forge` (training) and `inference` (lightweight prediction/tracking package). Dependency rule (enforce, e.g. by import-lint test): **`inference` must never import `forge`** — it consumes only artifacts (ONNX + embedded manifest) and config.
3. **Artifact contract: manifest embedded in ONNX `metadata_props`**, key `xvis.manifest`. Minimal schema (nothing the graph or conventions already express):
   ```json
   {
     "xvis_version": 1,
     "task": "detect" | "embed",
     "input":  { "letterbox": true, "range": "0-1" | "imagenet-by-consumer" },
     "output": { "kind": "nms_dets | yolo_raw | rcnn_triple | embeddings", "person_class": 0 }
   }
   ```
   - `person_class` only present when the graph carries >1 class. `range` documents the normalization responsibility split (graph vs consumer) — for the ReID encoder verify actual expectation during implementation and encode it truthfully.
   - Dropped vs earlier draft: `artifact`/filename duplication (replaced by `task`), shapes/layouts (graph declares them), `normalized_coords` (invariant), `session_id/source_epoch/num_classes/created_at/generator/columns/family` (no runtime consumer). Do not add fields back without a demonstrated consumer.
4. **Model discovery by task, not filename.** Default detector = first ONNX whose manifest has `task == "detect"`; ReID = first with `task == "embed"` (optional). "First file found" alone is nondeterministic when a dir holds both. No manifest → reject with clear error (new project has no legacy runtime-sniffing obligation; if porting the old Faster R-CNN `rcnn_triple` path, keep its `kind` in the enum).
5. **Tracking: BoT-SORT always; ReID re-association stage conditional** on a loadable embed artifact. Embeddings computed lazily (stage-3 candidates only). Cosine is dimension-agnostic → any user-supplied ReID ONNX works.
6. **Worker isolation retained for training/eval** (spawn process, 409 on busy). Inference runs in the server process (it must touch the camera/stream continuously and is expected to be the primary use of the GPU when no training runs).
7. **ReID artifact: keep, but never trained.** Forge exports a fresh torchvision-pretrained ReID encoder (`person_reid.onnx` equivalent, name now just a default convention) with manifest. If user later says drop it, only §B changes.

## 3. Target architecture

```
xvision\                              (repo root — ONE distribution "xvision"; src-layout, delta 20)
  pyproject.toml                      poetry; deps: torch/torchvision via pytorch-cu121 source
  src\
    xvision\                          # library package
      core\                           shared, no business logic: events, cancellation, codec, device
      forge\                          training module (depends on core only)
        session\                      SessionManager (identity-only metadata, derive-on-read state)
        data\                         ingestion (ported from old xvisor\data, torch-free)
        yolo\                         trainer, dataset_bridge, metrics, evaluator (+SampleStream), 
        pipeline\                     run_training_pipeline / run_evaluation_pipeline (pure jobs)
        export.py, reid.py            export orchestration + ReID encoder definition
      inference\                      prediction/tracking module (depends on core only)
      cli\                            client 1: typer entrypoint (`xvision.cli.main:main`); 
                                      synchronous pipeline calls; serve spawns client 2
      web\                            client 2: FastAPI app factory + forge/inference routers;
                                      thread-holder + busy flag + WS bridging live here
  frontend\                           unified Vue SPA (§6)
  tests\
  .xvisor\, uploads\, .exports\       runtime state (gitignored)
```

Dependency rules to enforce with a test (`tests/test_layering.py` scanning imports): `core` imports nothing from `forge`/`inference`; `inference` imports nothing from `forge`; `forge` never imports `inference`; `web` may import all; `cli` may import `web` (to spawn the server). `inference` deps allowed: `onnxruntime`, `numpy`, `opencv-python`, `onnx` — **not** torch/torchvision/ultralytics (lightweight by design; ONNX graphs only).

Note on torch: forge needs torch/torchvision (ReID export) + ultralytics (which itself depends on torch). pytorch-cu121 source pin from old project (`pyproject.toml` §dependency sources) is worth keeping.

## 4. Part A — forge (YOLO-only training module)

### A0. Environment (Windows quirks)

- pip fails with self-signed-cert SSL: use `--trusted-host pypi.org --trusted-host files.pythonhosted.org`.
- After `pyproject.toml` edits run `poetry lock` (same SSL workaround may be needed).
- Python 3.11, venv at project `.venv`, tests via `python -m pytest` (pytest ^8).

### A1. Dependencies

`ultralytics ^8.3.100` (must be ≥8.3.40 for ONNX `nms=True`; verify installed), `fastapi`, `uvicorn`, `websockets`, `onnx >=1.14`, `onnxruntime` (inference), `opencv-python`, `typer`, `pillow`, `scipy` (Hungarian for BoT-SORT), `pytubefix` (stream ingest), `torch`/`torchvision` via pytorch-cu121 source. Tailwind/chart deps from old frontends (`package.json` reference `xvisor\frontend\package.json` and `xvisor-demo\` frontend if present).

### A2. Port shared core first (copy, don't rewrite)

Copy `Event[T]`, `CancellationTokenSource/Token`, `DeviceProvider`, then trim the event set in a new `codec.py`:

Forge events: `TrainStartEvent, EpochStartEvent, StepEndEvent, EpochEndEvent, CheckpointSavedEvent, TrainEndEvent, EvalStartEvent, EvalBatchEvent, EvalEndEvent, SampleDetectionsEvent` + system `StageStartEvent, StageEndEvent, CancelledEvent, ErrorEvent, WorkerStartedEvent, WorkerExitedEvent`. Loss keys become `box_loss / cls_loss / dfl_loss` (ultralytics names; frontend LossChart datasets renamed accordingly). Keep the codec rules verbatim: +1 indexing on serialize, 4dp/2dp rounding, dual-discriminator deserialize.

Inference-side events live in `inference` as plain dicts (the demo's shape: per-track `{id, class, box, score}`, fps/counters, status lifecycle) — do NOT route them through the forge codec.

### A3. YOLO dataset bridge (port from previous plan, unchanged in substance)

From old `xvisor\data`: `load_dataset(data_path, annotations_path) -> TrackingDataset` then convert:
- Frames via `frame_provider.get_frame(i)` → `images/{train,val}/frame_{i:06d}.jpg` (PIL, RGB).
- Labels: `labels/{train,val}/frame_{i:06d}.txt`, lines `0 cx cy w h` normalized (class 0 = person; source `category_id=1` → always write 0; corner→center conversion; clamp; skip degenerate).
- Split 90/10 by frame index when `total_frames >= 10`, else val = train (ultralytics requires val).
- `data.yaml`: `train/val/names {0: person}/nc: 1`.
- Videos/archives allowed (FrameProvider handles them). Testable without ultralytics.

### A4. Sessions (simplified)

- Layout unchanged: `.xvisor/sessions/<uuid4>/{metadata.json, checkpoints/, exports/}`.
- `SessionMetadata` slimmed: `session_id, name, architecture (yolo variant string only), created_at, current_epoch, total_epochs, last_loss, best_loss`. Drop `num_classes` (always 1) and `pretrained` (YOLO pretrained weights are implicit in the variant; fine-tuning always starts from COCO-pretrained — if "from scratch" is ever wanted it's a weights-file choice, not a session flag).
- `get_latest_checkpoint`: glob `*.pt` (ultralytics) — old `*.pth` glob dies with the torchvision engine.

### A5. YOLO trainer

- `YOLO(weights_for_variant).train(data=data_yaml, epochs=..., imgsz=640, batch=..., lr0=cfg.learning_rate, workers=..., amp=..., device=(0 if cuda else "cpu"), project=str(session_checkpoint_dir), name="yolo", exist_ok=True, verbose=False)`. Variant map: `yolo_v8_n → "yolov8n.pt"`, `yolo_v8_s → "yolov8s.pt"` (extendable).
- **Events via ultralytics callbacks** (`on_train_start`, `on_train_epoch_start`, `on_train_batch_end`, `on_train_epoch_end`, `on_train_end`): read `trainer.batch_i`, `trainer.nb`, `trainer.loss_items`/`trainer.tloss` (3 floats), `trainer.loss_names` (expect `["box_loss","cls_loss","dfl_loss"]`). Emit our `StepEndEvent`/`EpochEndEvent` with the old throttle rule (≥100 ms or last batch, last guaranteed). GPU memory as in old trainer.
- **Cancellation:** poll token in batch/epoch callbacks. Stop mechanism: **verify against installed source** (grep `ultralytics/engine/trainer.py` for how early stopping flips the flag; use exactly what the installed version honors — do not guess). Fallback: raise `OperationCancelledException` from the callback, catch around `model.train(...)`, convert to `CancelledEvent` + emergency checkpoint (never `ErrorEvent`).
- **Checkpoints:** ultralytics saves `project/yolo/weights/{last,best}.pt`. Copy `last.pt` → `checkpoint_epoch_{e}.pt` per `checkpoint_interval`; on cancel → `checkpoint_interrupted_epoch_{e}.pt` (keep the "interrupted" naming convention — reconciliation reads it).
- **Resume:** additional-epochs semantics: `YOLO(latest .pt)` + `model.train(epochs=target_epochs, ...)` with `target_epochs = current_epoch + additional`. Never ultralytics `resume=True`. Epoch read via `read_yolo_checkpoint(path)` (`torch.load(map_location="cpu", weights_only=False)`, defensive `"epoch"` key — verify semantics on a real artifact: completed vs current index, and where fitness/metrics live).

### A6. Evaluation

- Batched `model.predict`-style inference at the configured confidence threshold → per-image `{boxes, scores}` → **reuse `calculate_ap_for_iou`** (greedy IoU matching + 11-point AP) for `ap50/ap75/map50_95/precision/recall` + GT/pred counts. Emit the same Eval* events and `SampleDetectionsEvent` stream (≤8 samples, 0.5 s spacing) so the benchmark view + FrameInspector work unchanged. Use ultralytics' own predictor for preprocessing correctness (letterbox), not hand-rolled.
- Cancel mid-eval → zeroed metrics with honest GT/pred counts (old behavior).

### A7. Export

- `export_yolo_detector(weights_path, output_path, imgsz=640)`: `YOLO(weights).export(format="onnx", imgsz=640, opset=12, dynamic=False, simplify=True, nms=True, device="cpu")` → move to `human_detector.onnx` (default name, convention not contract). **Verify output shape on a real export** (`[1,N,6]` with nms vs `[1,4+nc,8400]` without) and set manifest `output.kind` accordingly (`nms_dets` or `yolo_raw`).
- ReID export: port `export_reid_to_onnx` from old exporter (opset 14, dynamic batch, `[batch,3,128,64] → [batch,576]`), then embed manifest `task:"embed", output {kind:"embeddings"}`, `input.range` set per verified reality.
- **Manifest** (`inference\artifacts.py` hosts embed/read — or a tiny shared `core`/`forge` module duplicated intentionally into `inference` to respect the layering rule; duplication of ~40 lines is acceptable and documented): `embed_manifest(onnx_path, manifest)` via `onnx.load` → set `metadata_props` key `xvis.manifest` → `onnx.save`; `read_manifest(onnx_path)` → dict|None (None on absent/malformed). Do not strip ultralytics' own metadata keys. `verify_onnx_model` after embedding.
- Export service function used by both CLI and web (`export_session(session_id, output_dir)`): YOLO detector + fresh ReID, both manifest-embedded, verified.

### A8. Pipelines + runtime

- `run_training_pipeline`: session → device → StageStart(dataset_loading) → bridge → StageStart(model_init) → YOLOTrainer (resume branch as A5) → train → final reconciliation (epoch from checkpoint; `"interrupted"` in filename ⇒ epoch not completed, same `max()` logic as old pipeline; loss only if > 0). Session-sync subscriber on `EpochEndEvent` (per-epoch metadata write) kept verbatim.
- `run_evaluation_pipeline`: session + latest checkpoint → weights → evaluator (A6).
- Port `runtime.py` (WorkerManager + worker_process_main) with the same contracts; worker dispatch branches only between train/test configs — both are YOLO now.

### A9. Forge CLI

`xvisor` (or `serve` default): `session --name --arch yolo_v8_n|yolo_v8_s --list`, `train --session --data --annotations --epochs --batch-size --lr [--resume] [--json]`, `test ...`, `export --session [-o dir]`, `live` (starts server; inference is driven from the web UI). Keep `_safe_cli` error decorator, JSON IPC mode (`--json` prints `EventCodec.serialize` lines), SIGINT → cancellation → exit code 130. Rich progress renderer: port, update loss-key names.

## 5. Part B — inference module (lightweight, artifact-driven)

### B1. Artifact loading (`artifacts.py`, `detector.py`)

- Discovery: scan user-chosen dir (or session export dir): detector = first ONNX with manifest `task == "detect"`; embed = first with `task == "embed"`. Manifest `None` → clear error naming the file (no legacy sniffing in the new project).
- Dispatch on `output.kind`:
  - `nms_dets`: preprocess per manifest (`letterbox=true` → 640 letterbox, `range 0-1`), ORT run, filter `cls == person_class` (when present), inverse-letterbox boxes to native coords.
  - `yolo_raw` `[1,4+nc,8400]`: demo-side decode + NMS (port old NMS code: conf 0.5 / IoU 0.45 defaults, config-exposed).
  - `rcnn_triple`: only if porting old Faster R-CNN artifacts is desired — default OFF; decide with user (§8 open question).
- ReID: manifest decides input spec (shape/normalization per `range`); extractor ported from demo (crop ≥10×10 clamp, resize, normalize per manifest, batched single call).

### B2. Stream ingest + delivery (port from demo)

- SABR bridge + capture thread + latest-value loops + JPEG q60 encode + WebSocket broadcast + ≤10 Hz telemetry + status lifecycle (`RESOLVING → BUFFERING → STREAMING`, `ERROR`). Port from demo code (read it first); keep the producer/consumer shapes; the old JSON telemetry dict shape is the frontend contract — port the demo's frontend live view accordingly.

### B3. BoT-SORT tracker (`tracker\`)

- Vendored implementation (ultralytics trackers are coupled to their Results objects — don't integrate):
  - `kalman.py`: `KalmanBoxTracker` (8-dim state, xyxy/aspect formulation, ~200 lines, BSD — port from the original ByteTrack repo).
  - `gmc.py`: `cv2.calcOpticalFlowPyrLK` on downsampled grayscale + `cv2.estimateAffinePartial2D` (RANSAC); config-gated, default on for streams, off for static VOD.
  - `botsort.py`: cascade association with Hungarian (`scipy.optimize.linear_sum_assignment`): assoc1 tracks×high-conf dets (IoU ≥ ~0.2 post-Kalman+GMC) → assoc2 leftover tracks×low-conf dets → assoc3 both leftovers by cosine vs track gallery (threshold ~0.5, only when embed artifact loaded; gallery EMA 0.8/0.2; embeddings lazy). Lifecycle: `max_lost=15`, anti-blink output filter (`hits≥2`, miss ≤2), IDs never reused.
  - Config mapping: `track_high_thresh ≈ conf`, `track_low_thresh`, `new_track_thresh`, `match_thresh` — wired to the live-config endpoint.
  - Old demo's EMA velocity + decayed forward projection are redundant (Kalman owns motion) — render loop reads Kalman-predicted boxes; confirm against the demo render path before porting.

### B4. Inference API

Live WS carries two message kinds multiplexed on one socket (demo shape): binary JPEG frames + JSON telemetry (`{tracks:[{id,box,score}], fps, count, status}`). REST: start/stop stream (URL or local path), live config (thresholds, tracker params), status snapshot for reconnect sync. Inference events are plain dicts, NOT forge codec events.

## 6. Part C — unified web server + frontend

### C1. Server

- One FastAPI app: `app.include_router(forge.api.router)` + `app.include_router(inference.api.router)`, static mount for the built SPA, `GET /` → `index.html`. Two WS endpoints: `/ws/forge` (codec events, server-push) and `/ws/live` (stream). Ported `dialogs.py` (subprocess Tk pickers) and `launcher.py` (build frontend, dev mode with Vite 5173 proxy, prod single port).
- Endpoints (consolidated):

| Area | Endpoint | Source |
|---|---|---|
| Device | `GET /api/device` | old xvisor |
| Sessions | `GET/POST /api/sessions`, `GET /api/sessions/{id}` | old xvisor (num_classes dropped) |
| Paths | `POST /api/pick-folder`, `/api/pick-file` | old xvisor |
| Forge tasks | `GET /api/task/status`, `POST /api/train`, `/api/test`, `/api/stop` | old xvisor (YOLO reconciliation branch) |
| Sample frame | `GET /api/sample-frame` | old xvisor |
| Export | `POST /api/export`, `GET /api/download/{id}/{file}` | old xvisor + manifest embedding |
| Live | `POST /api/live/start`, `/api/live/stop`, `GET /api/live/status`, `POST /api/live/config` | demo |
| WS | `/ws/forge`, `/ws/live` | both |

### C2. Frontend (single SPA, mostly reused code)

Views/tabs: **Sessions** / **Training** / **Benchmark** / **Export** (from old xvisor frontend) + **Live** (from demo frontend). Strip list:

- Remove: architecture options `resnet_50` (keep YOLO variants; hint text "fixed 640, letterbox"), any Faster R-CNN loss-key assumptions (LossChart datasets → `box_loss/cls_loss/dfl_loss`), `num_classes`/pretrained modal fields if slimmed session schema drops them.
- Reuse as-is: App.vue state/WS-reconnect pattern (two sockets: forge events + live stream), wizard steps, MRU path history, ConsoleDrawer, FrameInspector (sample-frame API unchanged), metric scorecard color bands (AP ≥0.7 emerald / ≥0.4 amber / rose), export card (detector + reid entries with sizes/downloads).
- New: **Live view** — video canvas, per-track overlay boxes/colors (palette[id % 8]), status badge, FPS/count HUD, start/stop + URL/local input; port from demo frontend, restyled to shared Tailwind theme.
- Keep theme (`xvisor_theme` localStorage, dark-first) and layout (Sidebar + viewport + ConsoleDrawer).

## 7. Verification steps (mandatory during implementation)

1. Install ultralytics (trusted-host workaround); record installed version.
2. Grep installed `ultralytics/engine/trainer.py` for the early-stop mechanism + callback names; adjust A5 to the installed API.
3. Export `yolov8n.pt` → ONNX on CPU once; `onnx.load`: record actual output name/shape with and without `nms=True`; check ultralytics' own `metadata_props` keys (collision check with `xvis.manifest`).
4. `torch.load` a real `last.pt`: record keys and `"epoch"` semantics; adjust reconciliation.
5. Layering test passes (§3 dependency rules).
6. Full pytest green; CLI smoke: session → 1-epoch train on synthetic tiny dataset with `--json` (event stream sane) → test → export → read back manifest from both artifacts.
7. Manual: `serve` → UI: train smoke, benchmark, export, then live stream on a local video file with the exported detector; then with user-provided reid.onnx (ReID stage on) and without (plain BoT-SORT).

## 8. Execution order

1. Confirm with user: project name/dir, whether `rcnn_triple` legacy loading is wanted (default no), ReID export kept (default yes), scipy/pytubefix deps OK.
2. §7.1–2 (install + ultralytics API verification) — everything downstream depends on real facts.
3. Scaffold project + pyproject + layering test; port core (A2).
4. Port data ingestion (A3) + bridge + its tests.
5. Sessions (A4), trainer (A5) + checkpoint reader, pipelines (A8) — CLI smoke at this point.
6. Evaluation (A6), export + manifest (A7).
7. Forge API + runtime + web (A9, C1) — forge usable end-to-end.
8. Inference module B in dependency order: artifacts → detector → reid → stream → tracker → service → api.
9. Frontend C2.
10. §7.6–7 manual passes; then report updates (§9).

## 9. Report updates (after code works)

`report\ОТЧЕТ по проекту XVisor.html`: restructure around the new architecture (unified forge+inference, YOLO-only engine, minimal manifest contract, BoT-SORT + conditional ReID). Existing figure placeholders 1–10 (no screenshots supplied yet); Fig 1 architecture placeholder needs a new diagram for the unified layout. Keep report-writter skill rules (Times New Roman, numbered chapters, hyphen lists).

## 10. Status (update as work progresses)

- [x] §2 open questions confirmed with user (grill 2026-11-20: xvision, no rcnn_triple, optional standalone ReID export, uploads-only intake, asymmetric GPU exclusivity, vendored MIT BoT-SORT, purpose validation instead of manifest)
- [x] §7.1–2 install + ultralytics verification (see §0 Verified API facts; §7.3–4 export/checkpoint facts verified 2026-11-20)
- [x] Scaffold + core + layering test (events/cancellation/codec/device, 23 tests green)
- [x] A3 data bridge (+tests)
- [ ] A4–A5 sessions + trainer (+smoke)
- [ ] A6 evaluation, A7 export + manifest
- [ ] A8–A9 pipelines/runtime/CLI/web — forge end-to-end
- [ ] B inference module
- [ ] C frontend unified
- [ ] §7.6–7 full verification
- [ ] §9 report
- Known blockers: pip SSL (trusted-host), no git (old projects are the only backups — never edit them; consider `git init` for the new project — ask user).
