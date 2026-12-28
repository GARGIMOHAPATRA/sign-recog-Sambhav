# Sambhav — Offline Real-Time Indian Sign Language (ISL) Recognition & Speech

A **100% local, offline** real-time Indian Sign Language (ISL) recognition, captioning, and **Text-to-Speech (TTS)** system built on **MediaPipe Holistic**, **ONNX Runtime**, **PyTorch**, **FastAPI WebSockets**, **WebRTC**, and **PHP/MySQL (XAMPP)**.

No internet connection, external API, or CDN is required during runtime.

---

## Key Features

- **169 Active ISL Classes** trained on **5,473 videos** (upper body + both hands + facial expressions + non-manual markers).
- **756-Feature Full Human-Motion Representation** (`features.py`) — zero train/serve skew:
  - Upper-body pose (21×3, torso-centered & shoulder-scaled)
  - Both hands — **dual encoding**: torso-relative position (2×21×3) + wrist-centered palm-scaled finger shape (2×20×3)
  - Facial expressions: 43 key FaceMesh landmarks (eyebrows, eyes, outer/inner lips, chin, cheeks, forehead)
  - 10 explicit non-manual ratios (mouth openness/width, L/R eye openness, L/R brow raise, brow furrow, head roll/yaw/pitch)
  - 14 geometric inter-hand & face-anchor distances (wrists-to-nose/chin/chest/shoulders, index-to-index, thumb-index pinches)
  - 4 presence flags + linear interpolation across short dropouts (≤ 6 frames) + **333 temporal velocity (Δ) features**
- **Grayscale Imaging, Edge Detection & Background Independence** (`preprocessing.py`):
  - Uses MediaPipe Holistic's smoothed foreground segmentation mask to suppress crowded backgrounds and distracting people/objects.
  - Adaptive **CLAHE** luminance normalization handles dark/bright/uneven lighting.
  - Auto-thresholded **Gaussian noise reduction + Canny edge detection** (selectable `bg_isolate`, `gray_edge`, `edge_view`, and `normal` modes) while preserving MediaPipe's expected 3-channel input format.
- **Offline ISL-to-Text-to-Speech (TTS)** (`tts_engine.py` + Web Speech API):
  - Standalone app uses **native Windows SAPI5** (with `pyttsx3` fallback) on a non-blocking background thread — instant **Stop Speech** interrupt (`SVSFPurgeBeforeSpeak`), duplicate suppression, and sentence-level speech after pauses.
  - WebRTC/Solo web app provides **Speak My Signs**, **Speak Peer Signs**, **Sentence Mode (auto-speak after pause)**, **Speak Sentence**, and **Stop Speech** controls — 100% offline.
- **Dual Deployment Modes**:
  1. **Standalone Desktop App** (`app_standalone.py`) — local OpenCV webcam UI with live HUD & TTS.
  2. **WebRTC + Python + PHP + MySQL (XAMPP)** (`server_ws.py` + `webrtc_php/`) — works both **with XAMPP** (`http://localhost/sambhav_isl/`, PHP/MySQL signaling + caption history) and **without XAMPP** (`http://127.0.0.1:8765/`, built-in WebSocket signaling relay).

---

## Model Benchmark Results (`models/eval_report.json`)

Evaluated on a stratified **76% / 12% / 12%** split (`train=4,094`, `val=647`, `test=647`, `169 classes`):

| Model | Params | Val Top-1 | Test Top-1 | Test Top-5 | Test Macro-F1 | ONNX CPU Latency |
|---|---|---|---|---|---|---|
| **`ConvBiGRUAttn` (exported winner)** | 1.64M | **91.50%** | **88.25%** | **97.53%** | **87.88%** | **4.04 ms/window** (idle) |
| `BiLSTMAttn` | 1.86M | 88.90% | 87.48% | 96.14% | 86.88% | — |

Exported artifact: **`models/sign_model.onnx`** (**6.25 MB**, numerical parity diff `1.91e-06`, feature standardization baked directly inside the ONNX graph).

---

## Project Structure

```text
sign_recog/
├── config.py               # Shared paths, landmark indices, sequence & inference settings
├── features.py             # Holistic normalization, ratios, interpolation, velocity features
├── preprocessing.py        # Grayscale, Gaussian denoising, CLAHE, Canny edges, BG isolation
├── tts_engine.py           # Offline threaded TTS (Windows SAPI5 / pyttsx3) with dedup & stop
├── engine.py               # Shared streaming SignRecognizer (MediaPipe + ONNX Runtime)
├── app_standalone.py       # Offline standalone OpenCV webcam app with HUD, BG/edge & TTS keys
├── server_ws.py            # Offline FastAPI WebSocket AI server + built-in WebRTC signal relay
├── webrtc_php/             # XAMPP PHP/MySQL WebRTC UI (index.php, app.js, style.css, signaling.php, schema.sql)
├── download_drive.py       # Google Drive dataset crawler -> data/manifest.json
├── extract_landmarks.py    # Multi-core resumable Drive downloader & Holistic extractor
├── train.py                # Train & benchmark ConvBiGRUAttn vs BiLSTMAttn + ONNX export
├── export_saved.py         # Export saved .pt checkpoint to ONNX with confusion diagnostics
├── tune.py                 # Full hyperparameter search script
├── finetune_fast.py        # Fast warm-start Mixup + Label Smoothing + EMA fine-tuner
├── models/                 # Trained ONNX/PyTorch weights, labels, metadata & eval reports
├── data/                   # Dataset manifest & extraction report (raw videos/npz gitignored)
├── start_standalone.bat    # One-click launcher: Standalone webcam + offline TTS
├── start_webrtc.bat        # One-click launcher: Python-only WebRTC (port 8765)
├── start_xampp_full.bat    # One-click launcher: Apache + MySQL + PHP + Python WebRTC
├── OFFLINE_RUN_GUIDE.md    # Detailed zero-internet checklist & troubleshooting
└── requirements.txt        # Pinned Python dependencies
```

---

## Quick Start (100% Offline)

### 1. Install dependencies (one-time)
```powershell
pip install -r requirements.txt
```

### 2. Run Standalone Webcam + Offline TTS
Double-click **`start_standalone.bat`** or run:
```powershell
python app_standalone.py
```
**Keyboard Controls:**
- `[B]` Cycle vision mode: `bg_isolate` → `gray_edge` → `edge_view` → `normal`
- `[T]` Toggle offline speech (TTS) ON / OFF
- `[F]` Toggle Word vs Sentence-level speech mode
- `[P]` Speak current phrase/sentence immediately
- `[S]` Stop speech immediately
- `[C]` Clear transcript & phrase buffer | `[U]` Undo last sign | `[R]` Reset buffer | `[M]` Mirror | `[Q]` Quit

### 3. Run WebRTC + Python + PHP + MySQL (XAMPP)
1. Install XAMPP at `C:\xampp`, copy `webrtc_php/` → `C:\xampp\htdocs\sambhav_isl\`, and import `webrtc_php/schema.sql` into phpMyAdmin.
2. Double-click **`start_xampp_full.bat`** (or start Apache + MySQL in `C:\xampp\xampp-control.exe` and run `python -m uvicorn server_ws:app --host 0.0.0.0 --port 8765`).
3. Open **`http://localhost/sambhav_isl/`** in two tabs with the same Room ID (`room-1`) and click **Join WebRTC Call**.
4. Use the top-bar dropdown to switch **BG Isolate / Grayscale + Edge Boost / Edge Preview / Normal**, and use **Speak Sentence / Stop Speech / Sentence Mode** controls in the transcript bar.

### 4. Run WebRTC without XAMPP
Double-click **`start_webrtc.bat`** and open **`http://127.0.0.1:8765/`** (uses built-in WebSocket signaling relay automatically).

> **Note:** On a single PC (`localhost` / `127.0.0.1`), HTTP works with no internet or SSL. Only run **one camera app at a time** (Windows locks the webcam exclusively). See **`OFFLINE_RUN_GUIDE.md`** for full troubleshooting.

---

## Rebuilding / Improving the Model Later

```powershell
# 1. Crawl dataset manifest (optional if data/manifest.json already exists)
python download_drive.py --workers 10

# 2. Extract 756-dim Holistic landmarks across 8 physical cores (resumable)
python extract_landmarks.py --workers 8 --dl-threads 10

# 3. Train & benchmark architectures + export best ONNX model
python train.py --epochs 45 --batch-size 64 --arch both

# 4. Optional hyperparameter tuning / warm-start fine-tuning
python finetune_fast.py --epochs 15
```

### Known Dataset Improvement Opportunities (`models/eval_report.json`)
- Most remaining test errors cluster in just 3 pairs: **`table` ↔ `strong`** (9 errors), **`do` ↔ `does`** (7 errors), and **`a` ↔ `A`** / **`am` ↔ `an`**.
- Collecting 10–15 more samples of weaker two-handed fingerspelling letters (`R, Q, E, F, Y, P, H, I`) will give the biggest accuracy boost next.

---

*Raw video clips (`data/raw_videos/`, ~22 GB) and extracted landmark arrays (`data/landmarks/`, ~116 MB) are excluded from Git via `.gitignore` to keep the repository lightweight; all trained model weights (`models/`), metadata, and pipeline scripts are included.*
