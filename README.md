# SiteSafe AI

Autonomous computer vision and edge safety monitoring platform for industrial and construction environments. SiteSafe AI runs on a local Windows 11 edge workstation (NVIDIA GeForce RTX 3050 Laptop GPU with automatic CPU fallback), combining a fine-tuned 11-class YOLOv11n PPE detector (`best.pt`), an interactive polygon Red Zone ROI engine, a secondary COCO heavy-machinery proximity detector (`yolo11n.pt`), a WAL-mode SQLite violation audit database (`sitesafe_audit.db`), and a 3-view Next.js / Electron safety command center over low-latency WebSockets (`ws://localhost:8765`).

## Project Team

**Institution:** College of Computer Sciences and Information Technology (CCSIT), King Faisal University

- Yousef Alturki (222433741)
- Bishr Alghtam (222446763)
- Emad Albukhaytan (221441285)
- Mohammed Aldhamen (222421299)

**Supervisors:** Prof. Fawaz Alsaade (Supervisor), Dr. Ahmed Affifi (Co-Supervisor)

## Core Architecture & Features

1. **Anatomical PPE Compliance (`NO_HELMET`, `NO_VEST`):**
   - Partitions each detected `Person` bounding box into a Head ROI (top 40% + upward crown margin) and Torso ROI (20%-80% height), associating `helmet`, `no_helmet`, and `vest` detections via Box Containment Ratio (`BCR >= 0.30`) or expanded centroid inclusion.
2. **Interactive Red Zone & Heavy-Machinery Proximity (`RED_ZONE_BREACH`):**
   - Operators draw normalized polygon ROIs directly on the live dashboard video stage; `ws_server.py` tests every worker's bottom-center footpoint via `cv2.pointPolygonTest()`.
   - Optional dual-pass COCO `yolo11n.pt` inference tracks heavy vehicles (`bus`/`truck`, classes `[5, 7]`) as industrial machinery proxies and triggers `RED_ZONE_BREACH` when a worker enters the configurable pixel clearance buffer (default `60 px`).
3. **SQLite Incident Auditing & Cooldown Gating (`db.py`):**
   - Enforces a configurable per-violation cooldown (default `10.0s`), automatically saves high-resolution `q=95` JPEG evidence snapshots to `screenshots/`, logs structured records into `sitesafe_audit.db`, supports acknowledgement workflows (`acknowledged = 1`), and exports timestamped CSV audit reports to `exports/`.
4. **3-View Industrial Command Center (`dashboard/`):**
   - **Live Monitor:** Real-time KPI strip (`Site Status`, `Active Workers`, `Compliance Rate`, `Violations Logged`, `Stream Health`), clean corner-bracket overlays, live **Saudi PDPL Worker Face Blur** quick toggle, hot-swappable **Video Source Switcher** (`Webcam` vs. looping `Demo Video` `.mp4`) with graceful camera-outage recovery, interactive Red Zone polygon editor, Web Audio violation alarm toggle, AVI recording with `REC MM:SS` timer, and clickable Recent Violation cards.
   - **Violation Audit Log:** 2-card Safety Analytics Summary Strip (`Violations by Hazard Type` and `Incident Triage Status`) above the `sitesafe_audit.db` incident table with filter pills (`ALL`, `NO_HELMET`, `NO_VEST`, `RED_ZONE_BREACH`, `UNACKNOWLEDGED`), full-resolution evidence modal preview, one-click acknowledgement, and instant CSV download.
   - **Detection Rules & Settings:** Live sliders and switches for confidence threshold (`0.15`-`0.85`), alert cooldown (`3s`-`60s`), helmet/vest rules, Red Zone toggle, machinery proximity margin (`20`-`150 px`), PDPL face blur, and 11-class debug overlay toggle applied immediately without restarting the server.

## Repository Layout

- `ws_server.py` - Async WebSocket video server, multithreaded webcam/MP4 capture, PPE + Red Zone + Machinery inference loop, cooldown gating, and live command handlers.
- `db.py` - Built-in `sqlite3` (WAL mode) persistence layer, filtered snapshot queries, acknowledgements, and CSV report exporter.
- `detect_webcam.py` - Standalone OpenCV desktop viewer for local camera and model testing.
- `train.py` - Fine-tuning script (`yolo11n.pt` on `construction-ppe.yaml`, 50 epochs, `640x640`).
- `evaluate_milestone3.py` - Held-out 141-image test-split accuracy evaluator (`report_evidence/`).
- `benchmark_scalability.py` - Multi-stream (1, 2, and 4 streams) GPU vs. CPU throughput, P95 latency, and VRAM headroom benchmark suite.
- `demo_videos/construction_site_demo.mp4` - Ready-to-run 720p construction demo reel for source-switcher testing.
- `runs/detect/train/` - Fine-tuned checkpoint (`weights/best.pt`), training config (`args.yaml`), and epoch metrics (`results.csv`).
- `report_evidence/` - Test-split accuracy curves, confusion matrices, scalability benchmark JSON (`m4_scalability_results.json`), and 300-DPI plots.
- `dashboard/` - Next.js 16 + React 19 + TypeScript command center UI with Electron desktop wrapper (`main.js`).

## Prerequisites

- Python 3.10+ (NVIDIA CUDA GPU recommended; falls back to CPU automatically)
- Node.js 20+ and npm

## Installation

### 1. Python Backend Environment

From the repository root:

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

*(For CUDA acceleration on Windows/Linux, install the matching PyTorch CUDA wheel from https://pytorch.org/get-started/locally/ if needed.)*

### 2. Frontend Dashboard Dependencies

```powershell
cd dashboard
npm install
cd ..
```

## Running the System

### Option A: WebSocket Backend + Next.js Web Dashboard

1. Start the Python WebSocket server from the repository root:

```powershell
.\venv\Scripts\python.exe ws_server.py
```

2. In a second terminal, start the Next.js dashboard:

```powershell
cd dashboard
npm run dev
```

Open `http://localhost:3000` to access the command center. Use **Start Feed** for live webcam monitoring or switch to **Demo Video** (`demo_videos/construction_site_demo.mp4`) in the source bar.

### Option B: Standalone Electron Desktop Application

`dashboard/main.js` builds the static Next.js export, launches `ws_server.py` automatically, and opens the desktop command window:

```powershell
cd dashboard
npm run desktop
```

### Option C: Local OpenCV Debug Window

```powershell
.\venv\Scripts\python.exe detect_webcam.py
```

## Evaluation & Scalability Benchmarks

Run multi-stream GPU/CPU scalability benchmarks and regenerate the 300-DPI throughput and VRAM charts in `report_evidence/`:

```powershell
.\venv\Scripts\python.exe benchmark_scalability.py
```

Reproduce held-out test-split mAP metrics (requires dataset under `datasets/construction-ppe/`):

```powershell
.\venv\Scripts\python.exe evaluate_milestone3.py
```
