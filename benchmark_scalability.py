"""Multi-stream GPU/CPU scalability benchmark and report chart generator for SiteSafe AI."""

import gc
import json
import os
import platform
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
import ultralytics
from ultralytics import YOLO

import ws_server

PROJECT_ROOT = Path(__file__).resolve().parent
PPE_WEIGHTS = PROJECT_ROOT / "runs" / "detect" / "train" / "weights" / "best.pt"
COCO_WEIGHTS = PROJECT_ROOT / "yolo11n.pt"
DEMO_VIDEO = PROJECT_ROOT / "demo_videos" / "construction_site_demo.mp4"
EVIDENCE_DIR = PROJECT_ROOT / "report_evidence"

FRAME_W = 1280
FRAME_H = 720
WARMUP_TICKS_GPU = 15
BENCH_TICKS_GPU = 120
WARMUP_TICKS_CPU = 10
BENCH_TICKS_CPU = 100

SAMPLE_RED_ZONE = [[0.25, 0.55], [0.75, 0.55], [0.80, 0.95], [0.20, 0.95]]


def load_benchmark_frames(video_path: Path, target_count: int = 160) -> list[np.ndarray]:
    """Decode and normalize 1280x720 BGR frames from the local construction demo video."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Demo video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {video_path}")

    raw_frames: list[np.ndarray] = []
    while len(raw_frames) < target_count:
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
            if not ok or frame is None:
                break
        if (frame.shape[1], frame.shape[0]) != (FRAME_W, FRAME_H):
            frame = cv2.resize(frame, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
        raw_frames.append(frame)

    cap.release()
    if not raw_frames:
        raise RuntimeError("No frames decoded from demo video.")
    return raw_frames


def extract_detections(result) -> list[dict]:
    detections: list[dict] = []
    if result.boxes is None:
        return detections
    names = result.names
    for box in result.boxes:
        conf = float(box.conf[0])
        if conf < ws_server.CONFIDENCE_THRESHOLD:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0])
        detections.append({
            "class": names[cls_id],
            "confidence": round(conf, 3),
            "bbox": [x1, y1, x2, y2],
        })
    return detections


def extract_machinery(result) -> list[dict]:
    machinery: list[dict] = []
    if result.boxes is None:
        return machinery
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        machinery.append({
            "class": "MACHINERY",
            "confidence": round(conf, 3),
            "bbox": [x1, y1, x2, y2],
        })
    return machinery


def run_scenario(
    key: str,
    label: str,
    frames: list[np.ndarray],
    device: str,
    streams: int,
    dual_pass_machinery: bool,
    warmup_ticks: int,
    bench_ticks: int,
    gpu_total_vram_mb: float,
) -> dict:
    """Benchmark a single- or multi-stream inference + spatial compliance scenario."""
    print(f"[BENCH] Running '{label}' (device={device}, streams={streams}, dual_pass={dual_pass_machinery})...")
    gc.collect()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    proc = psutil.Process(os.getpid())

    ppe_model = YOLO(str(PPE_WEIGHTS))
    ppe_model.to(device)

    mach_model = None
    if dual_pass_machinery:
        mach_model = YOLO(str(COCO_WEIGHTS))
        mach_model.to(device)

    def step_once(tick_idx: int) -> None:
        batch = [frames[(tick_idx * streams + s) % len(frames)] for s in range(streams)]
        ppe_results = ppe_model.predict(
            source=batch,
            conf=ws_server.CONFIDENCE_THRESHOLD,
            iou=ws_server.IOU_THRESHOLD,
            imgsz=640,
            verbose=False,
            device=device,
        )
        mach_results = None
        if mach_model is not None:
            mach_results = mach_model.predict(
                source=batch,
                classes=ws_server.COCO_MACHINERY_CLASSES,
                conf=ws_server.MACHINERY_CONF_THRESHOLD,
                iou=ws_server.IOU_THRESHOLD,
                imgsz=640,
                verbose=False,
                device=device,
            )

        for s_idx in range(streams):
            dets = extract_detections(ppe_results[s_idx])
            mach_boxes = extract_machinery(mach_results[s_idx]) if mach_results is not None else []
            _ = ws_server.evaluate_ppe_compliance(dets, require_helmet=True, require_vest=True)
            _ = ws_server.evaluate_red_zone_and_machinery(
                detections=dets,
                frame_width=FRAME_W,
                frame_height=FRAME_H,
                red_zone_polygon=SAMPLE_RED_ZONE,
                enable_red_zone=True,
                machinery_boxes=mach_boxes,
                enable_machinery_proxy=dual_pass_machinery,
                machinery_proximity_px=60,
            )

    for w in range(warmup_ticks):
        step_once(w)

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    tick_latencies_ms: list[float] = []
    rss_samples_mb: list[float] = []

    t_suite_start = time.perf_counter()
    for t in range(bench_ticks):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        step_once(t)

        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        tick_latencies_ms.append((t1 - t0) * 1000.0)
        if t % 10 == 0:
            rss_samples_mb.append(proc.memory_info().rss / (1024.0 * 1024.0))

    total_elapsed_s = time.perf_counter() - t_suite_start
    total_frames = bench_ticks * streams

    per_stream_fps = bench_ticks / max(total_elapsed_s, 1e-6)
    aggregate_fps = total_frames / max(total_elapsed_s, 1e-6)

    if device == "cuda":
        peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
    else:
        peak_alloc_mb = 0.0
        peak_reserved_mb = 0.0

    vram_pct = (peak_reserved_mb / gpu_total_vram_mb * 100.0) if (device == "cuda" and gpu_total_vram_mb > 0) else 0.0
    peak_rss_mb = max(rss_samples_mb) if rss_samples_mb else (proc.memory_info().rss / (1024.0 * 1024.0))

    metrics = {
        "key": key,
        "label": label,
        "device": device.upper(),
        "streams": streams,
        "dual_pass_machinery": dual_pass_machinery,
        "warmup_ticks": warmup_ticks,
        "benchmark_ticks": bench_ticks,
        "frames_evaluated": total_frames,
        "per_stream_fps": round(per_stream_fps, 2),
        "aggregate_fps": round(aggregate_fps, 2),
        "mean_latency_ms": round(float(np.mean(tick_latencies_ms)), 2),
        "median_latency_ms": round(float(np.median(tick_latencies_ms)), 2),
        "p95_latency_ms": round(float(np.percentile(tick_latencies_ms, 95)), 2),
        "std_latency_ms": round(float(np.std(tick_latencies_ms)), 2),
        "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
        "peak_vram_reserved_mb": round(peak_reserved_mb, 2),
        "vram_budget_pct": round(vram_pct, 2),
        "system_ram_mb": round(peak_rss_mb, 1),
    }

    del ppe_model
    if mach_model is not None:
        del mach_model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    print(
        f"        -> {metrics['per_stream_fps']:.1f} FPS/stream ({metrics['aggregate_fps']:.1f} agg FPS) | "
        f"Mean {metrics['mean_latency_ms']:.2f} ms (P95 {metrics['p95_latency_ms']:.2f} ms) | "
        f"VRAM {metrics['peak_vram_allocated_mb']:.1f}/{metrics['peak_vram_reserved_mb']:.1f} MB | "
        f"RAM {metrics['system_ram_mb']:.0f} MB"
    )
    return metrics


def generate_scalability_chart(by_key: dict[str, dict], out_path: Path, gpu_label: str) -> None:
    """Render 300-DPI grouped multi-stream FPS and latency chart across 1, 2, and 4 streams."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=300)
    stream_labels = ["1 Stream", "2 Streams", "4 Streams"]
    x = np.arange(len(stream_labels))
    width = 0.34

    ppe_keys = ["gpu_1s_ppe", "gpu_2s_ppe", "gpu_4s_ppe"]
    dual_keys = ["gpu_1s_dual", "gpu_2s_dual", "gpu_4s_dual"]

    ppe_fps = [by_key[k]["per_stream_fps"] for k in ppe_keys]
    dual_fps = [by_key[k]["per_stream_fps"] for k in dual_keys]
    ppe_agg = [by_key[k]["aggregate_fps"] for k in ppe_keys]
    dual_agg = [by_key[k]["aggregate_fps"] for k in dual_keys]

    bars1 = ax1.bar(x - width / 2, ppe_fps, width, label="PPE Only (best.pt)", color="#0284c7", edgecolor="#0f172a", linewidth=0.7)
    bars2 = ax1.bar(x + width / 2, dual_fps, width, label="PPE + Machinery Proxy (Dual-Pass)", color="#f59e0b", edgecolor="#0f172a", linewidth=0.7)

    ax1.axhline(30.0, color="#dc2626", linestyle="--", linewidth=1.4, label="30 FPS Real-Time Camera Target")

    max_fps_val = max(max(ppe_fps), max(dual_fps), 35.0)
    ax1.set_ylim(0, max_fps_val * 1.25)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stream_labels)
    ax1.set_ylabel("Sustained Per-Stream Throughput (FPS)")
    ax1.set_title(f"(a) Multi-Stream Frame Rate on {gpu_label}")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.set_axisbelow(True)

    for bar, agg, s_cnt in zip(bars1, ppe_agg, [1, 2, 4]):
        h = bar.get_height()
        sub = f"\n({agg:.0f} agg)" if s_cnt > 1 else ""
        ax1.text(bar.get_x() + bar.get_width() / 2, h + max_fps_val * 0.02, f"{h:.1f}{sub}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f172a")

    for bar, agg, s_cnt in zip(bars2, dual_agg, [1, 2, 4]):
        h = bar.get_height()
        sub = f"\n({agg:.0f} agg)" if s_cnt > 1 else ""
        ax1.text(bar.get_x() + bar.get_width() / 2, h + max_fps_val * 0.02, f"{h:.1f}{sub}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f172a")

    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)

    # Panel (b): Mean & P95 Batch Tick Latency (ms)
    ppe_mean = [by_key[k]["mean_latency_ms"] for k in ppe_keys]
    ppe_p95 = [by_key[k]["p95_latency_ms"] for k in ppe_keys]
    dual_mean = [by_key[k]["mean_latency_ms"] for k in dual_keys]
    dual_p95 = [by_key[k]["p95_latency_ms"] for k in dual_keys]

    b_lat1 = ax2.bar(x - width / 2, ppe_mean, width, label="PPE Only - Mean Latency", color="#0284c7", edgecolor="#0f172a", linewidth=0.7)
    b_lat2 = ax2.bar(x + width / 2, dual_mean, width, label="Dual-Pass - Mean Latency", color="#f59e0b", edgecolor="#0f172a", linewidth=0.7)

    ax2.plot(x - width / 2, ppe_p95, color="#0369a1", marker="D", markersize=5.5, linestyle="-.", linewidth=1.3, label="PPE Only - P95 Latency")
    ax2.plot(x + width / 2, dual_p95, color="#b45309", marker="s", markersize=5.5, linestyle="-.", linewidth=1.3, label="Dual-Pass - P95 Latency")
    ax2.axhline(33.33, color="#dc2626", linestyle="--", linewidth=1.3, label="33.3 ms Budget (30 FPS)")

    max_lat = max(max(ppe_p95), max(dual_p95), 40.0)
    ax2.set_ylim(0, max_lat * 1.25)
    ax2.set_xticks(x)
    ax2.set_xticklabels(stream_labels)
    ax2.set_ylabel("Synchronized Multi-Stream Tick Latency (ms)")
    ax2.set_title("(b) Mean & P95 Inference + ROI Compliance Latency")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.set_axisbelow(True)

    for bar, p95 in zip(b_lat1, ppe_p95):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, max(h, p95) + max_lat * 0.03, f"{h:.1f} ms\n(P95 {p95:.1f})", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f172a")

    for bar, p95 in zip(b_lat2, dual_p95):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, max(h, p95) + max_lat * 0.03, f"{h:.1f} ms\n(P95 {p95:.1f})", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f172a")

    ax2.legend(loc="upper left", frameon=True, fontsize=8.0)

    fig.suptitle("SiteSafe AI - Multi-Stream Edge Scalability Benchmark (1280x720 Input, YOLOv11n @ 640)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_gpu_vs_cpu_vram_chart(by_key: dict[str, dict], out_path: Path, gpu_label: str, gpu_vram_mb: float) -> None:
    """Render 300-DPI CUDA vs CPU latency/FPS comparison alongside Peak VRAM usage within the 4 GB budget."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    # Panel (a): CUDA RTX 3050 vs CPU Fallback (1 Stream)
    modes = [
        "CUDA GPU\n(PPE Only)",
        "CUDA GPU\n(PPE + Machinery)",
        "CPU Fallback\n(PPE Only)",
    ]
    mode_keys = ["gpu_1s_ppe", "gpu_1s_dual", "cpu_1s_ppe"]
    fps_vals = [by_key[k]["per_stream_fps"] for k in mode_keys]
    mean_lats = [by_key[k]["mean_latency_ms"] for k in mode_keys]
    p95_lats = [by_key[k]["p95_latency_ms"] for k in mode_keys]

    x1 = np.arange(len(modes))
    w1 = 0.34

    ax1_lat = ax1.twinx()
    b_fps = ax1.bar(x1 - w1 / 2, fps_vals, w1, label="Sustained FPS", color="#10b981", edgecolor="#0f172a", linewidth=0.7)
    b_lat = ax1_lat.bar(x1 + w1 / 2, mean_lats, w1, label="Mean Latency (ms)", color="#6366f1", edgecolor="#0f172a", linewidth=0.7)
    ax1_lat.plot(x1 + w1 / 2, p95_lats, color="#312e81", marker="o", linestyle="None", markersize=6, label="P95 Latency (ms)")

    ax1.axhline(30.0, color="#dc2626", linestyle="--", linewidth=1.3, label="30 FPS Real-Time Target")

    max_f = max(max(fps_vals), 35.0)
    max_l = max(max(p95_lats), 50.0)
    ax1.set_ylim(0, max_f * 1.28)
    ax1_lat.set_ylim(0, max_l * 1.28)

    ax1.set_xticks(x1)
    ax1.set_xticklabels(modes)
    ax1.set_ylabel("Throughput (FPS)", color="#047857", fontweight="bold")
    ax1_lat.set_ylabel("Inference Latency (ms)", color="#4338ca", fontweight="bold")
    speedup = by_key["gpu_1s_ppe"]["per_stream_fps"] / max(by_key["cpu_1s_ppe"]["per_stream_fps"], 1e-6)
    ax1.set_title(f"(a) {gpu_label} vs. CPU Fallback ({speedup:.1f}x GPU Speedup)")
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    ax1.set_axisbelow(True)

    for bar in b_fps:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + max_f * 0.02, f"{h:.1f}\nFPS", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#065f46")

    for bar, p95 in zip(b_lat, p95_lats):
        h = bar.get_height()
        ax1_lat.text(bar.get_x() + bar.get_width() / 2, max(h, p95) + max_l * 0.03, f"{h:.1f} ms\n(P95 {p95:.1f})", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#312e81")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_lat.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", frameon=True, fontsize=8.0, ncol=2)

    # Panel (b): Peak VRAM Usage vs 4 GB RTX 3050 Hardware Budget
    vram_keys = ["gpu_1s_ppe", "gpu_1s_dual", "gpu_2s_ppe", "gpu_2s_dual", "gpu_4s_ppe", "gpu_4s_dual"]
    vram_labels = ["1S\nPPE", "1S\nDual", "2S\nPPE", "2S\nDual", "4S\nPPE", "4S\nDual"]
    alloc_vals = [by_key[k]["peak_vram_allocated_mb"] for k in vram_keys]
    res_vals = [by_key[k]["peak_vram_reserved_mb"] for k in vram_keys]

    x2 = np.arange(len(vram_labels))
    w2 = 0.36
    b_alloc = ax2.bar(x2 - w2 / 2, alloc_vals, w2, label="Peak Allocated Tensor VRAM (MB)", color="#0ea5e9", edgecolor="#0f172a", linewidth=0.7)
    b_res = ax2.bar(x2 + w2 / 2, res_vals, w2, label="Peak Reserved CUDA Cache (MB)", color="#38bdf8", alpha=0.65, edgecolor="#0f172a", linewidth=0.7)

    budget_mb = round(gpu_vram_mb) if gpu_vram_mb > 0 else 4096
    ax2.axhline(budget_mb, color="#dc2626", linestyle="--", linewidth=1.6, label=f"GPU Hardware Ceiling ({budget_mb:,} MB / 4 GB)")
    peak_max_res = max(res_vals)
    headroom_mb = max(0.0, budget_mb - peak_max_res)
    ax2.axhspan(peak_max_res, budget_mb, color="#10b981", alpha=0.07, label=f"Available VRAM Headroom ({headroom_mb:,.0f} MB free)")

    ax2.set_ylim(0, budget_mb * 1.14)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(vram_labels)
    ax2.set_ylabel("GPU Memory (MB)")
    ax2.set_title(f"(b) Peak GPU VRAM Footprint vs. {budget_mb:,} MB Budget")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.set_axisbelow(True)

    for bar, alloc in zip(b_res, alloc_vals):
        r_mb = bar.get_height()
        pct = (r_mb / budget_mb) * 100.0
        ax2.text(
            bar.get_x(),
            r_mb + budget_mb * 0.018,
            f"{alloc:.0f}/{r_mb:.0f} MB\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#0f172a",
        )

    ax2.legend(loc="center right", frameon=True, fontsize=8.0)

    fig.suptitle("SiteSafe AI - Hardware Acceleration & Memory Headroom Analysis", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    has_cuda = torch.cuda.is_available()
    if not has_cuda:
        raise RuntimeError("CUDA GPU is required to run the RTX 3050 vs CPU benchmark suite.")

    gpu_props = torch.cuda.get_device_properties(0)
    gpu_name = gpu_props.name
    gpu_total_vram_mb = round(gpu_props.total_memory / (1024.0 * 1024.0), 1)
    sys_ram_gb = round(psutil.virtual_memory().total / (1024.0 ** 3), 2)

    print(f"[INFO] Hardware: {gpu_name} ({gpu_total_vram_mb:.0f} MB VRAM) | System RAM: {sys_ram_gb} GB")
    frames = load_benchmark_frames(DEMO_VIDEO, target_count=160)
    print(f"[INFO] Loaded {len(frames)} normalized {FRAME_W}x{FRAME_H} frames from {DEMO_VIDEO.relative_to(PROJECT_ROOT).as_posix()}")

    scenarios_cfg = [
        ("gpu_1s_ppe", "1 Stream (GPU - PPE Only)", "cuda", 1, False, WARMUP_TICKS_GPU, BENCH_TICKS_GPU),
        ("gpu_1s_dual", "1 Stream (GPU - PPE + Machinery Proxy)", "cuda", 1, True, WARMUP_TICKS_GPU, BENCH_TICKS_GPU),
        ("gpu_2s_ppe", "2 Concurrent Streams (GPU - PPE Only)", "cuda", 2, False, WARMUP_TICKS_GPU, BENCH_TICKS_GPU),
        ("gpu_2s_dual", "2 Concurrent Streams (GPU - PPE + Machinery Proxy)", "cuda", 2, True, WARMUP_TICKS_GPU, BENCH_TICKS_GPU),
        ("gpu_4s_ppe", "4 Concurrent Streams (GPU - PPE Only)", "cuda", 4, False, WARMUP_TICKS_GPU, BENCH_TICKS_GPU),
        ("gpu_4s_dual", "4 Concurrent Streams (GPU - PPE + Machinery Proxy)", "cuda", 4, True, WARMUP_TICKS_GPU, BENCH_TICKS_GPU),
        ("cpu_1s_ppe", "1 Stream (CPU Fallback - PPE Only)", "cpu", 1, False, WARMUP_TICKS_CPU, BENCH_TICKS_CPU),
    ]

    results_list: list[dict] = []
    for key, label, dev, streams, dual, warmup, ticks in scenarios_cfg:
        res = run_scenario(
            key=key,
            label=label,
            frames=frames,
            device=dev,
            streams=streams,
            dual_pass_machinery=dual,
            warmup_ticks=warmup,
            bench_ticks=ticks,
            gpu_total_vram_mb=gpu_total_vram_mb,
        )
        results_list.append(res)

    by_key = {r["key"]: r for r in results_list}

    chart_throughput = EVIDENCE_DIR / "m4_scalability_throughput.png"
    chart_vram = EVIDENCE_DIR / "m4_gpu_vs_cpu_vram.png"
    generate_scalability_chart(by_key, chart_throughput, gpu_name)
    generate_gpu_vs_cpu_vram_chart(by_key, chart_vram, gpu_name, gpu_total_vram_mb)

    payload = {
        "benchmark_metadata": {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "os": f"{platform.system()} {platform.release()}",
            "python_version": platform.python_version(),
            "pytorch_version": torch.__version__,
            "ultralytics_version": ultralytics.__version__,
            "gpu_name": gpu_name,
            "gpu_total_vram_mb": gpu_total_vram_mb,
            "cpu_logical_cores": psutil.cpu_count(logical=True),
            "cpu_physical_cores": psutil.cpu_count(logical=False),
            "system_total_ram_gb": sys_ram_gb,
            "input_video": DEMO_VIDEO.relative_to(PROJECT_ROOT).as_posix(),
            "input_resolution": f"{FRAME_W}x{FRAME_H}",
            "yolo_inference_imgsz": 640,
            "ppe_weights": PPE_WEIGHTS.relative_to(PROJECT_ROOT).as_posix(),
            "machinery_proxy_weights": "yolo11n.pt (COCO classes [5, 7])",
        },
        "scenarios": results_list,
        "generated_charts": [
            chart_throughput.relative_to(PROJECT_ROOT).as_posix(),
            chart_vram.relative_to(PROJECT_ROOT).as_posix(),
        ],
    }

    json_out = EVIDENCE_DIR / "m4_scalability_results.json"
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8", newline="\n")
    print(f"[INFO] Saved benchmark summary to {json_out.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"[INFO] Saved 300-DPI charts to {chart_throughput.name} and {chart_vram.name}")


if __name__ == "__main__":
    main()
