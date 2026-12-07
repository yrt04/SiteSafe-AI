"""WebSocket inference server for real-time PPE and Red Zone safety monitoring."""

import argparse
import asyncio
import base64
import json
import math
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import websockets
from websockets.asyncio.server import serve

import db

DEFAULT_PORT = 8765
DEFAULT_CAMERA = 0
DEFAULT_MODEL = (
    "runs/detect/train/weights/best.pt"
    if Path("runs/detect/train/weights/best.pt").exists()
    else "yolo11n.pt"
)
COCO_PROXY_MODEL = "yolo11n.pt"
COCO_MACHINERY_CLASSES = [5, 7]  # COCO bus (5) and truck (7) as heavy-machinery proxies
MACHINERY_CONF_THRESHOLD = 0.35
DEFAULT_MACHINERY_PROXIMITY_PX = 60
RED_ZONE_OVERLAP_THRESHOLD = 0.15

CONFIDENCE_THRESHOLD = 0.35
IOU_THRESHOLD = 0.70
CONTAINMENT_THRESHOLD = 0.30
ALERT_COOLDOWN_SECONDS = 10.0
JPEG_QUALITY = 75
MAX_FPS = 30
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FRAME_DROP_TIMEOUT_SECONDS = 3.0

RECORDINGS_DIR = Path("recordings")
SCREENSHOTS_DIR = Path("screenshots")
DEMO_VIDEOS_DIR = Path("demo_videos")

# Enterprise overlay palette (BGR)
BGR_SAFE_EMERALD = (129, 185, 16)    # #10b981 compliant Person
BGR_DANGER_CRIMSON = (68, 68, 239)   # #ef4444 violating Person
BGR_WARN_AMBER = (11, 158, 245)      # #f59e0b MACHINERY
BGR_PPE_CYAN = (212, 182, 6)         # #06b6d4 helmet
BGR_PPE_BLUE = (233, 165, 14)        # #0ea5e9 vest
BGR_PPE_VIOLET = (246, 92, 139)      # #8b5cf6 goggles
BGR_PPE_TEAL = (166, 184, 20)        # #14b8a6 gloves
BGR_PPE_INDIGO = (241, 102, 99)      # #6366f1 boots
BGR_DEBUG_SLATE = (165, 140, 118)    # Auxiliary debug classes
BGR_PILL_BG = (27, 20, 14)           # Solid dark slate label background
BGR_PILL_BORDER = (68, 53, 40)

CORE_VISIBLE_CLASSES = {"Person", "helmet", "vest"}
SHORT_VIOLATION_TAGS = {
    "NO_HELMET": "NO HELMET",
    "NO_VEST": "NO VEST",
    "RED_ZONE_BREACH": "RED ZONE",
    "NO_GOGGLES": "NO GOGGLES",
    "NO_GLOVES": "NO GLOVES",
    "NO_BOOTS": "NO BOOTS",
}

VIOLATION_LABELS = {
    "NO_HELMET": "PPE Violation: Worker without safety helmet (NO_HELMET)",
    "NO_VEST": "PPE Violation: Worker without high-visibility vest (NO_VEST)",
    "RED_ZONE_BREACH": "Hazard Breach: Worker inside Red Zone or machinery proximity (RED_ZONE_BREACH)",
    "NO_GOGGLES": "PPE Violation: Worker without safety goggles (NO_GOGGLES)",
    "NO_GLOVES": "PPE Violation: Worker without safety gloves (NO_GLOVES)",
    "NO_BOOTS": "PPE Violation: Worker without safety boots (NO_BOOTS)",
}


def box_containment_ratio(ppe_box: list[float], region_box: list[float]) -> float:
    x1, y1, x2, y2 = ppe_box
    rx1, ry1, rx2, ry2 = region_box

    ppe_area = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
    if ppe_area <= 0.0:
        return 0.0

    ix1 = max(float(x1), float(rx1))
    iy1 = max(float(y1), float(ry1))
    ix2 = min(float(x2), float(rx2))
    iy2 = min(float(y2), float(ry2))

    inter_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter_area / ppe_area


def centroid_in_box(ppe_box: list[float], container_box: list[float]) -> bool:
    cx = 0.5 * (float(ppe_box[0]) + float(ppe_box[2]))
    cy = 0.5 * (float(ppe_box[1]) + float(ppe_box[3]))
    rx1, ry1, rx2, ry2 = container_box
    return float(rx1) <= cx <= float(rx2) and float(ry1) <= cy <= float(ry2)


def box_clearance_px(box_a: list[float], box_b: list[float]) -> float:
    """Return Euclidean edge-to-edge clearance in pixels between two boxes (0.0 if overlapping)."""
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    dx = max(0.0, max(bx1 - ax2, ax1 - bx2))
    dy = max(0.0, max(by1 - ay2, ay1 - by2))
    return math.hypot(dx, dy)


def matches_person_region(
    ppe_box: list[float],
    region_box: list[float],
    expanded_region_box: list[float],
    containment_threshold: float = CONTAINMENT_THRESHOLD,
) -> bool:
    """Match a PPE box to an anatomical ROI via BCR >= threshold or expanded centroid fallback."""
    if box_containment_ratio(ppe_box, region_box) >= containment_threshold:
        return True
    if box_containment_ratio(ppe_box, expanded_region_box) >= containment_threshold:
        return True
    return centroid_in_box(ppe_box, expanded_region_box)


def evaluate_ppe_compliance(
    detections: list[dict],
    require_helmet: bool = True,
    require_vest: bool = True,
    require_goggles: bool = False,
    require_gloves: bool = False,
    require_boots: bool = False,
) -> list[dict]:
    """Evaluate per-person helmet, vest, goggles, gloves, and boots compliance via anatomical ROI matching."""
    persons = [d for d in detections if d["class"] == "Person"]
    helmets = [d for d in detections if d["class"] == "helmet"]
    no_helmets = [d for d in detections if d["class"] == "no_helmet"]
    vests = [d for d in detections if d["class"] == "vest"]
    goggles = [d for d in detections if d["class"] == "goggles"]
    no_goggles = [d for d in detections if d["class"] == "no_goggle"]
    gloves = [d for d in detections if d["class"] == "gloves"]
    no_gloves = [d for d in detections if d["class"] == "no_gloves"]
    boots = [d for d in detections if d["class"] == "boots"]
    no_boots = [d for d in detections if d["class"] == "no_boots"]

    violations: list[dict] = []

    for person_idx, person in enumerate(persons):
        px1, py1, px2, py2 = person["bbox"]
        pw = max(1.0, float(px2 - px1))
        ph = max(1.0, float(py2 - py1))

        # Anatomical ROIs partitioned from each detected Person bounding box.
        head_box = [px1, py1, px2, py1 + 0.40 * ph]
        expanded_head_box = [
            px1 - 0.10 * pw,
            py1 - 0.15 * ph,
            px2 + 0.10 * pw,
            py1 + 0.40 * ph,
        ]

        torso_box = [px1, py1 + 0.20 * ph, px2, py1 + 0.80 * ph]
        expanded_torso_box = [
            px1 - 0.05 * pw,
            py1 + 0.20 * ph,
            px2 + 0.05 * pw,
            py1 + 0.80 * ph,
        ]

        person_box = [px1, py1, px2, py2]
        expanded_person_box = [px1 - 0.08 * pw, py1, px2 + 0.08 * pw, py2]

        hands_box = [px1, py1 + 0.25 * ph, px2, py1 + 0.85 * ph]
        expanded_hands_box = [
            px1 - 0.08 * pw,
            py1 + 0.25 * ph,
            px2 + 0.08 * pw,
            py1 + 0.85 * ph,
        ]

        feet_box = [px1, py1 + 0.70 * ph, px2, py2]
        expanded_feet_box = [
            px1 - 0.08 * pw,
            py1 + 0.70 * ph,
            px2 + 0.08 * pw,
            py2 + 0.05 * ph,
        ]

        if require_helmet:
            has_no_helmet = any(
                matches_person_region(nh["bbox"], head_box, expanded_head_box)
                for nh in no_helmets
            )
            has_helmet = any(
                matches_person_region(h["bbox"], head_box, expanded_head_box)
                for h in helmets
            )
            if has_no_helmet or not has_helmet:
                violations.append({
                    "type": "NO_HELMET",
                    "person_index": person_idx,
                    "person_bbox": [px1, py1, px2, py2],
                    "person_confidence": person["confidence"],
                    "reason": "explicit_no_helmet" if has_no_helmet else "missing_helmet_in_head_region",
                })

        if require_vest:
            has_vest = any(
                matches_person_region(v["bbox"], torso_box, expanded_torso_box)
                for v in vests
            )
            if not has_vest:
                violations.append({
                    "type": "NO_VEST",
                    "person_index": person_idx,
                    "person_bbox": [px1, py1, px2, py2],
                    "person_confidence": person["confidence"],
                    "reason": "missing_vest_in_torso_region",
                })

        if require_goggles:
            has_no_goggles = any(
                matches_person_region(ng["bbox"], head_box, expanded_head_box)
                for ng in no_goggles
            )
            has_goggles = any(
                matches_person_region(g["bbox"], head_box, expanded_head_box)
                for g in goggles
            )
            if has_no_goggles or not has_goggles:
                violations.append({
                    "type": "NO_GOGGLES",
                    "person_index": person_idx,
                    "person_bbox": [px1, py1, px2, py2],
                    "person_confidence": person["confidence"],
                    "reason": "explicit_no_goggle" if has_no_goggles else "missing_goggles_in_head_region",
                })

        if require_gloves:
            has_no_gloves = any(
                matches_person_region(ngl["bbox"], person_box, expanded_person_box)
                for ngl in no_gloves
            )
            has_gloves = any(
                matches_person_region(gl["bbox"], hands_box, expanded_hands_box)
                for gl in gloves
            )
            if has_no_gloves or not has_gloves:
                violations.append({
                    "type": "NO_GLOVES",
                    "person_index": person_idx,
                    "person_bbox": [px1, py1, px2, py2],
                    "person_confidence": person["confidence"],
                    "reason": "explicit_no_gloves" if has_no_gloves else "missing_gloves_in_hands_region",
                })

        if require_boots:
            has_no_boots = any(
                matches_person_region(nb["bbox"], feet_box, expanded_feet_box)
                for nb in no_boots
            )
            has_boots = any(
                matches_person_region(b["bbox"], feet_box, expanded_feet_box)
                for b in boots
            )
            if has_no_boots or not has_boots:
                violations.append({
                    "type": "NO_BOOTS",
                    "person_index": person_idx,
                    "person_bbox": [px1, py1, px2, py2],
                    "person_confidence": person["confidence"],
                    "reason": "explicit_no_boots" if has_no_boots else "missing_boots_in_feet_region",
                })

    return violations


def _bbox_polygon_overlap_ratio(
    bbox: list[float],
    contour: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> float:
    """Return fraction of Person bounding-box area overlapping the Red Zone polygon via local raster mask."""
    x1, y1, x2, y2 = map(float, bbox)
    box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if box_area <= 0.0:
        return 0.0

    poly_min_x = float(np.min(contour[:, 0]))
    poly_max_x = float(np.max(contour[:, 0]))
    poly_min_y = float(np.min(contour[:, 1]))
    poly_max_y = float(np.max(contour[:, 1]))

    if x2 <= poly_min_x or x1 >= poly_max_x or y2 <= poly_min_y or y1 >= poly_max_y:
        return 0.0

    ix1 = max(0, int(math.floor(x1)))
    iy1 = max(0, int(math.floor(y1)))
    ix2 = min(frame_width, int(math.ceil(x2)))
    iy2 = min(frame_height, int(math.ceil(y2)))
    bw = ix2 - ix1
    bh = iy2 - iy1
    if bw <= 0 or bh <= 0:
        return 0.0

    local_mask = np.zeros((bh, bw), dtype=np.uint8)
    shifted_pts = np.round(contour - np.array([[ix1, iy1]], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(local_mask, [shifted_pts], 1)
    overlap_px = float(cv2.countNonZero(local_mask))
    return overlap_px / box_area


def evaluate_red_zone_and_machinery(
    detections: list[dict],
    frame_width: int,
    frame_height: int,
    red_zone_polygon: list[list[float]],
    enable_red_zone: bool = True,
    machinery_boxes: list[dict] | None = None,
    enable_machinery_proxy: bool = True,
    machinery_proximity_px: int = DEFAULT_MACHINERY_PROXIMITY_PX,
) -> list[dict]:
    """Flag RED_ZONE_BREACH via footpoint, torso center, >=15% bbox area overlap, or machinery proximity."""
    persons = [d for d in detections if d["class"] == "Person"]
    if not persons:
        return []

    contour = None
    if enable_red_zone and len(red_zone_polygon) >= 3:
        pts = [
            [float(nx) * frame_width, float(ny) * frame_height]
            for nx, ny in red_zone_polygon
        ]
        contour = np.array(pts, dtype=np.float32)

    active_machinery = machinery_boxes if (enable_machinery_proxy and machinery_boxes) else []
    margin = max(0.0, float(machinery_proximity_px))

    violations: list[dict] = []
    for person_idx, person in enumerate(persons):
        px1, py1, px2, py2 = person["bbox"]
        foot_x = 0.5 * (float(px1) + float(px2))
        foot_y = float(py2)
        center_x = foot_x
        center_y = 0.5 * (float(py1) + float(py2))

        in_polygon = False
        poly_trigger = ""
        overlap_ratio = 0.0
        if contour is not None:
            if cv2.pointPolygonTest(contour, (foot_x, foot_y), False) >= 0.0:
                in_polygon = True
                poly_trigger = "red_zone_footpoint_breach"
            elif cv2.pointPolygonTest(contour, (center_x, center_y), False) >= 0.0:
                in_polygon = True
                poly_trigger = "red_zone_torso_center_breach"
            else:
                overlap_ratio = _bbox_polygon_overlap_ratio(
                    [px1, py1, px2, py2], contour, frame_width, frame_height
                )
                if overlap_ratio >= RED_ZONE_OVERLAP_THRESHOLD:
                    in_polygon = True
                    poly_trigger = "red_zone_area_overlap_breach"

        near_machinery = False
        if active_machinery:
            near_machinery = any(
                box_clearance_px([px1, py1, px2, py2], m["bbox"]) <= margin
                for m in active_machinery
            )

        if in_polygon or near_machinery:
            if in_polygon and near_machinery:
                reason = "polygon_and_machinery_proximity"
            elif in_polygon:
                reason = poly_trigger
            else:
                reason = "machinery_proximity_breach"

            violations.append({
                "type": "RED_ZONE_BREACH",
                "person_index": person_idx,
                "person_bbox": [px1, py1, px2, py2],
                "person_confidence": person["confidence"],
                "footpoint": [round(foot_x, 1), round(foot_y, 1)],
                "torso_center": [round(center_x, 1), round(center_y, 1)],
                "overlap_ratio": round(overlap_ratio, 3),
                "reason": reason,
            })

    return violations


def list_demo_videos(directory: Path = DEMO_VIDEOS_DIR) -> list[str]:
    """Return relative POSIX paths of local video files inside demo_videos/."""
    directory.mkdir(parents=True, exist_ok=True)
    allowed_exts = {".mp4", ".avi", ".mov", ".mkv"}
    videos = sorted(
        p.as_posix()
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in allowed_exts
    )
    return videos


class ThreadedCamera:
    """Decouples OpenCV webcam or looping video-file capture from the inference loop."""

    def __init__(
        self,
        source: int | str,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
        fps: int = MAX_FPS,
    ):
        self.source = source
        self.is_file = isinstance(source, str)
        self.width = width
        self.height = height
        self.fps = fps
        self.cap = None
        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        self.frame = None
        self.ret = False
        self.failed = False
        self.consecutive_failures = 0
        self.last_frame_ts = 0.0
        self.file_interval = 1.0 / max(1, fps)

    def start(self) -> bool:
        if self.is_file and not Path(str(self.source)).is_file():
            return False

        try:
            self.cap = cv2.VideoCapture(self.source)
        except Exception:
            self.cap = None
            return False

        if self.cap is None or not self.cap.isOpened():
            self.release()
            return False

        if self.is_file:
            native_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if not (5.0 <= native_fps <= 60.0):
                native_fps = float(self.fps)
            self.file_interval = 1.0 / native_fps
        else:
            # Force MJPG + single-frame driver buffer so read() never serves stale queued frames.
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.failed = False
        self.consecutive_failures = 0
        self.last_frame_ts = time.perf_counter()
        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

        for _ in range(75):
            if self.frame is not None or self.failed:
                break
            time.sleep(0.02)

        if self.frame is None:
            self.release()
            return False
        return True

    def isOpened(self) -> bool:
        return self.cap is not None and self.cap.isOpened() and self.running and not self.failed

    def _worker(self):
        next_tick = time.perf_counter()
        while self.running and self.cap and self.cap.isOpened():
            try:
                ret, frame = self.cap.read()
            except Exception:
                ret, frame = False, None

            if not ret or frame is None:
                if self.is_file:
                    # Loop local demo video seamlessly when reaching EOF.
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = self.cap.read()
                    if not ret or frame is None:
                        self.cap.release()
                        self.cap = cv2.VideoCapture(self.source)
                        ret, frame = self.cap.read()
                    if not ret or frame is None:
                        self.failed = True
                        self.running = False
                        break
                    next_tick = time.perf_counter()
                else:
                    self.consecutive_failures += 1
                    if self.consecutive_failures >= 100:
                        self.failed = True
                        self.running = False
                        break
                    time.sleep(0.02)
                    continue

            if ret and frame is not None:
                self.consecutive_failures = 0
                if (frame.shape[1], frame.shape[0]) != (self.width, self.height):
                    frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
                with self.lock:
                    self.frame = frame
                    self.ret = True
                    self.last_frame_ts = time.perf_counter()

            if self.is_file:
                next_tick += self.file_interval
                sleep_dur = next_tick - time.perf_counter()
                if sleep_dur > 0:
                    time.sleep(sleep_dur)
                else:
                    next_tick = time.perf_counter()

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def get(self, prop_id):
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if self.cap:
            return self.cap.get(prop_id)
        return 0

    def release(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=0.5)
        if self.cap:
            self.cap.release()
            self.cap = None
        self.frame = None


class VideoStreamer:
    """Coordinates video capture, PPE + Red Zone + Machinery inference, SQLite auditing, and WebSockets."""

    def __init__(self, camera_index: int, model_name: str):
        self.camera_index = camera_index
        self.model_name = model_name
        self.clients: set[websockets.ServerConnection] = set()

        self.source_type: str = "webcam"
        self.source_path: str = ""

        self.capture_task = None
        self.streaming = False
        self.fps = 0.0
        self.model = None
        self.machinery_model = None
        self.cam = None
        self.device = "cpu"

        # Runtime-configurable detection, Red Zone, machinery, and privacy parameters
        self.confidence_threshold: float = CONFIDENCE_THRESHOLD
        self.cooldown_seconds: float = ALERT_COOLDOWN_SECONDS
        self.require_helmet: bool = True
        self.require_vest: bool = True
        self.require_goggles: bool = False
        self.require_gloves: bool = False
        self.require_boots: bool = False
        self.enable_red_zone: bool = True
        self.red_zone_polygon: list[list[float]] = []
        self.enable_machinery_proxy: bool = True
        self.machinery_proximity_px: int = DEFAULT_MACHINERY_PROXIMITY_PX
        self.privacy_blur: bool = False
        self.show_debug_classes: bool = False

        self.is_recording = False
        self.video_writer = None
        self.recording_filename = ""
        self.recording_start_time = None
        self.frames_recorded = 0

        self.latest_annotated_frame = None
        self.total_detections = 0
        self.session_start = datetime.now()
        self.last_alert_time: dict[str, float] = {}

        db.init_db()
        counts = db.get_violation_counts()
        self.total_violations_logged: int = counts["total"]
        self.unacknowledged_violations: int = counts["unacknowledged"]

    def get_settings(self) -> dict:
        return {
            "confidence_threshold": round(self.confidence_threshold, 2),
            "cooldown_seconds": round(self.cooldown_seconds, 1),
            "require_helmet": self.require_helmet,
            "require_vest": self.require_vest,
            "require_goggles": self.require_goggles,
            "require_gloves": self.require_gloves,
            "require_boots": self.require_boots,
            "enable_red_zone": self.enable_red_zone,
            "enable_machinery_proxy": self.enable_machinery_proxy,
            "machinery_proximity_px": int(self.machinery_proximity_px),
            "privacy_blur": self.privacy_blur,
            "show_debug_classes": self.show_debug_classes,
        }

    def update_settings(self, payload: dict) -> dict:
        if "confidence_threshold" in payload:
            val = float(payload["confidence_threshold"])
            self.confidence_threshold = max(0.15, min(0.85, val))
        if "cooldown_seconds" in payload:
            val = float(payload["cooldown_seconds"])
            self.cooldown_seconds = max(3.0, min(60.0, val))
        if "require_helmet" in payload:
            self.require_helmet = bool(payload["require_helmet"])
        if "require_vest" in payload:
            self.require_vest = bool(payload["require_vest"])
        if "require_goggles" in payload:
            self.require_goggles = bool(payload["require_goggles"])
        if "require_gloves" in payload:
            self.require_gloves = bool(payload["require_gloves"])
        if "require_boots" in payload:
            self.require_boots = bool(payload["require_boots"])
        if "enable_red_zone" in payload:
            self.enable_red_zone = bool(payload["enable_red_zone"])
        if "enable_machinery_proxy" in payload:
            self.enable_machinery_proxy = bool(payload["enable_machinery_proxy"])
        if "machinery_proximity_px" in payload:
            val_px = int(round(float(payload["machinery_proximity_px"])))
            self.machinery_proximity_px = max(20, min(150, val_px))
        if "privacy_blur" in payload:
            self.privacy_blur = bool(payload["privacy_blur"])
        if "show_debug_classes" in payload:
            self.show_debug_classes = bool(payload["show_debug_classes"])

        current = self.get_settings()
        print(
            f"[CFG] Updated rules: conf={current['confidence_threshold']:.2f}, "
            f"cooldown={current['cooldown_seconds']:.1f}s, "
            f"helmet={current['require_helmet']}, vest={current['require_vest']}, "
            f"goggles={current['require_goggles']}, gloves={current['require_gloves']}, "
            f"boots={current['require_boots']}, red_zone={current['enable_red_zone']}, "
            f"machinery={current['enable_machinery_proxy']} ({current['machinery_proximity_px']}px), "
            f"pdpl_blur={current['privacy_blur']}, debug_cls={current['show_debug_classes']}"
        )
        return current

    def set_red_zone(self, raw_points: list) -> list[list[float]]:
        sanitized: list[list[float]] = []
        if isinstance(raw_points, list):
            for pt in raw_points:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    nx = max(0.0, min(1.0, float(pt[0])))
                    ny = max(0.0, min(1.0, float(pt[1])))
                    sanitized.append([round(nx, 4), round(ny, 4)])

        self.red_zone_polygon = sanitized if len(sanitized) >= 3 else []
        print(f"[ROI] Red zone polygon updated ({len(self.red_zone_polygon)} vertices)")
        return self.red_zone_polygon

    def get_source_state(self) -> dict:
        return {
            "source_type": self.source_type,
            "source_path": self.source_path,
            "available_videos": list_demo_videos(),
            "streaming": self.streaming,
        }

    async def switch_source(self, source_type: str, path: str = "") -> dict:
        norm_type = (source_type or "webcam").lower()
        if norm_type not in ("webcam", "video"):
            return {
                "type": "source_status",
                "success": False,
                **self.get_source_state(),
                "message": f"Unsupported source_type: {source_type}",
            }

        clean_path = (path or "").strip().replace("\\", "/")
        if norm_type == "video":
            if not clean_path or not Path(clean_path).is_file():
                return {
                    "type": "source_status",
                    "success": False,
                    **self.get_source_state(),
                    "message": f"Video file not found: {clean_path or '(empty path)'}",
                }

        was_streaming = self.streaming
        if self.capture_task is not None:
            self.streaming = False
            self.capture_task.cancel()
            try:
                await self.capture_task
            except asyncio.CancelledError:
                pass
            self.capture_task = None

        if self.cam is not None:
            self.cam.release()
            self.cam = None

        self.source_type = norm_type
        self.source_path = clean_path if norm_type == "video" else ""
        label = f"video '{self.source_path}'" if norm_type == "video" else f"webcam #{self.camera_index}"
        print(f"[SRC] Switched video source to {label}")

        if was_streaming or norm_type == "video":
            self.capture_task = asyncio.create_task(self.capture_loop())

        return {
            "type": "source_status",
            "success": True,
            **self.get_source_state(),
            "streaming": self.streaming,
            "message": f"Active source: {self.source_path if norm_type == 'video' else 'Live Webcam'}",
        }

    def _init_model(self):
        if torch.cuda.is_available():
            self.device = "cuda"
            device_label = torch.cuda.get_device_name(0)
        else:
            self.device = "cpu"
            device_label = "CPU"

        if self.model is None:
            print(f"[INFO] Compute device: {device_label}")
            print(f"[INFO] Loading PPE weights: {self.model_name}")
            self.model = YOLO(self.model_name)
            self.model.to(self.device)
            print(f"[INFO] PPE model ready ({len(self.model.names)} classes)")

            # Pre-warm CUDA kernels with a dummy 640x640 tensor to avoid a latency spike on frame 1.
            dummy = torch.zeros((1, 3, 640, 640), device=self.device)
            try:
                self.model(dummy, verbose=False)
            except Exception:
                pass

        if self.enable_machinery_proxy and self.machinery_model is None and Path(COCO_PROXY_MODEL).is_file():
            print(f"[INFO] Loading COCO machinery proxy weights: {COCO_PROXY_MODEL}")
            self.machinery_model = YOLO(COCO_PROXY_MODEL)
            self.machinery_model.to(self.device)
            dummy = torch.zeros((1, 3, 640, 640), device=self.device)
            try:
                self.machinery_model(dummy, verbose=False)
            except Exception:
                pass

    def _init_camera(self):
        if self.cam is not None and self.cam.isOpened():
            return

        target: int | str = self.source_path if self.source_type == "video" else self.camera_index
        self.cam = ThreadedCamera(target, FRAME_WIDTH, FRAME_HEIGHT, MAX_FPS)
        if not self.cam.start():
            print(f"[ERROR] Failed to open capture source: {target}", file=sys.stderr)
            self.cam = None
            return

        w = int(self.cam.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[INFO] Capture source initialized ({target}, {w}x{h})")

    def _draw_corner_box(
        self,
        frame,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        color_bgr: tuple[int, int, int],
        thickness: int = 2,
    ) -> None:
        """Render an enterprise corner-bracket bounding box with a subtle 1px perimeter guide."""
        guide_color = (
            max(20, int(color_bgr[0] * 0.42)),
            max(20, int(color_bgr[1] * 0.42)),
            max(20, int(color_bgr[2] * 0.42)),
        )
        cv2.rectangle(frame, (x1, y1), (x2, y2), guide_color, 1, cv2.LINE_AA)

        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        arm = max(8, min(26, int(min(bw, bh) * 0.22)))

        # Top-left
        cv2.line(frame, (x1, y1), (x1 + arm, y1), color_bgr, thickness, cv2.LINE_AA)
        cv2.line(frame, (x1, y1), (x1, y1 + arm), color_bgr, thickness, cv2.LINE_AA)
        # Top-right
        cv2.line(frame, (x2, y1), (x2 - arm, y1), color_bgr, thickness, cv2.LINE_AA)
        cv2.line(frame, (x2, y1), (x2, y1 + arm), color_bgr, thickness, cv2.LINE_AA)
        # Bottom-left
        cv2.line(frame, (x1, y2), (x1 + arm, y2), color_bgr, thickness, cv2.LINE_AA)
        cv2.line(frame, (x1, y2), (x1, y2 - arm), color_bgr, thickness, cv2.LINE_AA)
        # Bottom-right
        cv2.line(frame, (x2, y2), (x2 - arm, y2), color_bgr, thickness, cv2.LINE_AA)
        cv2.line(frame, (x2, y2), (x2, y2 - arm), color_bgr, thickness, cv2.LINE_AA)

    def _draw_label_pill(
        self,
        frame,
        text: str,
        anchor_x: int,
        anchor_y: int,
        accent_bgr: tuple[int, int, int],
        font_scale: float = 0.50,
    ) -> None:
        """Render a solid dark slate label pill with a left status accent bar and white text."""
        h_frame, w_frame = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
        pad_x = 10
        pad_y = 6
        pill_w = tw + pad_x * 2 + 4
        pill_h = th + baseline + pad_y * 2

        px1 = max(4, min(w_frame - pill_w - 4, anchor_x))
        py2 = anchor_y - 5
        if py2 - pill_h < 4:
            py1 = min(h_frame - pill_h - 4, max(4, anchor_y + 6))
            py2 = py1 + pill_h
        else:
            py1 = py2 - pill_h

        px2 = px1 + pill_w
        cv2.rectangle(frame, (px1, py1), (px2, py2), BGR_PILL_BG, -1)
        cv2.rectangle(frame, (px1, py1), (px2, py2), BGR_PILL_BORDER, 1, cv2.LINE_AA)
        cv2.rectangle(frame, (px1, py1), (px1 + 4, py2), accent_bgr, -1)
        cv2.putText(
            frame,
            text,
            (px1 + 9, py2 - baseline - pad_y + 1),
            font,
            font_scale,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )

    def _apply_privacy_blur(self, frame, detections: list[dict]) -> None:
        """Apply Saudi PDPL Gaussian face blur to the upper-head region of each detected Person."""
        if not self.privacy_blur:
            return

        h_frame, w_frame = frame.shape[:2]
        for det in detections:
            if det["class"] != "Person":
                continue
            x1, y1, x2, y2 = det["bbox"]
            pw = max(1, x2 - x1)
            ph = max(1, y2 - y1)

            fx1 = max(0, int(round(x1 + 0.25 * pw)))
            fx2 = min(w_frame, int(round(x1 + 0.75 * pw)))
            fy1 = max(0, int(round(y1 + 0.10 * ph)))
            fy2 = min(h_frame, int(round(y1 + 0.35 * ph)))

            rw = fx2 - fx1
            rh = fy2 - fy1
            if rw >= 4 and rh >= 4:
                kx = max(23, int(rw // 2) | 1)
                ky = max(23, int(rh // 2) | 1)
                roi = frame[fy1:fy2, fx1:fx2]
                frame[fy1:fy2, fx1:fx2] = cv2.GaussianBlur(roi, (kx, ky), 0)

    def _draw_red_zone_overlay(self, frame):
        """Render translucent red hazard polygon on the frame when active."""
        if not self.enable_red_zone or len(self.red_zone_polygon) < 3:
            return

        h, w = frame.shape[:2]
        pts = np.array(
            [[int(round(nx * w)), int(round(ny * h))] for nx, ny in self.red_zone_polygon],
            dtype=np.int32,
        )
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], BGR_DANGER_CRIMSON)
        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
        cv2.polylines(frame, [pts], isClosed=True, color=BGR_DANGER_CRIMSON, thickness=2, lineType=cv2.LINE_AA)

        for vx, vy in pts:
            cv2.circle(frame, (int(vx), int(vy)), 4, BGR_WARN_AMBER, -1, cv2.LINE_AA)

        anchor_idx = int(np.argmin(pts[:, 1]))
        self._draw_label_pill(
            frame,
            "RESTRICTED RED ZONE",
            int(pts[anchor_idx, 0]),
            int(pts[anchor_idx, 1]),
            BGR_DANGER_CRIMSON,
            font_scale=0.48,
        )

    def _detect_machinery(self, frame) -> list[dict]:
        """Run secondary COCO bus/truck pass and return detected MACHINERY boxes without mutating frame."""
        if not self.enable_machinery_proxy:
            return []

        if self.machinery_model is None:
            if not Path(COCO_PROXY_MODEL).is_file():
                return []
            self.machinery_model = YOLO(COCO_PROXY_MODEL)
            self.machinery_model.to(self.device)

        results = self.machinery_model.predict(
            source=frame,
            classes=COCO_MACHINERY_CLASSES,
            conf=MACHINERY_CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            verbose=False,
            device=self.device,
        )

        machinery_boxes: list[dict] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                machinery_boxes.append({
                    "class": "MACHINERY",
                    "confidence": round(conf, 3),
                    "bbox": [x1, y1, x2, y2],
                })
        return machinery_boxes

    def _extract_detections(self, results) -> list[dict]:
        """Extract raw filtered detections from YOLO results prior to overlay rendering."""
        detections: list[dict] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                conf = float(box.conf[0])
                if conf < self.confidence_threshold:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cls_id = int(box.cls[0])
                detections.append({
                    "class": result.names[cls_id],
                    "confidence": round(conf, 3),
                    "bbox": [x1, y1, x2, y2],
                })
        return detections

    def _render_scene_overlays(
        self,
        frame,
        detections: list[dict],
        machinery_boxes: list[dict],
        violations: list[dict],
    ) -> None:
        """Render clean corner-bracket boxes and single non-overlapping dark status pills."""
        h_frame, w_frame = frame.shape[:2]

        # 1. Machinery boxes + safety clearance halo
        margin = int(self.machinery_proximity_px)
        for mach in machinery_boxes:
            mx1, my1, mx2, my2 = mach["bbox"]
            self._draw_corner_box(frame, mx1, my1, mx2, my2, BGR_WARN_AMBER, thickness=2)
            bx1 = max(0, mx1 - margin)
            by1 = max(0, my1 - margin)
            bx2 = min(w_frame - 1, mx2 + margin)
            by2 = min(h_frame - 1, my2 + margin)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (20, 110, 180), 1, cv2.LINE_AA)
            self._draw_label_pill(
                frame,
                f"MACHINERY {mach['confidence']:.0%}",
                mx1,
                my1,
                BGR_WARN_AMBER,
                font_scale=0.50,
            )

        # 2. Core PPE (helmet, vest), enabled secondary PPE (goggles, gloves, boots), and optional debug classes
        visible_classes = set(CORE_VISIBLE_CLASSES)
        if self.require_goggles:
            visible_classes.add("goggles")
        if self.require_gloves:
            visible_classes.add("gloves")
        if self.require_boots:
            visible_classes.add("boots")

        for det in detections:
            cls_name = det["class"]
            if cls_name == "Person":
                continue
            if not self.show_debug_classes and cls_name not in visible_classes:
                continue

            x1, y1, x2, y2 = det["bbox"]
            if cls_name == "helmet":
                accent = BGR_PPE_CYAN
                tag = f"HELMET {det['confidence']:.0%}"
            elif cls_name == "vest":
                accent = BGR_PPE_BLUE
                tag = f"VEST {det['confidence']:.0%}"
            elif cls_name == "goggles":
                accent = BGR_PPE_VIOLET
                tag = f"GOGGLES {det['confidence']:.0%}"
            elif cls_name == "gloves":
                accent = BGR_PPE_TEAL
                tag = f"GLOVES {det['confidence']:.0%}"
            elif cls_name == "boots":
                accent = BGR_PPE_INDIGO
                tag = f"BOOTS {det['confidence']:.0%}"
            else:
                accent = BGR_DEBUG_SLATE
                tag = f"{cls_name.upper()} {det['confidence']:.0%}"

            self._draw_corner_box(frame, x1, y1, x2, y2, accent, thickness=2)
            self._draw_label_pill(frame, tag, x1, y1, accent, font_scale=0.46)

        # 3. Workers (emerald compliant vs crimson violating) with a single top status tag
        violations_by_person: dict[int, list[str]] = {}
        for v in violations:
            p_idx = v["person_index"]
            v_list = violations_by_person.setdefault(p_idx, [])
            if v["type"] not in v_list:
                v_list.append(v["type"])

        persons = [d for d in detections if d["class"] == "Person"]
        for p_idx, person in enumerate(persons):
            px1, py1, px2, py2 = person["bbox"]
            v_types = violations_by_person.get(p_idx, [])
            if v_types:
                self._draw_corner_box(frame, px1, py1, px2, py2, BGR_DANGER_CRIMSON, thickness=3)
                short_tags = [SHORT_VIOLATION_TAGS.get(vt, vt) for vt in v_types]
                status_text = f"VIOLATION: {' | '.join(short_tags)}"
                self._draw_label_pill(frame, status_text, px1, py1, BGR_DANGER_CRIMSON, font_scale=0.52)
            else:
                self._draw_corner_box(frame, px1, py1, px2, py2, BGR_SAFE_EMERALD, thickness=2)
                status_text = f"WORKER {person['confidence']:.0%} | SAFE"
                self._draw_label_pill(frame, status_text, px1, py1, BGR_SAFE_EMERALD, font_scale=0.50)

    def _encode_frame(self, frame, quality: int = JPEG_QUALITY) -> str:
        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return base64.b64encode(buffer).decode("utf-8")

    def _process_violation_cooldowns(self, violations: list[dict], frame, camera_id: str = "cam-1") -> list[dict]:
        """Gate alerts behind per-type cooldowns, persist JPEG + SQLite audit records, and build WS payloads."""
        if not violations:
            return []

        now_epoch = time.time()
        now_dt = datetime.now()
        grouped: dict[str, list[dict]] = {}
        for v in violations:
            grouped.setdefault(v["type"], []).append(v)

        triggered: list[dict] = []
        for v_type, items in grouped.items():
            if now_epoch - self.last_alert_time.get(v_type, 0.0) >= self.cooldown_seconds:
                self.last_alert_time[v_type] = now_epoch
                count = len(items)
                peak_conf = round(max(float(item.get("person_confidence", 0.0)) for item in items), 3)

                SCREENSHOTS_DIR.mkdir(exist_ok=True)
                ts_file = now_dt.strftime("%Y%m%d_%H%M%S_%f")
                filename = f"violation_{v_type}_{ts_file}.jpg"
                snapshot_path = SCREENSHOTS_DIR / filename
                cv2.imwrite(str(snapshot_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                normalized_path = str(snapshot_path).replace("\\", "/")

                iso_ts = now_dt.strftime("%Y-%m-%d %H:%M:%S")
                db_id = db.insert_violation(
                    timestamp=iso_ts,
                    camera_id=camera_id,
                    violation_type=v_type,
                    confidence=peak_conf,
                    worker_count=count,
                    snapshot_path=normalized_path,
                )
                analytics = db.get_violation_analytics()
                self.total_violations_logged = analytics["total"]
                self.unacknowledged_violations = analytics["unacknowledged"]

                print(f"[ALERT] #{db_id} {v_type} ({count} worker(s), conf={peak_conf:.2f}) -> {normalized_path}")

                snapshot_b64 = self._encode_frame(frame, quality=82)
                base_label = VIOLATION_LABELS.get(v_type, f"Safety Violation: {v_type}")
                msg = f"{base_label} ({count} workers)" if count > 1 else base_label
                triggered.append({
                    "type": "violation_alert",
                    "id": f"viol-{db_id}",
                    "db_id": db_id,
                    "camera_id": camera_id,
                    "violation_type": v_type,
                    "confidence": peak_conf,
                    "worker_count": count,
                    "count": count,
                    "acknowledged": 0,
                    "severity": "high",
                    "message": msg,
                    "timestamp": now_dt.strftime("%I:%M:%S %p"),
                    "audit_timestamp": iso_ts,
                    "iso_timestamp": now_dt.isoformat(timespec="milliseconds"),
                    "snapshot_path": normalized_path,
                    "snapshot_b64": snapshot_b64,
                    "analytics": analytics,
                })

        return triggered

    def start_recording(self) -> dict:
        if self.is_recording:
            return {
                "type": "recording_status",
                "recording": True,
                "filename": self.recording_filename,
                "message": "Already recording",
            }

        if not self.streaming or self.cam is None or not self.cam.isOpened():
            return {
                "type": "recording_status",
                "recording": False,
                "filename": "",
                "message": "Cannot record, feed is not active.",
            }

        RECORDINGS_DIR.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.recording_filename = f"recording_{ts}.avi"
        filepath = RECORDINGS_DIR / self.recording_filename

        w = int(self.cam.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        self.video_writer = cv2.VideoWriter(str(filepath), fourcc, 30.0, (w, h))

        self.is_recording = True
        self.recording_start_time = datetime.now()
        self.frames_recorded = 0

        print(f"[REC] Started -> {filepath}")
        return {
            "type": "recording_status",
            "recording": True,
            "filename": self.recording_filename,
            "recording_seconds": 0,
            "message": f"Recording started ({self.recording_filename})",
        }

    def stop_recording(self) -> dict:
        if not self.is_recording:
            return {
                "type": "recording_status",
                "recording": False,
                "filename": "",
                "message": "Not recording",
            }

        self.is_recording = False
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None

        duration = (
            (datetime.now() - self.recording_start_time).total_seconds()
            if self.recording_start_time
            else 0
        )
        self.recording_start_time = None
        print(f"[REC] Stopped {self.recording_filename} ({self.frames_recorded} frames, {duration:.1f}s)")

        return {
            "type": "recording_status",
            "recording": False,
            "filename": self.recording_filename,
            "frames": self.frames_recorded,
            "duration": round(duration, 1),
            "recording_seconds": 0,
            "message": f"Saved {self.recording_filename} ({round(duration, 1)}s)",
        }

    def take_snapshot(self) -> dict:
        if self.latest_annotated_frame is None:
            return {"type": "snapshot_saved", "success": False, "message": "No frame available"}

        SCREENSHOTS_DIR.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"snapshot_{ts}.jpg"
        filepath = SCREENSHOTS_DIR / filename

        cv2.imwrite(str(filepath), self.latest_annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"[SNAP] Saved -> {filepath}")

        _, buffer = cv2.imencode(".jpg", self.latest_annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        b64 = base64.b64encode(buffer).decode("utf-8")

        return {
            "type": "snapshot_saved",
            "success": True,
            "filename": filename,
            "data": b64,
            "message": f"Saved {filename}",
        }

    def _current_recording_seconds(self) -> int:
        if not self.is_recording or not self.recording_start_time:
            return 0
        return max(0, int((datetime.now() - self.recording_start_time).total_seconds()))

    async def _broadcast(self, message: str):
        if not self.clients:
            return
        # Snapshot client set before awaiting I/O so concurrent disconnects cannot mutate iteration.
        disconnected = set()
        for client in self.clients.copy():
            try:
                await client.send(message)
            except websockets.exceptions.ConnectionClosed:
                disconnected.add(client)
        self.clients -= disconnected

    async def _send_to(self, websocket, data: dict):
        try:
            await websocket.send(json.dumps(data))
        except websockets.exceptions.ConnectionClosed:
            pass

    async def _send_violations_history(self, websocket, limit: int = 50, filter_type: str = "ALL"):
        records = await asyncio.to_thread(db.get_violations, limit, filter_type)
        analytics = await asyncio.to_thread(db.get_violation_analytics)
        self.total_violations_logged = analytics["total"]
        self.unacknowledged_violations = analytics["unacknowledged"]
        await self._send_to(
            websocket,
            {
                "type": "violations_history",
                "filter_type": (filter_type or "ALL").upper(),
                "records": records,
                "total_count": analytics["total"],
                "unacknowledged_count": analytics["unacknowledged"],
                "analytics": analytics,
            },
        )

    async def handle_client(self, websocket: websockets.ServerConnection):
        self.clients.add(websocket)
        remote = websocket.remote_address
        print(f"[CONN] Client connected: {remote} ({len(self.clients)} active)")

        await self._send_to(
            websocket,
            {
                "type": "feed_status",
                "streaming": self.streaming,
                "is_recording": self.is_recording,
                "recording_seconds": self._current_recording_seconds(),
            },
        )
        await self._send_to(
            websocket,
            {
                "type": "settings_updated",
                "settings": self.get_settings(),
                "initial": True,
            },
        )
        await self._send_to(
            websocket,
            {
                "type": "red_zone_updated",
                "points": self.red_zone_polygon,
                "enable_red_zone": self.enable_red_zone,
                "initial": True,
            },
        )
        await self._send_to(
            websocket,
            {
                "type": "source_status",
                "success": True,
                **self.get_source_state(),
                "initial": True,
            },
        )
        await self._send_violations_history(websocket, limit=50, filter_type="ALL")

        try:
            async for message in websocket:
                try:
                    data = json.loads(message)
                    cmd = data.get("type", "")

                    if cmd == "ping":
                        await self._send_to(
                            websocket,
                            {
                                "type": "pong",
                                "client_ts": data.get("client_ts"),
                                "server_ts": round(time.time() * 1000, 1),
                            },
                        )
                    elif cmd == "start_feed":
                        if self.capture_task is not None and self.capture_task.done():
                            self.capture_task = None
                        if not self.streaming and self.capture_task is None:
                            self.capture_task = asyncio.create_task(self.capture_loop())
                    elif cmd == "stop_feed":
                        if self.streaming or self.capture_task is not None:
                            await self.stop_async()
                            await self._broadcast(
                                json.dumps({
                                    "type": "feed_status",
                                    "streaming": False,
                                    "is_recording": False,
                                    "recording_seconds": 0,
                                    "message": "Video feed stopped",
                                })
                            )
                    elif cmd == "set_source":
                        src_type = str(data.get("source_type", "webcam"))
                        src_path = str(data.get("path", ""))
                        res = await self.switch_source(src_type, src_path)
                        if res["success"]:
                            await self._broadcast(json.dumps(res))
                            if self.capture_task is None:
                                await self._broadcast(
                                    json.dumps({
                                        "type": "feed_status",
                                        "streaming": False,
                                        "is_recording": self.is_recording,
                                        "recording_seconds": self._current_recording_seconds(),
                                    })
                                )
                        else:
                            await self._send_to(websocket, res)
                    elif cmd == "get_demo_videos":
                        await self._send_to(
                            websocket,
                            {
                                "type": "source_status",
                                "success": True,
                                **self.get_source_state(),
                            },
                        )
                    elif cmd == "set_red_zone":
                        pts = self.set_red_zone(data.get("points", []))
                        msg_txt = (
                            f"Red Zone active ({len(pts)} vertices)"
                            if pts
                            else "Red Zone cleared"
                        )
                        await self._broadcast(
                            json.dumps({
                                "type": "red_zone_updated",
                                "points": pts,
                                "enable_red_zone": self.enable_red_zone,
                                "initial": False,
                                "message": msg_txt,
                            })
                        )
                    elif cmd == "start_recording":
                        await self._broadcast(json.dumps(self.start_recording()))
                    elif cmd == "stop_recording":
                        await self._broadcast(json.dumps(self.stop_recording()))
                    elif cmd == "snapshot":
                        await self._send_to(websocket, self.take_snapshot())
                    elif cmd == "get_violations":
                        limit = int(data.get("limit", 50))
                        filter_type = str(data.get("filter_type", "ALL"))
                        await self._send_violations_history(websocket, limit=limit, filter_type=filter_type)
                    elif cmd == "acknowledge_violation":
                        raw_id = data.get("id")
                        if raw_id is not None:
                            viol_id = int(raw_id)
                            updated = await asyncio.to_thread(db.acknowledge_violation, viol_id)
                            analytics = await asyncio.to_thread(db.get_violation_analytics)
                            self.total_violations_logged = analytics["total"]
                            self.unacknowledged_violations = analytics["unacknowledged"]
                            await self._broadcast(
                                json.dumps({
                                    "type": "violation_acknowledged",
                                    "id": viol_id,
                                    "success": updated,
                                    "total_count": analytics["total"],
                                    "unacknowledged_count": analytics["unacknowledged"],
                                    "analytics": analytics,
                                })
                            )
                    elif cmd == "acknowledge_all_violations":
                        updated_count = await asyncio.to_thread(db.acknowledge_all_violations)
                        analytics = await asyncio.to_thread(db.get_violation_analytics)
                        self.total_violations_logged = analytics["total"]
                        self.unacknowledged_violations = analytics["unacknowledged"]
                        print(f"[AUDIT] Bulk acknowledged {updated_count} pending violation(s)")
                        await self._broadcast(
                            json.dumps({
                                "type": "all_violations_acknowledged",
                                "updated_count": updated_count,
                                "total_count": analytics["total"],
                                "unacknowledged_count": analytics["unacknowledged"],
                                "analytics": analytics,
                            })
                        )
                        filter_type = str(data.get("filter_type", "ALL"))
                        limit = int(data.get("limit", 100))
                        await self._send_violations_history(websocket, limit=limit, filter_type=filter_type)
                    elif cmd == "export_csv":
                        export_res = await asyncio.to_thread(db.export_violations_csv)
                        print(f"[CSV] Exported {export_res['row_count']} rows -> {export_res['filepath']}")
                        await self._send_to(
                            websocket,
                            {
                                "type": "csv_exported",
                                "success": True,
                                "filename": export_res["filename"],
                                "filepath": export_res["filepath"],
                                "row_count": export_res["row_count"],
                                "csv_content": export_res["csv_content"],
                            },
                        )
                    elif cmd == "update_settings":
                        updated_cfg = self.update_settings(data)
                        await self._broadcast(
                            json.dumps({
                                "type": "settings_updated",
                                "settings": updated_cfg,
                                "initial": False,
                                "message": "Detection rules applied",
                            })
                        )

                except (json.JSONDecodeError, ValueError, TypeError):
                    pass
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self.clients.discard(websocket)
            print(f"[DISC] Client disconnected: {remote} ({len(self.clients)} active)")

            # Release the capture handle once the last subscriber disconnects.
            if not self.clients and (self.streaming or self.capture_task is not None):
                print("[INFO] Last client disconnected; suspending capture loop.")
                await self.stop_async()

    async def _broadcast_camera_outage(self, reason: str, message: str) -> None:
        await self._broadcast(
            json.dumps({
                "type": "camera_offline",
                "source_type": self.source_type,
                "source_path": self.source_path,
                "camera_index": self.camera_index,
                "reason": reason,
                "message": message,
            })
        )
        await self._broadcast(
            json.dumps({
                "type": "feed_status",
                "streaming": False,
                "is_recording": False,
                "recording_seconds": 0,
                "camera_error": message,
                "message": message,
            })
        )

    async def capture_loop(self):
        current_task = asyncio.current_task()
        try:
            self._init_model()
            self._init_camera()
        except Exception as exc:
            err_msg = f"Capture initialization error: {exc}"
            print(f"[ERROR] {err_msg}", file=sys.stderr)
            await self._broadcast_camera_outage("init_exception", err_msg)
            if self.capture_task is current_task:
                self.capture_task = None
            return

        if self.cam is None or not self.cam.isOpened():
            err_msg = (
                f"Failed to open video file: {self.source_path}"
                if self.source_type == "video"
                else f"Camera #{self.camera_index} offline or unavailable. Switch to Demo Video or retry."
            )
            await self._broadcast_camera_outage("open_failed", err_msg)
            if self.capture_task is current_task:
                self.capture_task = None
            return

        self.streaming = True
        self.session_start = datetime.now()
        await self._broadcast(
            json.dumps({
                "type": "feed_status",
                "streaming": True,
                "is_recording": self.is_recording,
                "recording_seconds": self._current_recording_seconds(),
                "camera_error": None,
                "message": "Video feed started",
            })
        )

        min_interval = 1.0 / MAX_FPS
        fps_smooth = 0.0
        next_frame_time = time.perf_counter()

        cam_label = Path(self.source_path).stem if self.source_type == "video" else "cam-1"
        print(f"[INFO] Stream active on {cam_label} (target {MAX_FPS} FPS)")

        outage_reason = ""
        outage_msg = ""
        try:
            while self.streaming:
                t_start = time.perf_counter()

                if self.cam is None or self.cam.failed or (
                    not self.cam.is_file
                    and self.cam.last_frame_ts > 0.0
                    and (t_start - self.cam.last_frame_ts) > FRAME_DROP_TIMEOUT_SECONDS
                ):
                    outage_reason = "frame_drop"
                    outage_msg = (
                        f"Video stream interrupted ({self.source_path})."
                        if self.source_type == "video"
                        else f"Camera #{self.camera_index} signal lost. Switch to Demo Video or click Start Feed to retry."
                    )
                    print(f"[WARN] {outage_msg}", file=sys.stderr)
                    break

                ret, frame = self.cam.read()
                if not ret or frame is None:
                    await asyncio.sleep(0.005)
                    continue

                results = self.model.predict(
                    source=frame,
                    conf=self.confidence_threshold,
                    iou=IOU_THRESHOLD,
                    verbose=False,
                    device=self.device,
                )
                detections = self._extract_detections(results)
                machinery_boxes = self._detect_machinery(frame)

                ppe_violations = evaluate_ppe_compliance(
                    detections,
                    require_helmet=self.require_helmet,
                    require_vest=self.require_vest,
                    require_goggles=self.require_goggles,
                    require_gloves=self.require_gloves,
                    require_boots=self.require_boots,
                )
                red_zone_violations = evaluate_red_zone_and_machinery(
                    detections=detections,
                    frame_width=frame.shape[1],
                    frame_height=frame.shape[0],
                    red_zone_polygon=self.red_zone_polygon,
                    enable_red_zone=self.enable_red_zone,
                    machinery_boxes=machinery_boxes,
                    enable_machinery_proxy=self.enable_machinery_proxy,
                    machinery_proximity_px=self.machinery_proximity_px,
                )
                frame_violations = ppe_violations + red_zone_violations

                # Apply Saudi PDPL face blur after inference/compliance and before overlay rendering.
                self._apply_privacy_blur(frame, detections)
                self._draw_red_zone_overlay(frame)
                self._render_scene_overlays(frame, detections, machinery_boxes, frame_violations)

                self.latest_annotated_frame = frame.copy()
                triggered_violations = self._process_violation_cooldowns(
                    frame_violations,
                    self.latest_annotated_frame,
                    camera_id=cam_label,
                )

                if self.is_recording and self.video_writer:
                    self.video_writer.write(frame)
                    self.frames_recorded += 1

                self.total_detections += len(detections) + len(machinery_boxes)

                worker_count = sum(1 for d in detections if d["class"] == "Person")
                violating_workers = len({v["person_index"] for v in frame_violations})
                compliant_workers = max(0, worker_count - violating_workers)
                compliance_rate = (
                    round((compliant_workers / worker_count) * 100.0, 1)
                    if worker_count > 0
                    else 100.0
                )

                for alert_event in triggered_violations:
                    await self._broadcast(json.dumps(alert_event))

                frame_b64 = self._encode_frame(frame)
                await self._broadcast(json.dumps({
                    "type": "frame",
                    "camera_id": "cam-1",
                    "source_type": self.source_type,
                    "source_path": self.source_path,
                    "data": frame_b64,
                    "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                    "detections": detections,
                    "machinery_count": len(machinery_boxes),
                    "violations": triggered_violations,
                    "active_violation_count": len(frame_violations),
                    "worker_count": worker_count,
                    "compliant_worker_count": compliant_workers,
                    "violating_worker_count": violating_workers,
                    "compliance_rate": compliance_rate,
                    "total_violations_logged": self.total_violations_logged,
                    "unacknowledged_violations": self.unacknowledged_violations,
                    "fps": round(fps_smooth, 1),
                    "detection_count": len(detections),
                    "total_detections": self.total_detections,
                    "is_recording": self.is_recording,
                    "recording_seconds": self._current_recording_seconds(),
                    "uptime_seconds": round((datetime.now() - self.session_start).total_seconds()),
                }))

                # Hybrid sleep + spin-wait compensates for ~15.6ms Windows timer granularity before yielding to asyncio.
                next_frame_time += min_interval
                delay = next_frame_time - time.perf_counter()
                if delay > 0.012:
                    time.sleep(delay - 0.003)
                while time.perf_counter() < next_frame_time:
                    pass
                await asyncio.sleep(0)

                dt = time.perf_counter() - t_start
                fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / max(dt, 1e-6))
                self.fps = fps_smooth

        except asyncio.CancelledError:
            print("[INFO] Capture loop cancelled.")
        except Exception as exc:
            outage_reason = "runtime_error"
            outage_msg = f"Capture stream error: {exc}"
            print(f"[ERROR] {outage_msg}", file=sys.stderr)
        finally:
            if self.is_recording:
                self.stop_recording()
            if self.cam:
                self.cam.release()
                self.cam = None
            self.streaming = False
            self.latest_annotated_frame = None
            if self.capture_task is current_task:
                self.capture_task = None
            print("[INFO] Capture source released.")
            if outage_msg:
                await self._broadcast_camera_outage(outage_reason or "camera_offline", outage_msg)

    async def stop_async(self):
        self.streaming = False
        if self.capture_task is not None:
            task = self.capture_task
            self.capture_task = None
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        if self.cam is not None:
            self.cam.release()
            self.cam = None

    def stop(self):
        self.streaming = False
        if self.capture_task:
            self.capture_task.cancel()
            self.capture_task = None


async def main(port: int, camera: int, model: str):
    db.init_db()
    DEMO_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    streamer = VideoStreamer(camera_index=camera, model_name=model)

    async with serve(
        streamer.handle_client,
        "0.0.0.0",
        port,
        ping_interval=20,
        ping_timeout=20,
        max_size=15 * 1024 * 1024,
    ):
        print(f"[INFO] SQLite audit database ready ({db.DB_PATH})")
        print(f"[INFO] WebSocket server listening on ws://0.0.0.0:{port}")
        print(f"[INFO] Local endpoint: ws://localhost:{port} (Ctrl+C to exit)\n")

        try:
            await asyncio.Future()
        except KeyboardInterrupt:
            streamer.stop()

    print("[INFO] Server shut down.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SiteSafe AI WebSocket Video Server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"WebSocket port (default: {DEFAULT_PORT})")
    parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA, help=f"Camera index (default: {DEFAULT_CAMERA})")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help=f"YOLO model file (default: {DEFAULT_MODEL})")
    args = parser.parse_args()

    try:
        asyncio.run(main(port=args.port, camera=args.camera, model=args.model))
    except KeyboardInterrupt:
        print("\n[INFO] Stopped.")
