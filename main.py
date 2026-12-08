from __future__ import annotations

import base64
from datetime import datetime, timezone
from difflib import SequenceMatcher
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from supabase import Client, create_client

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).with_name(".env"))
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Configuration & Clients
# ---------------------------------------------------------------------------
SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()
MARKER_SIZE_MM = float(os.getenv("ARUCO_MARKER_SIZE_MM", "20.0"))
ALLOWED_ORIGINS_RAW = os.getenv(
    "ALLOWED_ORIGINS",
    "https://woundwise-five.vercel.app,http://127.0.0.1:8001,http://localhost:8001,http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
)
ALLOWED_ORIGINS = [
    origin.strip() for origin in ALLOWED_ORIGINS_RAW.split(",") if origin.strip()
]

supabase: Client | None = (
    create_client(SUPABASE_URL, SUPABASE_KEY)
    if SUPABASE_URL and SUPABASE_KEY
    else None
)

app = FastAPI(title="WoundWise Vision AI Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Normalization & Time-Delta Helpers
# ---------------------------------------------------------------------------
def _norm_part(val: Any) -> str:
    """Normalize patient name or wound location for case/whitespace-insensitive matching."""
    return " ".join(str(val or "").strip().casefold().split())


def _clean_display_text(val: Any, fallback: str = "") -> str:
    cleaned = " ".join(str(val or "").strip().split())
    return cleaned if cleaned else fallback


def _parse_iso_dt(val: Any) -> datetime | None:
    if not val:
        return None
    if isinstance(val, datetime):
        dt = val
    else:
        raw = str(val).strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _elapsed_seconds(current_scan: dict[str, Any], prev_scan: dict[str, Any]) -> int | None:
    curr_dt = _parse_iso_dt(current_scan.get("created_at"))
    prev_dt = _parse_iso_dt(prev_scan.get("created_at"))
    if not curr_dt or not prev_dt:
        return None
    return max(0, int((curr_dt - prev_dt).total_seconds()))


def _format_elapsed(current_scan: dict[str, Any], prev_scan: dict[str, Any]) -> str | None:
    delta_seconds = _elapsed_seconds(current_scan, prev_scan)
    if delta_seconds is None:
        return None
    minutes = delta_seconds // 60
    if minutes < 60:
        return f"+{minutes}m"
    hours = minutes // 60
    if hours < 48:
        rem_mins = minutes % 60
        return f"+{hours}h {rem_mins}m" if rem_mins else f"+{hours}h"
    days = hours // 24
    rem_hours = hours % 24
    return f"+{days}d {rem_hours}h" if rem_hours else f"+{days}d"


# ---------------------------------------------------------------------------
# Image Decoding & OpenCV ArUco Scale + Segmentation + Dimensions + Overlay
# ---------------------------------------------------------------------------
def _decode_bgr(image_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    if len(img.shape) == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _uncalibrated_scale(warnings: list[str] | None = None) -> dict[str, Any]:
    return {
        "calibrated": False,
        "px_per_mm": None,
        "marker_id": None,
        "marker_count": 0,
        "quality": "none",
        "sharpness": None,
        "warnings": warnings or [],
        "label": "No reference marker detected (scale uncalibrated)",
    }


def _detect_aruco_markers(gray: np.ndarray) -> tuple[list[np.ndarray], np.ndarray | None]:
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

    if hasattr(aruco, "DetectorParameters"):
        params = aruco.DetectorParameters()
        detector = (
            aruco.ArucoDetector(dictionary, params)
            if hasattr(aruco, "ArucoDetector")
            else None
        )
        corners, ids, _ = (
            detector.detectMarkers(gray)
            if detector is not None
            else aruco.detectMarkers(gray, dictionary, parameters=params)
        )
    else:
        params = aruco.DetectorParameters_create()
        corners, ids, _ = aruco.detectMarkers(gray, dictionary, parameters=params)

    corner_list = [np.asarray(c, dtype=np.float32) for c in (corners or [])]
    id_arr = np.asarray(ids).reshape(-1) if ids is not None else None
    return corner_list, id_arr


def measure_scale(
    image_bytes: bytes, marker_size_mm: float = MARKER_SIZE_MM
) -> tuple[dict[str, Any], list[np.ndarray]]:
    img = _decode_bgr(image_bytes)
    if img is None:
        raise ValueError("Uploaded file could not be decoded as an image.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian_var = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)

    warnings: list[str] = []
    if laplacian_var < 35.0:
        warnings.append(f"Image appears soft/blurry (sharpness {laplacian_var}).")

    corner_list, id_arr = _detect_aruco_markers(gray)
    if id_arr is None or len(corner_list) == 0:
        return _uncalibrated_scale(warnings), []

    per_marker_scales: list[float] = []
    max_tilt_ratio = 0.0
    min_edge_px = float("inf")
    valid_corners: list[np.ndarray] = []
    marker_ids: list[int] = []

    for idx, c in enumerate(corner_list):
        pts = c.reshape(-1, 2)
        if pts.shape[0] < 4:
            continue
        e0 = float(np.linalg.norm(pts[0] - pts[1]))
        e1 = float(np.linalg.norm(pts[1] - pts[2]))
        e2 = float(np.linalg.norm(pts[2] - pts[3]))
        e3 = float(np.linalg.norm(pts[3] - pts[0]))
        edges = [e0, e1, e2, e3]
        mean_px = sum(edges) / 4.0
        if mean_px <= 0 or marker_size_mm <= 0:
            continue

        min_edge_px = min(min_edge_px, min(edges))
        opp1 = max(e0, e2) / max(min(e0, e2), 1e-6)
        opp2 = max(e1, e3) / max(min(e1, e3), 1e-6)
        max_tilt_ratio = max(max_tilt_ratio, opp1, opp2)

        per_marker_scales.append(mean_px / marker_size_mm)
        valid_corners.append(c)
        if idx < len(id_arr):
            marker_ids.append(int(id_arr[idx]))

    if not per_marker_scales:
        return _uncalibrated_scale(warnings), []

    avg_px_per_mm = round(float(np.mean(per_marker_scales)), 4)
    primary_id = marker_ids[0] if marker_ids else 0

    if min_edge_px < 36.0:
        warnings.append("ArUco marker is small in frame; scale precision may be limited.")
    if max_tilt_ratio > 1.28:
        warnings.append(
            f"Camera angle tilt detected ({max_tilt_ratio:.2f}x edge skew); keep camera parallel to wound."
        )

    if max_tilt_ratio > 1.40 or min_edge_px < 28.0 or laplacian_var < 25.0:
        quality = "low"
    elif max_tilt_ratio > 1.20 or min_edge_px < 48.0 or laplacian_var < 60.0:
        quality = "medium"
    else:
        quality = "high"

    id_summary = (
        f"IDs {', '.join(str(i) for i in marker_ids)}"
        if len(marker_ids) > 1
        else f"ID {primary_id}"
    )

    return (
        {
            "calibrated": True,
            "px_per_mm": avg_px_per_mm,
            "marker_id": primary_id,
            "marker_ids": marker_ids,
            "marker_count": len(valid_corners),
            "quality": quality,
            "sharpness": laplacian_var,
            "warnings": warnings,
            "label": f"ArUco {id_summary} ({avg_px_per_mm:.2f} px/mm • {quality})",
        },
        valid_corners,
    )


def segment_wound_region(
    img: np.ndarray,
    marker_corners_list: list[np.ndarray] | None = None,
) -> tuple[np.ndarray | None, float]:
    """Segment largest non-marker wound-like contour and return (contour, area_px)."""
    h, w = img.shape[:2]
    marker_mask = np.zeros((h, w), dtype=np.uint8)

    for corners in marker_corners_list or []:
        pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
        if pts.shape[0] >= 3:
            hull = cv2.convexHull(pts.astype(np.int32))
            if hull is not None and len(hull) >= 3:
                cv2.fillConvexPoly(marker_mask, hull, 255)

    if np.any(marker_mask > 0):
        marker_mask = cv2.dilate(marker_mask, np.ones((7, 7), np.uint8), iterations=1)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, np.array([0, 35, 40]), np.array([18, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([158, 35, 40]), np.array([180, 255, 255]))
    tissue_mask = cv2.bitwise_or(red1, red2)
    tissue_mask[marker_mask > 0] = 0

    kernel = np.ones((3, 3), np.uint8)
    tissue_mask = cv2.morphologyEx(tissue_mask, cv2.MORPH_OPEN, kernel)
    tissue_mask = cv2.morphologyEx(tissue_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        tissue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None, 0.0

    best_contour = max(contours, key=cv2.contourArea)
    largest_area_px = float(cv2.contourArea(best_contour))
    if largest_area_px < 25.0:
        return None, 0.0

    return best_contour, largest_area_px


def estimate_dimensions_mm(
    contour: np.ndarray | None,
    px_per_mm: float | None,
) -> dict[str, float] | None:
    """Compute major (length) and minor (width) axis estimates in mm from min-area rect."""
    if contour is None or not px_per_mm or px_per_mm <= 0:
        return None
    rect = cv2.minAreaRect(contour)
    (_, _), (rw, rh), _ = rect
    major_px = max(float(rw), float(rh))
    minor_px = min(float(rw), float(rh))
    if major_px <= 0 or minor_px <= 0:
        return None
    return {
        "length_mm": round(major_px / float(px_per_mm), 1),
        "width_mm": round(minor_px / float(px_per_mm), 1),
    }


def estimate_tissue_breakdown(
    img: np.ndarray,
    contour: np.ndarray | None,
) -> dict[str, Any] | None:
    """Rough color-based heuristic breakdown inside segmented wound region."""
    if contour is None:
        return None

    h, w = img.shape[:2]
    region_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(region_mask, [contour], -1, 255, thickness=-1)
    total_px = int(np.count_nonzero(region_mask))
    if total_px < 25:
        return None

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, np.array([0, 35, 40]), np.array([18, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([158, 35, 40]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_and(cv2.bitwise_or(red1, red2), region_mask)

    yellow_mask = cv2.bitwise_and(
        cv2.inRange(hsv, np.array([19, 45, 70]), np.array([36, 255, 255])),
        region_mask,
    )
    dark_mask = cv2.bitwise_and(
        cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 65])),
        region_mask,
    )

    red_pct = round((float(np.count_nonzero(red_mask)) / total_px) * 100.0, 1)
    yellow_pct = round((float(np.count_nonzero(yellow_mask)) / total_px) * 100.0, 1)
    dark_pct = round((float(np.count_nonzero(dark_mask)) / total_px) * 100.0, 1)
    other_pct = round(max(0.0, 100.0 - (red_pct + yellow_pct + dark_pct)), 1)

    return {
        "granulation_red_pct": red_pct,
        "slough_yellow_pct": yellow_pct,
        "eschar_dark_pct": dark_pct,
        "other_pct": other_pct,
        "note": "Approximate HSV color estimate inside segmented region; not a clinical pathology diagnosis.",
    }


def analyze_wound_vision(
    image_bytes: bytes,
    px_per_mm: float | None,
    marker_corners_list: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    img = _decode_bgr(image_bytes)
    if img is None:
        return {
            "area_mm2": None,
            "dimensions_mm": None,
            "tissue_breakdown": None,
        }

    contour, largest_area_px = segment_wound_region(img, marker_corners_list)
    if contour is None or largest_area_px < 25.0:
        return {
            "area_mm2": None,
            "dimensions_mm": None,
            "tissue_breakdown": None,
        }

    area_mm2 = (
        round(largest_area_px / (float(px_per_mm) ** 2), 1)
        if px_per_mm and px_per_mm > 0
        else None
    )
    dimensions_mm = estimate_dimensions_mm(contour, px_per_mm)
    tissue_breakdown = estimate_tissue_breakdown(img, contour)

    return {
        "area_mm2": area_mm2,
        "dimensions_mm": dimensions_mm,
        "tissue_breakdown": tissue_breakdown,
    }


def build_annotated_overlay_b64(
    image_bytes: bytes,
    scale_info: dict[str, Any],
    marker_corners_list: list[np.ndarray] | None = None,
    area_mm2: float | None = None,
    dimensions_mm: dict[str, float] | None = None,
) -> str | None:
    """Return a JPEG base64 string with ArUco boxes, min-area box, and wound contour drawn."""
    img = _decode_bgr(image_bytes)
    if img is None:
        return None

    canvas = img.copy()
    h, w = canvas.shape[:2]

    max_dim = 1100
    scale_factor = 1.0
    if max(h, w) > max_dim:
        scale_factor = max_dim / float(max(h, w))
        canvas = cv2.resize(
            canvas,
            (max(1, int(w * scale_factor)), max(1, int(h * scale_factor))),
            interpolation=cv2.INTER_AREA,
        )

    scaled_corners = [
        (np.asarray(c, dtype=np.float32) * scale_factor)
        for c in (marker_corners_list or [])
    ]

    for idx, c in enumerate(scaled_corners):
        pts = c.reshape(-1, 2).astype(np.int32)
        if pts.shape[0] >= 4:
            cv2.polylines(canvas, [pts], isClosed=True, color=(235, 180, 20), thickness=2)
            x0, y0 = int(pts[0][0]), int(pts[0][1])
            cv2.putText(
                canvas,
                f"ArUco #{idx + 1}",
                (max(6, x0), max(18, y0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 180, 20),
                2,
                cv2.LINE_AA,
            )

    contour, area_px = segment_wound_region(canvas, scaled_corners)
    if contour is not None and area_px >= 25.0:
        overlay = canvas.copy()
        cv2.drawContours(overlay, [contour], -1, (60, 70, 235), thickness=-1)
        cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0, canvas)
        cv2.drawContours(canvas, [contour], -1, (50, 60, 240), thickness=2)

        rect = cv2.minAreaRect(contour)
        box_pts = np.int32(cv2.boxPoints(rect))
        cv2.polylines(canvas, [box_pts], isClosed=True, color=(20, 165, 145), thickness=1)

        x, y, _, _ = cv2.boundingRect(contour)
        dim_part = ""
        if isinstance(dimensions_mm, dict):
            l_val = dimensions_mm.get("length_mm")
            w_val = dimensions_mm.get("width_mm")
            if isinstance(l_val, (int, float)) and isinstance(w_val, (int, float)):
                dim_part = f" ({l_val:.1f}x{w_val:.1f}mm)"

        area_tag = (
            f"Wound ~{area_mm2:.1f} mm2{dim_part}"
            if isinstance(area_mm2, (int, float))
            else "Wound region"
        )
        cv2.putText(
            canvas,
            area_tag,
            (max(6, x), max(18, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (50, 60, 240),
            2,
            cv2.LINE_AA,
        )

    banner_text = scale_info.get("label") or "Uncalibrated"
    cv2.rectangle(canvas, (8, 8), (min(canvas.shape[1] - 8, 520), 34), (12, 59, 66), -1)
    cv2.putText(
        canvas,
        banner_text[:64],
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 250, 250),
        1,
        cv2.LINE_AA,
    )

    ok, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    if not ok:
        return None
    return base64.b64encode(encoded.tobytes()).decode("ascii")


# ---------------------------------------------------------------------------
# Longitudinal Trajectory, Healing Velocity & Clinical Decision Support
# ---------------------------------------------------------------------------
def _compute_trajectory_metrics(
    current: dict[str, Any], prev: dict[str, Any] | None
) -> dict[str, Any]:
    if not prev:
        return {
            "has_prior": False,
            "prev_id": None,
            "elapsed_label": None,
            "elapsed_days": None,
            "area_delta_mm2": None,
            "area_delta_pct": None,
            "healing_velocity_mm2_per_day": None,
            "pain_delta": None,
            "status": "baseline",
            "status_label": "Baseline Scan",
            "flags": [],
            "summary": "Baseline scan (no prior scan for this patient & location).",
        }

    parts: list[str] = [f"vs #{prev.get('id')}"]
    elapsed_sec = _elapsed_seconds(current, prev)
    elapsed_label = _format_elapsed(current, prev)
    if elapsed_label:
        parts.append(elapsed_label)

    elapsed_days: float | None = (
        round(elapsed_sec / 86400.0, 4)
        if elapsed_sec is not None and elapsed_sec > 0
        else None
    )

    curr_pain = current.get("pain_score")
    prev_pain = prev.get("pain_score")
    pain_delta: int | None = None
    if isinstance(curr_pain, (int, float)) and isinstance(prev_pain, (int, float)):
        pain_delta = int(curr_pain) - int(prev_pain)
        sign = "+" if pain_delta > 0 else ""
        parts.append(f"pain {sign}{pain_delta}")

    curr_area = current.get("area_mm2")
    prev_area = prev.get("area_mm2")
    area_delta_mm2: float | None = None
    area_delta_pct: float | None = None
    velocity_mm2_per_day: float | None = None

    if isinstance(curr_area, (int, float)) and isinstance(prev_area, (int, float)):
        area_delta_mm2 = round(float(curr_area) - float(prev_area), 2)
        if float(prev_area) > 0:
            area_delta_pct = round((area_delta_mm2 / float(prev_area)) * 100.0, 1)
            a_sign = "+" if area_delta_pct > 0 else ""
            parts.append(f"area {a_sign}{area_delta_pct:.1f}% ({area_delta_mm2:+.1f} mm²)")

        if elapsed_days is not None and elapsed_days >= (1.0 / 24.0):
            velocity_mm2_per_day = round(-area_delta_mm2 / elapsed_days, 2)
            v_sign = "+" if velocity_mm2_per_day > 0 else ""
            parts.append(f"velocity {v_sign}{velocity_mm2_per_day:.2f} mm²/d")

    curr_risk = str(current.get("risk_level") or "").upper()
    prev_risk = str(prev.get("risk_level") or "").upper()
    if curr_risk and prev_risk:
        if curr_risk == prev_risk:
            parts.append(f"risk unchanged ({curr_risk})")
        else:
            parts.append(f"risk {prev_risk} -> {curr_risk}")

    flags: list[str] = []
    if area_delta_pct is not None:
        if area_delta_pct >= 10.0:
            flags.append(f"Wound area expanded by {area_delta_pct:+.1f}% vs prior scan.")
        elif abs(area_delta_pct) < 3.0 and (elapsed_days or 0) >= 1.0:
            flags.append("Minimal area change (<3%) over >=24h suggests stalled healing.")
        elif area_delta_pct <= -5.0:
            flags.append(f"Wound area reduced by {abs(area_delta_pct):.1f}% (positive healing trend).")

    if pain_delta is not None:
        if pain_delta >= 2:
            flags.append(f"Pain score increased by +{pain_delta} points.")
        elif pain_delta <= -2:
            flags.append(f"Pain score improved by {pain_delta} points.")

    if area_delta_pct is not None and area_delta_pct >= 10.0:
        status = "expanding"
        status_label = "Area Expanding"
    elif pain_delta is not None and pain_delta >= 2:
        status = "worsening"
        status_label = "Pain Escalating"
    elif area_delta_pct is not None and abs(area_delta_pct) < 3.0 and (elapsed_days or 0) >= 1.0:
        status = "stalled"
        status_label = "Stalled Healing"
    elif area_delta_pct is not None and area_delta_pct <= -5.0 and (pain_delta is None or pain_delta <= 0):
        status = "healing"
        status_label = "Healing Progress"
    else:
        status = "monitoring"
        status_label = "Active Monitoring"

    return {
        "has_prior": True,
        "prev_id": prev.get("id"),
        "elapsed_label": elapsed_label,
        "elapsed_days": elapsed_days,
        "area_delta_mm2": area_delta_mm2,
        "area_delta_pct": area_delta_pct,
        "healing_velocity_mm2_per_day": velocity_mm2_per_day,
        "pain_delta": pain_delta,
        "status": status,
        "status_label": status_label,
        "flags": flags,
        "summary": " • ".join(parts),
    }


def _find_prior_scan(
    p_key: str,
    l_key: str,
    last_by_patient_loc: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any] | None:
    if not (p_key or l_key):
        return None

    exact = last_by_patient_loc.get((p_key, l_key))
    if exact is not None:
        return exact

    if l_key and len(p_key) >= 4:
        best_score = 0.0
        best_scan: dict[str, Any] | None = None
        for (cand_p, cand_l), cand_scan in last_by_patient_loc.items():
            if cand_l != l_key or len(cand_p) < 4:
                continue
            if cand_p.split(" ", 1)[0] != p_key.split(" ", 1)[0]:
                continue
            ratio = SequenceMatcher(None, p_key, cand_p).ratio()
            if ratio >= 0.84 and ratio > best_score:
                best_score = ratio
                best_scan = cand_scan
        if best_scan is not None:
            return best_scan

    return None


def _attach_trends(scans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(
        enumerate(scans),
        key=lambda item: (
            item[1].get("id") if isinstance(item[1].get("id"), int) else 0,
            str(item[1].get("created_at") or ""),
        ),
    )

    last_by_patient_loc: dict[tuple[str, str], dict[str, Any]] = {}
    enriched_by_idx: list[tuple[int, dict[str, Any]]] = []

    for orig_idx, scan in ordered:
        p_key = _norm_part(scan.get("patient_name"))
        l_key = _norm_part(scan.get("wound_location"))
        pair = (p_key, l_key)

        prev = _find_prior_scan(p_key, l_key, last_by_patient_loc)
        traj = _compute_trajectory_metrics(scan, prev)

        scan_with_trend = dict(scan)
        scan_with_trend["trend"] = traj["summary"]
        scan_with_trend["trajectory"] = traj

        if p_key or l_key:
            last_by_patient_loc[pair] = scan_with_trend

        enriched_by_idx.append((orig_idx, scan_with_trend))

    enriched_by_idx.sort(key=lambda item: item[0])
    return [item[1] for item in enriched_by_idx]


def build_local_report(
    patient_name: str,
    age: int,
    wound_location: str,
    pain_score: int,
    conditions_text: str,
    scale_info: dict[str, Any],
    area_mm2: float | None = None,
    dimensions_mm: dict[str, float] | None = None,
    tissue_breakdown: dict[str, Any] | None = None,
    trajectory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cond_lower = conditions_text.casefold()
    high_risk_keywords = (
        "diabetes",
        "diabetic",
        "malaria",
        "filariasis",
        "immunocompromised",
        "immunosuppressed",
        "peripheral artery",
        "pad",
        "sepsis",
        "cellulitis",
        "chemotherapy",
        "steroid",
    )
    has_high_risk_condition = any(kw in cond_lower for kw in high_risk_keywords)
    traj = trajectory or {}
    traj_status = str(traj.get("status") or "baseline")

    score = 0
    if pain_score >= 7:
        score += 3
    elif pain_score >= 4:
        score += 2
    elif pain_score >= 1:
        score += 1

    if age >= 65:
        score += 2
    elif age >= 50:
        score += 1

    if has_high_risk_condition:
        score += 2

    if traj_status in ("expanding", "worsening"):
        score += 2
    elif traj_status == "stalled":
        score += 1

    if score >= 4 or pain_score >= 8 or (
        traj_status in ("expanding", "worsening") and has_high_risk_condition
    ):
        risk_level = "HIGH"
    elif score >= 2:
        risk_level = "MODERATE"
    else:
        risk_level = "LOW"

    urgent_review = (
        risk_level == "HIGH"
        or pain_score >= 8
        or traj_status in ("expanding", "worsening")
    )

    cond_display = conditions_text.strip() or "No conditions"
    calibration_summary = scale_info["label"]

    dim_note = ""
    if isinstance(dimensions_mm, dict):
        l_val = dimensions_mm.get("length_mm")
        w_val = dimensions_mm.get("width_mm")
        if isinstance(l_val, (int, float)) and isinstance(w_val, (int, float)):
            dim_note = f" ~{l_val:.1f} x {w_val:.1f} mm."

    area_note = (
        f" Rough est. area: ~{area_mm2:.1f} mm² ({area_mm2 / 100.0:.2f} cm²).{dim_note}"
        if isinstance(area_mm2, (int, float))
        else ""
    )

    tissue_note = ""
    if isinstance(tissue_breakdown, dict):
        tissue_note = (
            f" Color mix (est.): red/granulation {tissue_breakdown.get('granulation_red_pct', 0)}%, "
            f"yellow/slough {tissue_breakdown.get('slough_yellow_pct', 0)}%, "
            f"dark/eschar {tissue_breakdown.get('eschar_dark_pct', 0)}%."
        )

    warn_list = scale_info.get("warnings") or []
    warn_note = f" Capture note: {' '.join(warn_list)}" if warn_list else ""
    traj_note = (
        f" Trajectory: {traj.get('status_label')} ({traj.get('summary')})."
        if traj.get("has_prior")
        else ""
    )

    summary = (
        f"Local rule-based assessment for {patient_name} (age {age}, location: {wound_location}, "
        f"pain {pain_score}/10, conditions: {cond_display}). Calibration: {calibration_summary}."
        f"{area_note}{tissue_note}{traj_note}{warn_note}"
    )

    doctor_advice = [
        f"Perform an in-person clinical exam of the {wound_location} to evaluate wound bed tissue, edges, periwound skin, warmth, and exudate.",
        f"Review reported history ({cond_display}) and baseline pain ({pain_score}/10) to guide dressing selection and follow-up timing.",
    ]
    if isinstance(dimensions_mm, dict) and isinstance(area_mm2, (int, float)):
        doctor_advice.append(
            f"Measured region ~{area_mm2:.1f} mm² ({dimensions_mm.get('length_mm', 0):.1f} x {dimensions_mm.get('width_mm', 0):.1f} mm); verify boundaries clinically."
        )
    if traj.get("has_prior"):
        doctor_advice.append(
            f"Trajectory check ({traj.get('status_label')}): {traj.get('summary')}."
        )
    if not scale_info.get("calibrated"):
        doctor_advice.append(
            "Consider repeating capture with a visible reference marker so linear dimensions can be calibrated accurately."
        )
    else:
        doctor_advice.append(
            f"Use calibrated scale ({calibration_summary}) to track wound dimensions consistently across visits."
        )
    for w in warn_list:
        doctor_advice.append(f"Capture check: {w}")

    caregiver_advice = [
        "Keep the dressing clean and dry and follow prescribed wound-care intervals.",
        "Log any changes in wound size, drainage, odor, redness, or pain score between check-ins.",
        "Seek prompt medical evaluation if spreading redness, worsening pain, fever, warmth, pus, or foul odor develops.",
    ]
    if traj_status in ("expanding", "worsening", "stalled"):
        caregiver_advice.insert(
            0,
            f"Priority check-in: prior scan comparison indicates '{traj.get('status_label')}'; share updated photos and symptoms with the clinician promptly.",
        )

    return {
        "risk_level": risk_level,
        "urgent_review": urgent_review,
        "summary": summary,
        "doctor_advice": doctor_advice,
        "caregiver_advice": caregiver_advice,
    }


def _fetch_recent_scans(limit: int = 100) -> list[dict[str, Any]]:
    if supabase is None:
        return []
    response = (
        supabase.table("scans")
        .select("*")
        .order("id", desc=True)
        .limit(limit)
        .execute()
    )
    return getattr(response, "data", None) or []


def _insert_scan_with_fallback(record: dict[str, Any]) -> dict[str, Any]:
    """Insert into Supabase; if optional area_mm2 column isn't in schema yet, retry without it."""
    assert supabase is not None
    try:
        resp = supabase.table("scans").insert(record).execute()
        rows = getattr(resp, "data", None) or []
        return rows[0] if rows else dict(record)
    except Exception as exc:
        msg = str(exc)
        if "area_mm2" in msg and ("PGRST204" in msg or "column" in msg.casefold()):
            fallback_record = {k: v for k, v in record.items() if k != "area_mm2"}
            resp = supabase.table("scans").insert(fallback_record).execute()
            rows = getattr(resp, "data", None) or []
            merged = dict(rows[0]) if rows else dict(fallback_record)
            if "area_mm2" in record:
                merged["area_mm2"] = record["area_mm2"]
            return merged
        raise


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "supabase_configured": supabase is not None,
        "marker_size_mm": MARKER_SIZE_MM,
    }


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    index_path = Path(__file__).with_name("index.html")
    if index_path.exists():
        return HTMLResponse(index_path.read_text(encoding="utf-8"))
    return HTMLResponse(
        "<h3>WoundWise Vision AI Service</h3><p>Use /health, /analyze, and /history.</p>"
    )


@app.post("/analyze")
async def analyze_wound(
    patient_name: str = Form(...),
    age: str | None = Form(None),
    wound_location: str = Form(...),
    pain_score: str | None = Form(None),
    conditions: str = Form(""),
    medical_conditions: str = Form(""),
    notes: str = Form(""),
    file: UploadFile | None = File(None),
    image: UploadFile | None = File(None),
) -> JSONResponse:
    clean_patient = _clean_display_text(patient_name)
    clean_location = _clean_display_text(wound_location)
    raw_conditions = conditions.strip() or medical_conditions.strip() or notes.strip()
    clean_conditions = _clean_display_text(raw_conditions, fallback="No conditions")

    try:
        clean_age = int(str(age).strip()) if age is not None and str(age).strip() != "" else 0
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Age must be a valid whole number.") from exc

    try:
        clean_pain = (
            int(str(pain_score).strip())
            if pain_score is not None and str(pain_score).strip() != ""
            else 0
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Pain score must be a valid whole number.") from exc

    if not clean_patient or not clean_location:
        raise HTTPException(status_code=400, detail="Patient name and wound location are required.")
    if clean_pain < 0 or clean_pain > 10:
        raise HTTPException(status_code=400, detail="Pain score must be between 0 and 10.")

    upload = file or image
    if upload is None:
        raise HTTPException(
            status_code=400,
            detail="No image file received in form data (expected 'file' or 'image').",
        )

    image_bytes = await upload.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    try:
        scale_info, marker_corners_list = measure_scale(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        print(f"Scale calibration fallback triggered: {exc}")
        scale_info, marker_corners_list = _uncalibrated_scale(), []

    try:
        vision_metrics = analyze_wound_vision(
            image_bytes=image_bytes,
            px_per_mm=scale_info.get("px_per_mm"),
            marker_corners_list=marker_corners_list,
        )
    except Exception as exc:
        print(f"Vision analysis fallback triggered: {exc}")
        vision_metrics = {
            "area_mm2": None,
            "dimensions_mm": None,
            "tissue_breakdown": None,
        }

    area_mm2 = vision_metrics.get("area_mm2")
    dimensions_mm = vision_metrics.get("dimensions_mm")
    tissue_breakdown = vision_metrics.get("tissue_breakdown")

    try:
        annotated_b64 = build_annotated_overlay_b64(
            image_bytes=image_bytes,
            scale_info=scale_info,
            marker_corners_list=marker_corners_list,
            area_mm2=area_mm2,
            dimensions_mm=dimensions_mm,
        )
    except Exception as exc:
        print(f"Annotated overlay fallback triggered: {exc}")
        annotated_b64 = None

    now_iso = datetime.now(timezone.utc).isoformat()
    provisional_scan: dict[str, Any] = {
        "patient_name": clean_patient,
        "age": clean_age,
        "wound_location": clean_location,
        "pain_score": clean_pain,
        "conditions": clean_conditions,
        "scale_label": scale_info["label"],
        "px_per_mm": scale_info["px_per_mm"],
        "area_mm2": area_mm2,
        "dimensions_mm": dimensions_mm,
        "tissue_breakdown": tissue_breakdown,
        "created_at": now_iso,
    }
    prior_scans = _fetch_recent_scans(limit=100)
    prev_map: dict[tuple[str, str], dict[str, Any]] = {}
    for s in sorted(
        prior_scans,
        key=lambda item: (
            item.get("id") if isinstance(item.get("id"), int) else 0,
            str(item.get("created_at") or ""),
        ),
    ):
        p_k = _norm_part(s.get("patient_name"))
        l_k = _norm_part(s.get("wound_location"))
        if p_k or l_k:
            prev_map[(p_k, l_k)] = s
    prior_match = _find_prior_scan(
        _norm_part(clean_patient), _norm_part(clean_location), prev_map
    )
    provisional_traj = _compute_trajectory_metrics(provisional_scan, prior_match)

    report = build_local_report(
        patient_name=clean_patient,
        age=clean_age,
        wound_location=clean_location,
        pain_score=clean_pain,
        conditions_text=clean_conditions,
        scale_info=scale_info,
        area_mm2=area_mm2,
        dimensions_mm=dimensions_mm,
        tissue_breakdown=tissue_breakdown,
        trajectory=provisional_traj,
    )

    record_to_insert: dict[str, Any] = {
        "patient_name": clean_patient,
        "age": clean_age,
        "wound_location": clean_location,
        "pain_score": clean_pain,
        "conditions": clean_conditions,
        "risk_level": report["risk_level"],
        "urgent_review": report["urgent_review"],
        "scale_label": scale_info["label"],
        "px_per_mm": scale_info["px_per_mm"],
        "area_mm2": area_mm2,
        "created_at": now_iso,
    }

    saved_record: dict[str, Any] = dict(record_to_insert)
    db_status = "not_configured"

    if supabase is not None:
        try:
            saved_record = _insert_scan_with_fallback(record_to_insert)
            db_status = "saved"
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to save scan: {exc}") from exc

    combined = [saved_record] + [
        s for s in prior_scans if s.get("id") != saved_record.get("id")
    ]
    enriched = _attach_trends(combined)
    current_enriched = dict(enriched[0] if enriched else saved_record)
    current_enriched["dimensions_mm"] = dimensions_mm
    current_enriched["tissue_breakdown"] = tissue_breakdown
    final_traj = current_enriched.get("trajectory") or provisional_traj

    trend_info = {
        "summary": current_enriched.get(
            "trend", "Baseline scan (no prior scan for this patient & location)."
        ),
        "status": final_traj.get("status"),
        "status_label": final_traj.get("status_label"),
        "healing_velocity_mm2_per_day": final_traj.get("healing_velocity_mm2_per_day"),
        "area_delta_pct": final_traj.get("area_delta_pct"),
        "flags": final_traj.get("flags") or [],
        "normalized_key": [_norm_part(clean_patient), _norm_part(clean_location)],
    }

    return JSONResponse(
        {
            "saved": db_status == "saved",
            "mode": "local_rules",
            "scale_label": scale_info["label"],
            "area_mm2": area_mm2,
            "dimensions_mm": dimensions_mm,
            "tissue_breakdown": tissue_breakdown,
            "annotated_image_b64": annotated_b64,
            "scan": current_enriched,
            "scale": scale_info,
            "report": report,
            "trend": trend_info,
            "trajectory": final_traj,
            "supabase": db_status,
        }
    )


@app.get("/history")
async def history(limit: int = 25) -> dict[str, Any]:
    if supabase is None:
        return {"scans": [], "warning": "Supabase client not configured"}

    try:
        response = (
            supabase.table("scans")
            .select("*")
            .order("id", desc=True)
            .limit(limit)
            .execute()
        )
        scans = getattr(response, "data", None) or []
        return {"scans": _attach_trends(scans)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to fetch history: {exc}") from exc