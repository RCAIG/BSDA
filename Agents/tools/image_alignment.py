#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ASPECT_RATIO_FACTOR = Fraction(6, 5)
ASPECT_RATIO_THRESHOLD = math.log(float(ASPECT_RATIO_FACTOR))
SIFT_RATIO_TEST_THRESHOLD = 0.75
MIN_GOOD_MATCHES = 10
RANSAC_REPROJECTION_THRESHOLD = 5.0
MIN_RANSAC_INLIERS = 8
MIN_RANSAC_INLIER_RATIO = 0.25
NCC_MIN_SCALE = 0.35
NCC_MAX_SCALE = 1.15
NCC_SCALE_COUNT = 24
NCC_MIN_SCORE = 0.20
MIN_CROP_SIDE_EXCLUSIVE = 4


def _read_color(path: Path) -> np.ndarray | None:
    try:
        encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    except (OSError, cv2.error):
        return None


def _write_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Could not encode {path.name}")
    path.write_bytes(encoded.tobytes())


def check_image_pair_alignment(pre_path: Path, post_path: Path) -> dict[str, Any]:
    """Evaluate the bidirectional aspect-ratio threshold for image input."""
    pre = _read_color(pre_path)
    post = _read_color(post_path)
    if pre is None or post is None:
        return {
            "quality_ok": False,
            "suggest_alignment": False,
            "reason": "image_read_failed",
        }

    pre_h, pre_w = pre.shape[:2]
    post_h, post_w = post.shape[:2]
    ratio_terms = (pre_w * post_h, post_w * pre_h)
    larger, smaller = max(ratio_terms), min(ratio_terms)
    delta_r = math.log(larger / smaller)
    # By monotonicity of log, the exact rational comparison is equivalent
    # to delta_r > tau_r and skips equality in either image order.
    suggest = (
        larger * ASPECT_RATIO_FACTOR.denominator
        > smaller * ASPECT_RATIO_FACTOR.numerator
    )
    return {
        "quality_ok": True,
        "suggest_alignment": suggest,
        "reason": "aspect_ratio_threshold_exceeded" if suggest else "aspect_ratio_within_threshold",
        "pre_shape_hw": [pre_h, pre_w],
        "post_shape_hw": [post_h, post_w],
        "pre_aspect_ratio": pre_w / pre_h,
        "post_aspect_ratio": post_w / post_h,
        "delta_r": delta_r,
        "tau_r": ASPECT_RATIO_THRESHOLD,
    }


def _save_meta(out_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    (out_dir / "alignment_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def _failure_meta(
    pre_path: Path,
    post_path: Path,
    out_dir: Path,
    *,
    reason: str,
    method: str = "none",
    **details: Any,
) -> dict[str, Any]:
    return _save_meta(out_dir, {
        "applied": False,
        "alignment_failed": True,
        "method": method,
        "reason": reason,
        "details": details,
        "aligned_pre_path": str(pre_path),
        "aligned_post_path": str(post_path),
    })


def _clamp01(score: float) -> float:
    return max(0.0, min(1.0, score))


def _quality_label(score: float) -> str:
    if score >= 0.75:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


def _valid_bbox(bbox: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = bbox
    return x2 - x1 > MIN_CROP_SIDE_EXCLUSIVE and y2 - y1 > MIN_CROP_SIDE_EXCLUSIVE


def _save_crop(
    pre: np.ndarray,
    post: np.ndarray,
    out_dir: Path,
    bbox: tuple[int, int, int, int],
    vis: np.ndarray,
    confidence: float,
    **details: Any,
) -> dict[str, Any]:
    x1, y1, x2, y2 = bbox
    pre_crop_path = out_dir / "pre_aligned_crop.png"
    post_resized_path = out_dir / "post_resized_to_pre_crop.png"
    vis_path = out_dir / "pre_match_bbox_vis.png"
    _write_image(pre_crop_path, pre[y1:y2, x1:x2])
    post_resized = cv2.resize(post, (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
    _write_image(post_resized_path, post_resized)
    _write_image(vis_path, vis)
    return _save_meta(out_dir, {
        "applied": True,
        "alignment_failed": False,
        "pre_size": {"w": pre.shape[1], "h": pre.shape[0]},
        "post_size": {"w": post.shape[1], "h": post.shape[0]},
        "alignment_confidence": confidence,
        "alignment_quality": _quality_label(confidence),
        "bbox_xyxy": list(bbox),
        "aligned_pre_path": str(pre_crop_path),
        "aligned_post_path": str(post_resized_path),
        "vis_path": str(vis_path),
        **details,
    })


def _locate_with_sift(
    pre_gray: np.ndarray, post_gray: np.ndarray
) -> tuple[np.ndarray | None, dict[str, Any], str]:
    sift = cv2.SIFT_create()
    kp_pre, des_pre = sift.detectAndCompute(pre_gray, None)
    kp_post, des_post = sift.detectAndCompute(post_gray, None)
    stats = {
        "kp_pre": len(kp_pre),
        "kp_post": len(kp_post),
        "ratio_test_threshold": SIFT_RATIO_TEST_THRESHOLD,
        "ransac_reprojection_threshold": RANSAC_REPROJECTION_THRESHOLD,
        "min_good_matches": MIN_GOOD_MATCHES,
        "min_inliers": MIN_RANSAC_INLIERS,
        "min_inlier_ratio": MIN_RANSAC_INLIER_RATIO,
        "good_matches": 0,
    }
    if des_pre is None or des_post is None:
        return None, stats, "missing_sift_descriptors"

    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    good = [
        neighbors[0]
        for neighbors in matcher.knnMatch(des_post, des_pre, k=2)
        if len(neighbors) == 2
        and neighbors[0].distance < SIFT_RATIO_TEST_THRESHOLD * neighbors[1].distance
    ]
    stats["good_matches"] = len(good)
    if len(good) < MIN_GOOD_MATCHES:
        return None, stats, "insufficient_good_matches"

    src_pts = np.float32([kp_post[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_pre[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    try:
        matrix, mask = cv2.findHomography(
            src_pts, dst_pts, cv2.RANSAC, RANSAC_REPROJECTION_THRESHOLD
        )
    except cv2.error:
        return None, stats, "homography_estimation_failed"
    if matrix is None or mask is None:
        return None, stats, "homography_estimation_failed"

    inlier_mask = mask.ravel().astype(bool)
    inliers = int(inlier_mask.sum())
    inlier_ratio = inliers / len(src_pts)
    stats.update(inliers=inliers, inlier_ratio=inlier_ratio)
    if inliers < MIN_RANSAC_INLIERS:
        return None, stats, "insufficient_inliers"
    if inlier_ratio < MIN_RANSAC_INLIER_RATIO:
        return None, stats, "insufficient_inlier_ratio"

    projected = cv2.perspectiveTransform(src_pts[inlier_mask], matrix)
    errors = np.linalg.norm(projected - dst_pts[inlier_mask], axis=2)
    stats["reprojection_error"] = float(np.mean(errors))
    post_h, post_w = post_gray.shape
    corners = np.float32(
        [[0, 0], [post_w - 1, 0], [post_w - 1, post_h - 1], [0, post_h - 1]]
    ).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, matrix).reshape(-1, 2)
    return warped, stats, ""


def _template_match_crop(
    pre_path: Path,
    post_path: Path,
    out_dir: Path,
    pre: np.ndarray,
    post: np.ndarray,
    pre_gray: np.ndarray,
    post_gray: np.ndarray,
    *,
    fallback_reason: str,
    sift_stats: dict[str, Any],
) -> dict[str, Any]:
    pre_h, pre_w = pre_gray.shape
    post_h, post_w = post_gray.shape
    search_config = {
        "min_scale": NCC_MIN_SCALE,
        "max_scale": NCC_MAX_SCALE,
        "steps": NCC_SCALE_COUNT,
        "match_metric": "TM_CCOEFF_NORMED",
        "min_confidence": NCC_MIN_SCORE,
        "grayscale": True,
    }
    best = None
    for scale in np.linspace(NCC_MIN_SCALE, NCC_MAX_SCALE, NCC_SCALE_COUNT):
        tw, th = int(post_w * scale), int(post_h * scale)
        if not (0 < tw <= pre_w and 0 < th <= pre_h):
            continue
        template = cv2.resize(post_gray, (tw, th), interpolation=cv2.INTER_AREA)
        if not np.ptp(template):
            continue
        scores = cv2.matchTemplate(pre_gray, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if math.isfinite(score) and (best is None or score > best["score"]):
            best = {"score": score, "scale": float(scale), "x": x, "y": y, "w": tw, "h": th}

    details = {
        "method": "template_matching_fallback",
        "fallback_reason": fallback_reason,
        "sift": sift_stats,
        "search_config": search_config,
        "best_match": best,
    }
    if best is None:
        return _failure_meta(pre_path, post_path, out_dir, reason="no_valid_template_candidate", **details)
    if best["score"] < NCC_MIN_SCORE:
        return _failure_meta(pre_path, post_path, out_dir, reason="template_match_low_confidence", **details)

    x1, y1 = best["x"], best["y"]
    x2 = min(pre_w, x1 + best["w"])
    y2 = min(pre_h, y1 + best["h"])
    bbox = (x1, y1, x2, y2)
    if not _valid_bbox(bbox):
        return _failure_meta(pre_path, post_path, out_dir, reason="invalid_bbox", **details)

    vis = pre.copy()
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
    return _save_crop(pre, post, out_dir, bbox, vis, best["score"], **details)


def match_and_crop_pre_to_post(pre_path: Path, post_path: Path, out_dir: Path) -> dict[str, Any]:
    """Locate the post-disaster view in the pre-disaster image with SIFT or NCC."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pre = _read_color(pre_path)
    post = _read_color(post_path)
    if pre is None or post is None:
        return _failure_meta(pre_path, post_path, out_dir, reason="image_read_failed")

    pre_gray = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
    post_gray = cv2.cvtColor(post, cv2.COLOR_BGR2GRAY)
    warped, sift_stats, fallback_reason = _locate_with_sift(pre_gray, post_gray)
    if warped is not None and np.isfinite(warped).all():
        pre_h, pre_w = pre_gray.shape
        x1 = max(0, math.floor(warped[:, 0].min()))
        y1 = max(0, math.floor(warped[:, 1].min()))
        x2 = min(pre_w, math.ceil(warped[:, 0].max()))
        y2 = min(pre_h, math.ceil(warped[:, 1].max()))
        bbox = (x1, y1, x2, y2)
        if _valid_bbox(bbox):
            bbox_area_ratio = (x2 - x1) * (y2 - y1) / (pre_w * pre_h)
            # Keep the earlier diagnostic score without using it as an acceptance gate.
            confidence = (
                0.5 * _clamp01(sift_stats["inlier_ratio"] / 0.5)
                + 0.3 * _clamp01(1.0 - sift_stats["reprojection_error"] / 8.0)
                + 0.2 * _clamp01(bbox_area_ratio / 0.3)
            )
            vis = pre.copy()
            cv2.polylines(vis, [np.int32(warped)], isClosed=True, color=(0, 0, 255), thickness=3)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
            return _save_crop(
                pre, post, out_dir, bbox, vis, confidence,
                method="sift_ransac_homography",
                sift=sift_stats,
                bbox_area_ratio=bbox_area_ratio,
                warped_corners_xy=warped.tolist(),
            )

    return _template_match_crop(
        pre_path, post_path, out_dir, pre, post, pre_gray, post_gray,
        fallback_reason=fallback_reason or "invalid_projected_bbox",
        sift_stats=sift_stats,
    )
