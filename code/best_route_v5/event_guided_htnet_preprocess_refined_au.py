from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

import event_guided_htnet_preprocess as base


SCRIPT_DIR = Path(__file__).resolve().parent
REFINED_DEFAULT_OUTPUT = SCRIPT_DIR / "outputs" / "samm_event_guided_v2_refined_au_balanced"
DEFAULT_ALPHA = 0.60
DEFAULT_BETA = 0.20
DEFAULT_WEIGHT_CLIP_MIN = 0.90
DEFAULT_WEIGHT_CLIP_MAX = 1.35
DEFAULT_OUTSIDE_THRESHOLD = 0.70
DEFAULT_MEAN_TARGET = 1.0
GUIDANCE_CONFIG: Dict[str, float] = {
    "outside_threshold": DEFAULT_OUTSIDE_THRESHOLD,
    "mean_target": DEFAULT_MEAN_TARGET,
    "preserve_mean_weight": 1.0,
}


def option_provided(argv: List[str], flag: str) -> bool:
    return flag in argv


def parse_refined_args() -> argparse.Namespace:
    original_argv = sys.argv[:]
    custom_parser = argparse.ArgumentParser(add_help=False)
    custom_parser.add_argument("--outside-threshold", type=float, default=DEFAULT_OUTSIDE_THRESHOLD)
    custom_parser.add_argument("--mean-target", type=float, default=DEFAULT_MEAN_TARGET)
    custom_parser.add_argument("--disable-mean-preservation", action="store_true")
    custom_args, remaining = custom_parser.parse_known_args(original_argv[1:])

    try:
        sys.argv = [original_argv[0]] + remaining
        args = base.parse_args()
    finally:
        sys.argv = original_argv

    if not option_provided(original_argv[1:], "--alpha"):
        args.alpha = DEFAULT_ALPHA
    if not option_provided(original_argv[1:], "--beta"):
        args.beta = DEFAULT_BETA
    if not option_provided(original_argv[1:], "--weight-clip-min"):
        args.weight_clip_min = DEFAULT_WEIGHT_CLIP_MIN
    if not option_provided(original_argv[1:], "--weight-clip-max"):
        args.weight_clip_max = DEFAULT_WEIGHT_CLIP_MAX

    args.outside_threshold = custom_args.outside_threshold
    args.mean_target = custom_args.mean_target
    args.preserve_mean_weight = not custom_args.disable_mean_preservation
    return args


def normalize_vector(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-6:
        return np.asarray(fallback, dtype=np.float32)
    return vector / norm


def polygon_from_points(points: List[np.ndarray]) -> np.ndarray:
    polygon = np.asarray(points, dtype=np.float32)
    return np.round(polygon).astype(np.int32)


def build_refined_face_support(
    image_size: int,
    left_eye: np.ndarray,
    right_eye: np.ndarray,
    nose: np.ndarray,
    mouth_left: np.ndarray,
    mouth_right: np.ndarray,
    eye_radius_x: int,
    eye_radius_y: int,
) -> np.ndarray:
    eye_mid = (left_eye + right_eye) / 2.0
    mouth_mid = (mouth_left + mouth_right) / 2.0
    tangent = normalize_vector(right_eye - left_eye, np.array([1.0, 0.0], dtype=np.float32))
    up = normalize_vector(nose - mouth_mid, np.array([0.0, -1.0], dtype=np.float32))

    outer_eye = max(1.5, eye_radius_x * 1.15)
    brow_lift = max(1.0, eye_radius_y * 1.35)
    cheek_drop = max(0.6, eye_radius_y * 0.45)
    mouth_out = max(0.8, eye_radius_x * 0.55)

    support_points = [
        left_eye - tangent * outer_eye + up * brow_lift,
        right_eye + tangent * outer_eye + up * brow_lift,
        mouth_right + tangent * mouth_out - up * cheek_drop,
        mouth_left - tangent * mouth_out - up * cheek_drop,
    ]
    support_mask = np.zeros((image_size, image_size), dtype=np.float32)
    cv2.fillConvexPoly(support_mask, polygon_from_points(support_points), color=1.0)
    return support_mask


def build_refined_mouth_band(
    image_size: int,
    nose: np.ndarray,
    mouth_left: np.ndarray,
    mouth_right: np.ndarray,
    eye_radius_x: int,
    mouth_scale: float,
    mouth_radius_y: int,
) -> np.ndarray:
    mouth_mask = np.zeros((image_size, image_size), dtype=np.float32)
    mouth_center = (mouth_left + mouth_right) / 2.0
    mouth_line = mouth_right - mouth_left
    tangent = normalize_vector(mouth_line, np.array([1.0, 0.0], dtype=np.float32))
    up = normalize_vector(nose - mouth_center, np.array([0.0, -1.0], dtype=np.float32))

    half_width = max(
        eye_radius_x,
        int(round(abs(float(mouth_right[0] - mouth_left[0])) * 0.5 * mouth_scale)),
    )
    side_pad = max(1.0, half_width * 0.12)
    upper_extent = max(1.4, mouth_radius_y * 0.85)
    lower_extent = max(0.8, mouth_radius_y * 0.32)

    left_edge = mouth_left - tangent * side_pad
    right_edge = mouth_right + tangent * side_pad

    mouth_polygon = [
        left_edge + up * upper_extent,
        right_edge + up * upper_extent,
        right_edge - up * lower_extent,
        left_edge - up * lower_extent,
    ]
    cv2.fillConvexPoly(mouth_mask, polygon_from_points(mouth_polygon), color=1.0)

    corner_radius = max(1, int(round(lower_extent)))
    for point in (left_edge, right_edge):
        cv2.circle(
            mouth_mask,
            center=(int(round(point[0])), int(round(point[1]))),
            radius=corner_radius,
            color=1.0,
            thickness=-1,
        )
    return mouth_mask


def refined_build_au_mask(
    landmarks: np.ndarray,
    image_size: int,
    eye_radius_x: int,
    eye_radius_y: int,
    mouth_scale: float,
    mouth_radius_y: int,
    blur_kernel: int,
) -> np.ndarray:
    mask = np.zeros((image_size, image_size), dtype=np.float32)
    landmarks = np.asarray(landmarks, dtype=np.float32)
    left_eye, right_eye, nose, mouth_left, mouth_right = landmarks

    eye_angle = float(np.degrees(np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])))
    refined_eye_rx = max(2, int(round(eye_radius_x * 0.90)))
    refined_eye_ry = max(1, int(round(eye_radius_y * 0.72)))
    eye_up = max(0.2, refined_eye_ry * 0.20)
    for center in (left_eye, right_eye):
        eye_center = center + np.array([0.0, -eye_up], dtype=np.float32)
        cv2.ellipse(
            mask,
            center=(int(round(eye_center[0])), int(round(eye_center[1]))),
            axes=(refined_eye_rx, refined_eye_ry),
            angle=eye_angle,
            startAngle=0,
            endAngle=360,
            color=1.0,
            thickness=-1,
        )

    mouth_mask = build_refined_mouth_band(
        image_size=image_size,
        nose=nose,
        mouth_left=mouth_left,
        mouth_right=mouth_right,
        eye_radius_x=eye_radius_x,
        mouth_scale=mouth_scale,
        mouth_radius_y=mouth_radius_y,
    )
    face_support = build_refined_face_support(
        image_size=image_size,
        left_eye=left_eye,
        right_eye=right_eye,
        nose=nose,
        mouth_left=mouth_left,
        mouth_right=mouth_right,
        eye_radius_x=eye_radius_x,
        eye_radius_y=eye_radius_y,
    )
    mask = np.maximum(mask, mouth_mask * face_support)
    mask *= face_support

    blur_kernel = base.odd_kernel(blur_kernel)
    if blur_kernel > 1:
        mask = cv2.GaussianBlur(mask, (blur_kernel, blur_kernel), 0)
    return np.clip(mask, 0.0, 1.0)


def apply_balanced_event_guidance(
    raw_flow: np.ndarray,
    raw_magnitude: np.ndarray,
    stats: Dict[str, float],
    density_map: np.ndarray,
    au_mask: np.ndarray,
    alpha: float,
    beta: float,
    weight_clip_min: float,
    weight_clip_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    outside_threshold = float(GUIDANCE_CONFIG["outside_threshold"])
    mean_target = float(GUIDANCE_CONFIG["mean_target"])
    preserve_mean_weight = bool(GUIDANCE_CONFIG["preserve_mean_weight"])

    outside_response = np.maximum(density_map - outside_threshold, 0.0)
    outside_weight = np.maximum(weight_clip_min, 1.0 - beta * outside_response)
    weight_raw = au_mask * (1.0 + alpha * density_map) + (1.0 - au_mask) * outside_weight

    if preserve_mean_weight:
        raw_mean = float(weight_raw.mean())
        if raw_mean > 1e-6:
            weight_raw = weight_raw * (mean_target / raw_mean)

    weight_map = np.clip(weight_raw, weight_clip_min, weight_clip_max).astype(np.float32)

    guided_u = raw_flow[..., 0] * weight_map
    guided_v = raw_flow[..., 1] * weight_map
    guided_m = raw_magnitude * weight_map
    guided_flow_image = np.stack(
        [
            base.scale_with_reference_range(guided_u, stats["u_min"], stats["u_max"]),
            base.scale_with_reference_range(guided_v, stats["v_min"], stats["v_max"]),
            base.scale_with_reference_range(guided_m, stats["m_min"], stats["m_max"]),
        ],
        axis=-1,
    )
    return guided_flow_image, weight_map


def patch_run_metadata(output_root: Path, args: argparse.Namespace) -> None:
    run_config_path = output_root / "run_config.json"
    if not run_config_path.exists():
        return
    payload = json.loads(run_config_path.read_text(encoding="utf-8"))
    payload["mask_builder"] = "refined_au_v2_face_clipped"
    payload["mask_notes"] = (
        "Eyes use slimmer oriented ellipses; mouth uses an asymmetric lip-band "
        "polygon clipped by an inner-face support mask to avoid chin/neck leakage."
    )
    payload["guidance_builder"] = "balanced_thresholded_v2"
    payload["guidance_formula"] = (
        "W_raw = M * (1 + alpha * D) + (1 - M) * max(w_min, 1 - beta * relu(D - tau)); "
        "W = clip(mean_target * W_raw / mean(W_raw), w_clip_min, w_clip_max)"
    )
    payload["outside_threshold"] = args.outside_threshold
    payload["mean_target"] = args.mean_target
    payload["preserve_mean_weight"] = args.preserve_mean_weight
    run_config_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    base.build_au_mask = refined_build_au_mask
    base.apply_event_guidance = apply_balanced_event_guidance
    args = parse_refined_args()
    if args.output_root == base.DEFAULT_OUTPUT_ROOT:
        args.output_root = REFINED_DEFAULT_OUTPUT
    GUIDANCE_CONFIG["outside_threshold"] = float(args.outside_threshold)
    GUIDANCE_CONFIG["mean_target"] = float(args.mean_target)
    GUIDANCE_CONFIG["preserve_mean_weight"] = 0.0 if not args.preserve_mean_weight else 1.0

    mtcnn = base.build_mtcnn(device=args.device, image_size=args.image_size)
    if args.onset_image:
        samples = base.collect_single_sample(args)
    else:
        samples = base.collect_samples_from_detail_csv(args.detail_csv, args.combined_image_root)

    if args.sample_limit > 0:
        samples = samples[: args.sample_limit]

    base.ensure_dir(args.output_root)
    flow_dir = args.output_root / "guided_whole_flow"
    debug_root = args.output_root / "debug"
    base.ensure_dir(flow_dir)
    base.ensure_dir(debug_root)

    event_summary_lookup = base.build_event_summary_lookup(args.event_summary_csv)
    records = []
    for sample in samples:
        record = base.process_sample(
            sample=sample,
            mtcnn=mtcnn,
            args=args,
            event_summary_lookup=event_summary_lookup,
            flow_dir=flow_dir,
            debug_root=debug_root,
        )
        records.append(record)
        print(f"[OK] {sample.subject}/{sample.filename} -> {flow_dir / sample.flow_output_name}")

    base.write_run_metadata(args.output_root, args, records)
    patch_run_metadata(args.output_root, args)
    print(f"Processed {len(records)} samples.")
    print(f"Guided whole-flow directory: {flow_dir}")
    print(f"Debug directory: {debug_root}")
    print(f"Summary CSV: {args.output_root / 'summary.csv'}")


if __name__ == "__main__":
    main()
