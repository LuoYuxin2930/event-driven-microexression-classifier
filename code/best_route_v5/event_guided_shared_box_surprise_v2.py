from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import event_guided_shared_box_surprise_v1 as v1  # noqa: E402


base = v1.base
DEFAULT_OUTPUT_ROOT = Path(r"D:\path1\outputs\samm_event_guided_shared_box_surprise_v2")
DEFAULT_WEIGHT_CLIP_MAX = 1.60
DEFAULT_MEAN_TARGET = 1.01
DEFAULT_MEAN_TARGET_BOOST = 0.10
DEFAULT_UPPER_ALPHA_BOOST = 0.90
DEFAULT_LOWER_ALPHA_BASE = 0.80
DEFAULT_LOWER_ALPHA_BOOST = 0.50
DEFAULT_FOREHEAD_WIDTH_SCALE = 1.55
DEFAULT_FOREHEAD_HEIGHT_SCALE = 1.95
DEFAULT_FOREHEAD_THICKNESS_SCALE = 0.95
DEFAULT_FOREHEAD_SUPPORT_HEIGHT_SCALE = 2.35


def option_provided(argv: List[str], flag: str) -> bool:
    return flag in argv


def parse_args() -> argparse.Namespace:
    original_argv = sys.argv[:]
    custom_parser = argparse.ArgumentParser(add_help=False)
    custom_parser.add_argument("--upper-alpha-boost", type=float, default=DEFAULT_UPPER_ALPHA_BOOST)
    custom_parser.add_argument("--lower-alpha-base", type=float, default=DEFAULT_LOWER_ALPHA_BASE)
    custom_parser.add_argument("--lower-alpha-boost", type=float, default=DEFAULT_LOWER_ALPHA_BOOST)
    custom_parser.add_argument("--mean-target-boost", type=float, default=DEFAULT_MEAN_TARGET_BOOST)
    custom_parser.add_argument("--forehead-width-scale", type=float, default=DEFAULT_FOREHEAD_WIDTH_SCALE)
    custom_parser.add_argument("--forehead-height-scale", type=float, default=DEFAULT_FOREHEAD_HEIGHT_SCALE)
    custom_parser.add_argument(
        "--forehead-thickness-scale",
        type=float,
        default=DEFAULT_FOREHEAD_THICKNESS_SCALE,
    )
    custom_parser.add_argument(
        "--forehead-support-height-scale",
        type=float,
        default=DEFAULT_FOREHEAD_SUPPORT_HEIGHT_SCALE,
    )
    custom_args, remaining = custom_parser.parse_known_args(original_argv[1:])

    try:
        sys.argv = [original_argv[0]] + remaining
        args = v1.parse_args()
    finally:
        sys.argv = original_argv

    if not option_provided(original_argv[1:], "--output-root"):
        args.output_root = DEFAULT_OUTPUT_ROOT
    if not option_provided(original_argv[1:], "--weight-clip-max"):
        args.weight_clip_max = DEFAULT_WEIGHT_CLIP_MAX
    if not option_provided(original_argv[1:], "--mean-target"):
        args.mean_target = DEFAULT_MEAN_TARGET

    args.upper_alpha_boost = custom_args.upper_alpha_boost
    args.lower_alpha_base = custom_args.lower_alpha_base
    args.lower_alpha_boost = custom_args.lower_alpha_boost
    args.mean_target_boost = custom_args.mean_target_boost
    args.forehead_width_scale = custom_args.forehead_width_scale
    args.forehead_height_scale = custom_args.forehead_height_scale
    args.forehead_thickness_scale = custom_args.forehead_thickness_scale
    args.forehead_support_height_scale = custom_args.forehead_support_height_scale
    return args


def weighted_mean(density_map: np.ndarray, mask: np.ndarray) -> float:
    weights = np.asarray(mask, dtype=np.float32)
    denom = float(weights.sum())
    if denom <= 1e-6:
        return 0.0
    return float((np.asarray(density_map, dtype=np.float32) * weights).sum() / denom)


def build_forehead_band(
    image_size: int,
    left_eye: np.ndarray,
    right_eye: np.ndarray,
    nose: np.ndarray,
    tangent: np.ndarray,
    up: np.ndarray,
    eye_radius_x: int,
    eye_radius_y: int,
    args: argparse.Namespace,
) -> np.ndarray:
    forehead = np.zeros((image_size, image_size), dtype=np.float32)
    eye_mid = (left_eye + right_eye) / 2.0
    brow_width = max(
        eye_radius_x * 1.6,
        float(np.linalg.norm(right_eye - left_eye)) * 0.50 * args.forehead_width_scale,
    )
    center = eye_mid + up * max(1.8, eye_radius_y * args.forehead_height_scale)
    half_height = max(1.0, eye_radius_y * args.forehead_thickness_scale)
    points = [
        center - tangent * brow_width + up * half_height,
        center + tangent * brow_width + up * half_height,
        center + tangent * brow_width - up * half_height,
        center - tangent * brow_width - up * half_height,
    ]
    cv2.fillConvexPoly(forehead, v1.polygon_from_points(points), color=1.0)
    return forehead


def build_expanded_face_support(
    image_size: int,
    left_eye: np.ndarray,
    right_eye: np.ndarray,
    nose: np.ndarray,
    mouth_left: np.ndarray,
    mouth_right: np.ndarray,
    eye_radius_x: int,
    eye_radius_y: int,
    args: argparse.Namespace,
) -> np.ndarray:
    base_support = v1.build_inner_face_support(
        image_size=image_size,
        left_eye=left_eye,
        right_eye=right_eye,
        nose=nose,
        mouth_left=mouth_left,
        mouth_right=mouth_right,
        eye_radius_x=eye_radius_x,
        eye_radius_y=eye_radius_y,
    )
    tangent = v1.normalize_vector(right_eye - left_eye, np.array([1.0, 0.0], dtype=np.float32))
    mouth_mid = (mouth_left + mouth_right) / 2.0
    up = v1.normalize_vector(nose - mouth_mid, np.array([0.0, -1.0], dtype=np.float32))
    forehead_support = np.zeros((image_size, image_size), dtype=np.float32)
    brow_out = max(1.8, eye_radius_x * 1.45)
    brow_lift = max(2.0, eye_radius_y * args.forehead_support_height_scale)
    points = [
        left_eye - tangent * brow_out + up * brow_lift,
        right_eye + tangent * brow_out + up * brow_lift,
        right_eye + tangent * brow_out + up * 0.55,
        left_eye - tangent * brow_out + up * 0.55,
    ]
    cv2.fillConvexPoly(forehead_support, v1.polygon_from_points(points), color=1.0)
    return np.maximum(base_support, forehead_support)


def build_component_masks(
    landmarks: np.ndarray,
    image_size: int,
    eye_radius_x: int,
    eye_radius_y: int,
    mouth_radius_y: int,
    blur_kernel: int,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    landmarks = np.asarray(landmarks, dtype=np.float32)
    left_eye, right_eye, nose, mouth_left, mouth_right = landmarks
    tangent = v1.normalize_vector(right_eye - left_eye, np.array([1.0, 0.0], dtype=np.float32))
    mouth_mid = (mouth_left + mouth_right) / 2.0
    up = v1.normalize_vector(nose - mouth_mid, np.array([0.0, -1.0], dtype=np.float32))

    upper_mask = np.zeros((image_size, image_size), dtype=np.float32)
    lower_mask = np.zeros((image_size, image_size), dtype=np.float32)

    v1.fill_surprise_eye_regions(
        mask=upper_mask,
        left_eye=left_eye,
        right_eye=right_eye,
        up=up,
        eye_radius_x=eye_radius_x,
        eye_radius_y=eye_radius_y,
        args=args,
    )
    v1.fill_glabella_bridge(
        mask=upper_mask,
        left_eye=left_eye,
        right_eye=right_eye,
        nose=nose,
        tangent=tangent,
        up=up,
    )
    upper_mask = np.maximum(
        upper_mask,
        build_forehead_band(
            image_size=image_size,
            left_eye=left_eye,
            right_eye=right_eye,
            nose=nose,
            tangent=tangent,
            up=up,
            eye_radius_x=eye_radius_x,
            eye_radius_y=eye_radius_y,
            args=args,
        ),
    )

    v1.fill_mouth_open_region(
        mask=lower_mask,
        nose=nose,
        mouth_left=mouth_left,
        mouth_right=mouth_right,
        tangent=tangent,
        up=up,
        eye_radius_x=eye_radius_x,
        mouth_radius_y=mouth_radius_y,
        args=args,
    )
    v1.fill_jaw_drop_region(
        mask=lower_mask,
        mouth_left=mouth_left,
        mouth_right=mouth_right,
        tangent=tangent,
        up=up,
        eye_radius_x=eye_radius_x,
        mouth_radius_y=mouth_radius_y,
        args=args,
    )

    support = build_expanded_face_support(
        image_size=image_size,
        left_eye=left_eye,
        right_eye=right_eye,
        nose=nose,
        mouth_left=mouth_left,
        mouth_right=mouth_right,
        eye_radius_x=eye_radius_x,
        eye_radius_y=eye_radius_y,
        args=args,
    )
    upper_mask *= support
    lower_mask *= support

    blur_kernel = base.odd_kernel(blur_kernel)
    if blur_kernel > 1:
        upper_mask = cv2.GaussianBlur(upper_mask, (blur_kernel, blur_kernel), 0)
        lower_mask = cv2.GaussianBlur(lower_mask, (blur_kernel, blur_kernel), 0)
    upper_mask = np.clip(upper_mask, 0.0, 1.0)
    lower_mask = np.clip(lower_mask, 0.0, 1.0)
    composite_mask = np.clip(np.maximum(upper_mask, lower_mask), 0.0, 1.0)
    return upper_mask, lower_mask, composite_mask


def apply_adaptive_event_guidance(
    raw_flow: np.ndarray,
    raw_magnitude: np.ndarray,
    stats: Dict[str, float],
    density_map: np.ndarray,
    upper_mask: np.ndarray,
    lower_mask: np.ndarray,
    composite_mask: np.ndarray,
    alpha: float,
    beta: float,
    weight_clip_min: float,
    weight_clip_max: float,
    outside_threshold: float,
    mean_target: float,
    mean_target_boost: float,
    upper_alpha_boost: float,
    lower_alpha_base: float,
    lower_alpha_boost: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    upper_score = weighted_mean(density_map, upper_mask)
    lower_score = weighted_mean(density_map, lower_mask)
    upper_alpha = alpha * (1.0 + upper_alpha_boost * upper_score)
    lower_alpha = alpha * (lower_alpha_base + lower_alpha_boost * lower_score)
    target_mean = min(1.12, mean_target + mean_target_boost * max(0.0, upper_score - lower_score))

    outside_response = np.maximum(density_map - outside_threshold, 0.0)
    outside_weight = np.maximum(weight_clip_min, 1.0 - beta * outside_response)
    inside_weight = 1.0 + density_map * (
        upper_mask * upper_alpha + lower_mask * lower_alpha
    )
    weight_raw = composite_mask * inside_weight + (1.0 - composite_mask) * outside_weight

    raw_mean = float(weight_raw.mean())
    if raw_mean > 1e-6:
        weight_raw = weight_raw * (target_mean / raw_mean)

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
    aux = {
        "upper_density_score": upper_score,
        "lower_density_score": lower_score,
        "upper_alpha": float(upper_alpha),
        "lower_alpha": float(lower_alpha),
        "target_mean": float(target_mean),
    }
    return guided_flow_image, weight_map, aux


def process_sample(
    sample: base.SampleSpec,
    mtcnn,
    args: argparse.Namespace,
    event_summary_lookup: Dict[Tuple[str, str], Dict[str, str]],
    flow_dir: Path,
    debug_root: Path,
) -> Dict[str, object]:
    onset_rgb = base.load_rgb(sample.onset_image)
    apex_rgb = base.load_rgb(sample.apex_image)

    onset_box, onset_landmarks = base.detect_primary_face(mtcnn, Image.fromarray(onset_rgb))
    apex_box, apex_landmarks = base.detect_primary_face(mtcnn, Image.fromarray(apex_rgb))

    shared_box = v1.shared_box_from_mode(args.shared_box_mode, onset_box, apex_box)
    if shared_box is not None:
        shared_box = base.sanitize_box(shared_box, (onset_rgb.shape[1], onset_rgb.shape[0]))

    onset_face = base.extract_face_uint8(onset_rgb, shared_box, args.image_size)
    apex_face = base.extract_face_uint8(apex_rgb, shared_box, args.image_size)
    flow_result = base.compute_flow(onset_face, apex_face)
    base_flow_image = flow_result["base_flow_image"]

    density_raw, density_source_path, density_source_mode = base.resolve_event_source(
        sample=sample,
        event_density_path=args.event_density_path,
        event_density_root=args.event_density_root,
        event_summary_lookup=event_summary_lookup,
        events_npy_root=args.events_npy_root,
        raw_image_shape=onset_rgb.shape[:2],
    )
    aligned_density = base.crop_resize_array(
        density_raw,
        shared_box,
        image_size=args.image_size,
        interpolation=cv2.INTER_LINEAR,
    )
    aligned_density = base.normalize_density_map(
        aligned_density,
        blur_kernel=args.density_blur_kernel,
        gamma=args.density_gamma,
    )

    landmarks, landmark_source = v1.resolve_landmarks(
        mtcnn=mtcnn,
        apex_rgb=apex_rgb,
        apex_face_rgb=apex_face,
        apex_landmarks_raw=apex_landmarks,
        shared_box=shared_box,
        image_size=args.image_size,
        landmark_mode=args.landmark_mode,
    )
    upper_mask, lower_mask, composite_mask = build_component_masks(
        landmarks=landmarks,
        image_size=args.image_size,
        eye_radius_x=args.eye_radius_x,
        eye_radius_y=args.eye_radius_y,
        mouth_radius_y=args.mouth_radius_y,
        blur_kernel=args.mask_blur_kernel,
        args=args,
    )
    guided_flow_image, weight_map, aux = apply_adaptive_event_guidance(
        raw_flow=flow_result["raw_flow"],
        raw_magnitude=flow_result["raw_magnitude"],
        stats=flow_result["stats"],
        density_map=aligned_density,
        upper_mask=upper_mask,
        lower_mask=lower_mask,
        composite_mask=composite_mask,
        alpha=args.alpha,
        beta=args.beta,
        weight_clip_min=args.weight_clip_min,
        weight_clip_max=args.weight_clip_max,
        outside_threshold=args.outside_threshold,
        mean_target=args.mean_target,
        mean_target_boost=args.mean_target_boost,
        upper_alpha_boost=args.upper_alpha_boost,
        lower_alpha_base=args.lower_alpha_base,
        lower_alpha_boost=args.lower_alpha_boost,
    )

    flow_output_path = flow_dir / sample.flow_output_name
    Image.fromarray(guided_flow_image).save(flow_output_path)

    sample_debug_dir = debug_root / sample.subject / sample.filename
    base.save_debug_outputs(
        debug_dir=sample_debug_dir,
        onset_face_rgb=onset_face,
        apex_face_rgb=apex_face,
        density_map=aligned_density,
        au_mask=composite_mask,
        weight_map=weight_map,
        base_flow_image=base_flow_image,
        guided_flow_image=guided_flow_image,
        viz_scale=args.viz_scale,
    )
    Image.fromarray(np.clip(upper_mask * 255.0, 0, 255).astype(np.uint8)).save(
        sample_debug_dir / "upper_surprise_mask.png"
    )
    Image.fromarray(np.clip(lower_mask * 255.0, 0, 255).astype(np.uint8)).save(
        sample_debug_dir / "lower_surprise_mask.png"
    )
    Image.fromarray(v1.render_landmark_overlay(apex_face, landmarks)).save(
        sample_debug_dir / "landmarks_overlay.png"
    )

    meta = {
        "subject": sample.subject,
        "filename": sample.filename,
        "dataset": sample.dataset,
        "label": sample.label,
        "notes": sample.notes,
        "onset_image": str(sample.onset_image),
        "apex_image": str(sample.apex_image),
        "combined_image": "" if sample.combined_image is None else str(sample.combined_image),
        "event_density_source_path": density_source_path,
        "event_density_source_mode": density_source_mode,
        "shared_box_mode": args.shared_box_mode,
        "shared_box_xyxy": None if shared_box is None else shared_box.astype(int).tolist(),
        "landmark_mode": landmark_source,
        "landmarks_xy": np.asarray(landmarks, dtype=float).round(4).tolist(),
        "guided_flow_path": str(flow_output_path),
        "debug_dir": str(sample_debug_dir),
        "weight_min": float(weight_map.min()),
        "weight_max": float(weight_map.max()),
        "weight_mean": float(weight_map.mean()),
        "density_mean": float(aligned_density.mean()),
        "density_max": float(aligned_density.max()),
        "base_flow_mean": float(base_flow_image.mean()),
        "guided_flow_mean": float(guided_flow_image.mean()),
        "upper_density_score": aux["upper_density_score"],
        "lower_density_score": aux["lower_density_score"],
        "upper_alpha": aux["upper_alpha"],
        "lower_alpha": aux["lower_alpha"],
        "target_mean": aux["target_mean"],
        "onset_box_xyxy": None
        if onset_box is None
        else base.sanitize_box(onset_box, (onset_rgb.shape[1], onset_rgb.shape[0])).tolist(),
        "apex_box_xyxy": None
        if apex_box is None
        else base.sanitize_box(apex_box, (apex_rgb.shape[1], apex_rgb.shape[0])).tolist(),
        "onset_landmarks_raw_xy": None
        if onset_landmarks is None
        else np.asarray(onset_landmarks, dtype=float).round(4).tolist(),
        "apex_landmarks_raw_xy": None
        if apex_landmarks is None
        else np.asarray(apex_landmarks, dtype=float).round(4).tolist(),
    }
    with open(sample_debug_dir / "sample_meta.json", "w", encoding="utf-8") as file:
        json.dump(meta, file, indent=2, ensure_ascii=False)
    return meta


def patch_run_metadata(output_root: Path, args: argparse.Namespace) -> None:
    run_config_path = output_root / "run_config.json"
    if not run_config_path.exists():
        return
    payload = json.loads(run_config_path.read_text(encoding="utf-8"))
    payload["density_box_mode"] = f"shared_box::{args.shared_box_mode}"
    payload["landmark_source"] = args.landmark_mode
    payload["shared_box_mode"] = args.shared_box_mode
    payload["landmark_mode"] = args.landmark_mode
    payload["mask_builder"] = "shared_box_surprise_proxy_v2_upper_lower_adaptive"
    payload["mask_notes"] = (
        "Upper and lower surprise proxies are separated. Upper mask adds a supra-brow/forehead band; "
        "guidance strength adapts to event density inside upper vs lower regions."
    )
    payload["guidance_formula"] = (
        "upper_alpha = alpha * (1 + k_u * mean_D_upper); "
        "lower_alpha = alpha * (b_l + k_l * mean_D_lower); "
        "W_raw = M * (1 + D * (M_u * upper_alpha + M_l * lower_alpha)) + "
        "(1 - M) * max(w_min, 1 - beta * relu(D - tau)); "
        "W = clip(W_raw * target_mean / mean(W_raw), w_clip_min, w_clip_max)"
    )
    payload["upper_alpha_boost"] = args.upper_alpha_boost
    payload["lower_alpha_base"] = args.lower_alpha_base
    payload["lower_alpha_boost"] = args.lower_alpha_boost
    payload["mean_target_boost"] = args.mean_target_boost
    payload["forehead_width_scale"] = args.forehead_width_scale
    payload["forehead_height_scale"] = args.forehead_height_scale
    payload["forehead_thickness_scale"] = args.forehead_thickness_scale
    payload["forehead_support_height_scale"] = args.forehead_support_height_scale
    run_config_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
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
        record = process_sample(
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
