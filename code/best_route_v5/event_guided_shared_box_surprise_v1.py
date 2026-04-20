from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw


HTNET_PATH1 = Path(r"C:\Users\win11\Desktop\evet_camera\code\HTNet\path1")
if str(HTNET_PATH1) not in sys.path:
    sys.path.insert(0, str(HTNET_PATH1))

import event_guided_htnet_preprocess as base  # noqa: E402


DEFAULT_OUTPUT_ROOT = Path(r"D:\path1\outputs\samm_event_guided_shared_box_surprise_v1")
DEFAULT_SHARED_BOX_MODE = "mean_shared"
DEFAULT_OUTSIDE_THRESHOLD = 0.82
DEFAULT_MEAN_TARGET = 1.03
DEFAULT_ALPHA = 0.95
DEFAULT_BETA = 0.12
DEFAULT_WEIGHT_CLIP_MIN = 0.85
DEFAULT_WEIGHT_CLIP_MAX = 1.55


def option_provided(argv: List[str], flag: str) -> bool:
    return flag in argv


def parse_args() -> argparse.Namespace:
    original_argv = sys.argv[:]
    custom_parser = argparse.ArgumentParser(add_help=False)
    custom_parser.add_argument(
        "--shared-box-mode",
        type=str,
        choices=[
            "onset_shared",
            "apex_shared",
            "mean_shared",
            "union_shared",
            "resize_only",
        ],
        default=DEFAULT_SHARED_BOX_MODE,
    )
    custom_parser.add_argument(
        "--outside-threshold",
        type=float,
        default=DEFAULT_OUTSIDE_THRESHOLD,
    )
    custom_parser.add_argument(
        "--mean-target",
        type=float,
        default=DEFAULT_MEAN_TARGET,
    )
    custom_parser.add_argument(
        "--landmark-mode",
        type=str,
        choices=["apex_raw_warped", "apex_face_mtcnn", "canonical"],
        default="apex_raw_warped",
    )
    custom_parser.add_argument("--brow-height-scale", type=float, default=1.55)
    custom_parser.add_argument("--brow-width-scale", type=float, default=1.30)
    custom_parser.add_argument("--eyelid-width-scale", type=float, default=1.00)
    custom_parser.add_argument("--eyelid-height-scale", type=float, default=0.72)
    custom_parser.add_argument("--mouth-open-width-scale", type=float, default=1.00)
    custom_parser.add_argument("--mouth-open-height-scale", type=float, default=1.40)
    custom_parser.add_argument("--jaw-drop-height-scale", type=float, default=0.90)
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
    if not option_provided(original_argv[1:], "--output-root"):
        args.output_root = DEFAULT_OUTPUT_ROOT

    args.shared_box_mode = custom_args.shared_box_mode
    args.outside_threshold = custom_args.outside_threshold
    args.mean_target = custom_args.mean_target
    args.landmark_mode = custom_args.landmark_mode
    args.brow_height_scale = custom_args.brow_height_scale
    args.brow_width_scale = custom_args.brow_width_scale
    args.eyelid_width_scale = custom_args.eyelid_width_scale
    args.eyelid_height_scale = custom_args.eyelid_height_scale
    args.mouth_open_width_scale = custom_args.mouth_open_width_scale
    args.mouth_open_height_scale = custom_args.mouth_open_height_scale
    args.jaw_drop_height_scale = custom_args.jaw_drop_height_scale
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


def shared_box_from_mode(
    mode: str,
    onset_box: Optional[np.ndarray],
    apex_box: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    if mode == "onset_shared":
        return onset_box if onset_box is not None else apex_box
    if mode == "apex_shared":
        return apex_box if apex_box is not None else onset_box
    if mode == "mean_shared":
        return base.combine_boxes(onset_box, apex_box, "mean")
    if mode == "union_shared":
        return base.combine_boxes(onset_box, apex_box, "union")
    if mode == "resize_only":
        return None
    raise ValueError(f"Unsupported shared box mode: {mode}")


def warp_landmarks_to_box(
    landmarks_xy: Optional[np.ndarray],
    box_xyxy: Optional[np.ndarray],
    image_size: int,
) -> Optional[np.ndarray]:
    if landmarks_xy is None or box_xyxy is None:
        return None
    box = np.asarray(box_xyxy, dtype=np.float32)
    x1, y1, x2, y2 = box.tolist()
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    landmarks = np.asarray(landmarks_xy, dtype=np.float32).copy()
    landmarks[:, 0] = (landmarks[:, 0] - x1) * float(image_size) / width
    landmarks[:, 1] = (landmarks[:, 1] - y1) * float(image_size) / height
    return base.clamp_landmarks(landmarks)


def build_inner_face_support(
    image_size: int,
    left_eye: np.ndarray,
    right_eye: np.ndarray,
    nose: np.ndarray,
    mouth_left: np.ndarray,
    mouth_right: np.ndarray,
    eye_radius_x: int,
    eye_radius_y: int,
) -> np.ndarray:
    tangent = normalize_vector(right_eye - left_eye, np.array([1.0, 0.0], dtype=np.float32))
    mouth_mid = (mouth_left + mouth_right) / 2.0
    up = normalize_vector(nose - mouth_mid, np.array([0.0, -1.0], dtype=np.float32))

    brow_out = max(1.5, eye_radius_x * 1.25)
    brow_lift = max(1.8, eye_radius_y * 1.85)
    chin_drop = max(1.4, eye_radius_y * 1.30)
    mouth_out = max(1.2, eye_radius_x * 0.65)

    support_points = [
        left_eye - tangent * brow_out + up * brow_lift,
        right_eye + tangent * brow_out + up * brow_lift,
        mouth_right + tangent * mouth_out - up * chin_drop,
        mouth_left - tangent * mouth_out - up * chin_drop,
    ]
    support_mask = np.zeros((image_size, image_size), dtype=np.float32)
    cv2.fillConvexPoly(support_mask, polygon_from_points(support_points), color=1.0)
    return support_mask


def fill_surprise_eye_regions(
    mask: np.ndarray,
    left_eye: np.ndarray,
    right_eye: np.ndarray,
    up: np.ndarray,
    eye_radius_x: int,
    eye_radius_y: int,
    args: argparse.Namespace,
) -> None:
    eye_angle = float(
        np.degrees(np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]))
    )
    eyelid_rx = max(2, int(round(eye_radius_x * args.eyelid_width_scale)))
    eyelid_ry = max(1, int(round(eye_radius_y * args.eyelid_height_scale)))
    brow_rx = max(2, int(round(eye_radius_x * args.brow_width_scale)))
    brow_ry = max(1, int(round(eye_radius_y * 0.55)))

    eyelid_shift = up * max(0.2, eye_radius_y * 0.10)
    brow_shift = up * max(1.3, eye_radius_y * args.brow_height_scale)
    for center in (left_eye, right_eye):
        eyelid_center = center + eyelid_shift
        brow_center = center + brow_shift
        cv2.ellipse(
            mask,
            center=(int(round(eyelid_center[0])), int(round(eyelid_center[1]))),
            axes=(eyelid_rx, eyelid_ry),
            angle=eye_angle,
            startAngle=0,
            endAngle=360,
            color=1.0,
            thickness=-1,
        )
        cv2.ellipse(
            mask,
            center=(int(round(brow_center[0])), int(round(brow_center[1]))),
            axes=(brow_rx, brow_ry),
            angle=eye_angle,
            startAngle=0,
            endAngle=360,
            color=1.0,
            thickness=-1,
        )


def fill_glabella_bridge(
    mask: np.ndarray,
    left_eye: np.ndarray,
    right_eye: np.ndarray,
    nose: np.ndarray,
    tangent: np.ndarray,
    up: np.ndarray,
) -> None:
    eye_mid = (left_eye + right_eye) / 2.0
    brow_bridge_center = eye_mid + up * 2.6
    bridge_half_width = max(1.0, float(np.linalg.norm(right_eye - left_eye)) * 0.11)
    bridge_half_height = max(0.8, float(np.linalg.norm(nose - eye_mid)) * 0.20)
    points = [
        brow_bridge_center - tangent * bridge_half_width + up * bridge_half_height,
        brow_bridge_center + tangent * bridge_half_width + up * bridge_half_height,
        brow_bridge_center + tangent * bridge_half_width - up * bridge_half_height,
        brow_bridge_center - tangent * bridge_half_width - up * bridge_half_height,
    ]
    cv2.fillConvexPoly(mask, polygon_from_points(points), color=1.0)


def fill_mouth_open_region(
    mask: np.ndarray,
    nose: np.ndarray,
    mouth_left: np.ndarray,
    mouth_right: np.ndarray,
    tangent: np.ndarray,
    up: np.ndarray,
    eye_radius_x: int,
    mouth_radius_y: int,
    args: argparse.Namespace,
) -> None:
    mouth_mid = (mouth_left + mouth_right) / 2.0
    mouth_width = float(np.linalg.norm(mouth_right - mouth_left))
    half_width = max(
        eye_radius_x,
        int(round(mouth_width * 0.5 * args.mouth_open_width_scale)),
    )
    upper_extent = max(1.1, mouth_radius_y * 0.55)
    lower_extent = max(1.8, mouth_radius_y * args.mouth_open_height_scale)
    side_pad = max(0.8, half_width * 0.10)

    left_edge = mouth_left - tangent * side_pad
    right_edge = mouth_right + tangent * side_pad
    mouth_open_points = [
        left_edge + up * upper_extent,
        right_edge + up * upper_extent,
        right_edge - up * lower_extent,
        left_edge - up * lower_extent,
    ]
    cv2.fillConvexPoly(mask, polygon_from_points(mouth_open_points), color=1.0)

    center = mouth_mid - up * max(0.8, mouth_radius_y * 0.28)
    vertical_radius = max(2, int(round(lower_extent * 0.70)))
    horizontal_radius = max(1, int(round(half_width * 0.72)))
    mouth_angle = float(np.degrees(np.arctan2(tangent[1], tangent[0])))
    cv2.ellipse(
        mask,
        center=(int(round(center[0])), int(round(center[1]))),
        axes=(horizontal_radius, vertical_radius),
        angle=mouth_angle,
        startAngle=0,
        endAngle=360,
        color=1.0,
        thickness=-1,
    )

    upper_bridge_mid = mouth_mid + up * max(0.8, mouth_radius_y * 0.65)
    bridge_points = [
        upper_bridge_mid - tangent * max(1.2, half_width * 0.40) + up * 0.9,
        upper_bridge_mid + tangent * max(1.2, half_width * 0.40) + up * 0.9,
        mouth_mid + tangent * max(1.2, half_width * 0.28),
        mouth_mid - tangent * max(1.2, half_width * 0.28),
    ]
    cv2.fillConvexPoly(mask, polygon_from_points(bridge_points), color=1.0)


def fill_jaw_drop_region(
    mask: np.ndarray,
    mouth_left: np.ndarray,
    mouth_right: np.ndarray,
    tangent: np.ndarray,
    up: np.ndarray,
    eye_radius_x: int,
    mouth_radius_y: int,
    args: argparse.Namespace,
) -> None:
    mouth_mid = (mouth_left + mouth_right) / 2.0
    mouth_width = float(np.linalg.norm(mouth_right - mouth_left))
    half_width = max(
        eye_radius_x,
        int(round(mouth_width * 0.42)),
    )
    top_center = mouth_mid - up * max(0.5, mouth_radius_y * 0.15)
    bottom_center = mouth_mid - up * max(1.6, mouth_radius_y * args.jaw_drop_height_scale)
    points = [
        top_center - tangent * half_width,
        top_center + tangent * half_width,
        bottom_center + tangent * max(1.0, half_width * 0.70),
        bottom_center - tangent * max(1.0, half_width * 0.70),
    ]
    cv2.fillConvexPoly(mask, polygon_from_points(points), color=1.0)


def build_surprise_mask(
    landmarks: np.ndarray,
    image_size: int,
    eye_radius_x: int,
    eye_radius_y: int,
    mouth_radius_y: int,
    blur_kernel: int,
    args: argparse.Namespace,
) -> np.ndarray:
    landmarks = np.asarray(landmarks, dtype=np.float32)
    left_eye, right_eye, nose, mouth_left, mouth_right = landmarks
    tangent = normalize_vector(right_eye - left_eye, np.array([1.0, 0.0], dtype=np.float32))
    mouth_mid = (mouth_left + mouth_right) / 2.0
    up = normalize_vector(nose - mouth_mid, np.array([0.0, -1.0], dtype=np.float32))

    mask = np.zeros((image_size, image_size), dtype=np.float32)
    fill_surprise_eye_regions(
        mask=mask,
        left_eye=left_eye,
        right_eye=right_eye,
        up=up,
        eye_radius_x=eye_radius_x,
        eye_radius_y=eye_radius_y,
        args=args,
    )
    fill_glabella_bridge(
        mask=mask,
        left_eye=left_eye,
        right_eye=right_eye,
        nose=nose,
        tangent=tangent,
        up=up,
    )
    fill_mouth_open_region(
        mask=mask,
        nose=nose,
        mouth_left=mouth_left,
        mouth_right=mouth_right,
        tangent=tangent,
        up=up,
        eye_radius_x=eye_radius_x,
        mouth_radius_y=mouth_radius_y,
        args=args,
    )
    fill_jaw_drop_region(
        mask=mask,
        mouth_left=mouth_left,
        mouth_right=mouth_right,
        tangent=tangent,
        up=up,
        eye_radius_x=eye_radius_x,
        mouth_radius_y=mouth_radius_y,
        args=args,
    )

    face_support = build_inner_face_support(
        image_size=image_size,
        left_eye=left_eye,
        right_eye=right_eye,
        nose=nose,
        mouth_left=mouth_left,
        mouth_right=mouth_right,
        eye_radius_x=eye_radius_x,
        eye_radius_y=eye_radius_y,
    )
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
    outside_threshold: float,
    mean_target: float,
) -> Tuple[np.ndarray, np.ndarray]:
    outside_response = np.maximum(density_map - outside_threshold, 0.0)
    outside_weight = np.maximum(weight_clip_min, 1.0 - beta * outside_response)
    weight_raw = au_mask * (1.0 + alpha * density_map) + (1.0 - au_mask) * outside_weight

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


def render_landmark_overlay(
    apex_face_rgb: np.ndarray,
    landmarks: np.ndarray,
) -> np.ndarray:
    image = Image.fromarray(apex_face_rgb.copy())
    draw = ImageDraw.Draw(image)
    colors = ["#00ffff", "#00ffff", "#ffff00", "#ff7f50", "#ff7f50"]
    for idx, point in enumerate(np.asarray(landmarks, dtype=np.float32)):
        x = float(point[0])
        y = float(point[1])
        radius = 1.5
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=colors[idx],
            outline=colors[idx],
        )
    return np.array(image)


def resolve_landmarks(
    mtcnn,
    apex_rgb: np.ndarray,
    apex_face_rgb: np.ndarray,
    apex_landmarks_raw: Optional[np.ndarray],
    shared_box: Optional[np.ndarray],
    image_size: int,
    landmark_mode: str,
) -> Tuple[np.ndarray, str]:
    if landmark_mode == "apex_raw_warped":
        warped = warp_landmarks_to_box(apex_landmarks_raw, shared_box, image_size)
        if warped is not None:
            return warped, "apex_raw_warped"

    if landmark_mode in {"apex_raw_warped", "apex_face_mtcnn"}:
        _, face_landmarks = base.detect_primary_face(mtcnn, Image.fromarray(apex_face_rgb))
        if face_landmarks is not None:
            return base.clamp_landmarks(face_landmarks), "apex_face_mtcnn"

    _, raw_landmarks = base.detect_primary_face(mtcnn, Image.fromarray(apex_rgb))
    warped = warp_landmarks_to_box(raw_landmarks, shared_box, image_size)
    if warped is not None:
        return warped, "apex_raw_refallback_warped"

    return base.CANONICAL_LANDMARKS.copy(), "canonical_fallback"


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

    shared_box = shared_box_from_mode(args.shared_box_mode, onset_box, apex_box)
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

    landmarks, landmark_source = resolve_landmarks(
        mtcnn=mtcnn,
        apex_rgb=apex_rgb,
        apex_face_rgb=apex_face,
        apex_landmarks_raw=apex_landmarks,
        shared_box=shared_box,
        image_size=args.image_size,
        landmark_mode=args.landmark_mode,
    )
    au_mask = build_surprise_mask(
        landmarks=landmarks,
        image_size=args.image_size,
        eye_radius_x=args.eye_radius_x,
        eye_radius_y=args.eye_radius_y,
        mouth_radius_y=args.mouth_radius_y,
        blur_kernel=args.mask_blur_kernel,
        args=args,
    )
    guided_flow_image, weight_map = apply_balanced_event_guidance(
        raw_flow=flow_result["raw_flow"],
        raw_magnitude=flow_result["raw_magnitude"],
        stats=flow_result["stats"],
        density_map=aligned_density,
        au_mask=au_mask,
        alpha=args.alpha,
        beta=args.beta,
        weight_clip_min=args.weight_clip_min,
        weight_clip_max=args.weight_clip_max,
        outside_threshold=args.outside_threshold,
        mean_target=args.mean_target,
    )

    flow_output_path = flow_dir / sample.flow_output_name
    Image.fromarray(guided_flow_image).save(flow_output_path)

    sample_debug_dir = debug_root / sample.subject / sample.filename
    base.save_debug_outputs(
        debug_dir=sample_debug_dir,
        onset_face_rgb=onset_face,
        apex_face_rgb=apex_face,
        density_map=aligned_density,
        au_mask=au_mask,
        weight_map=weight_map,
        base_flow_image=base_flow_image,
        guided_flow_image=guided_flow_image,
        viz_scale=args.viz_scale,
    )
    Image.fromarray(render_landmark_overlay(apex_face, landmarks)).save(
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
    payload["outside_threshold"] = args.outside_threshold
    payload["mean_target"] = args.mean_target
    payload["mask_builder"] = "shared_box_surprise_proxy_v1"
    payload["mask_notes"] = (
        "Proxy mask emphasizes brow raise, upper-eyelid lift, glabella bridge, "
        "mouth opening and jaw-drop areas under the same shared 28x28 warp."
    )
    payload["guidance_formula"] = (
        "W_raw = M * (1 + alpha * D) + (1 - M) * max(w_min, 1 - beta * relu(D - tau)); "
        "W = clip(W_raw * mean_target / mean(W_raw), w_clip_min, w_clip_max)"
    )
    payload["brow_height_scale"] = args.brow_height_scale
    payload["brow_width_scale"] = args.brow_width_scale
    payload["eyelid_width_scale"] = args.eyelid_width_scale
    payload["eyelid_height_scale"] = args.eyelid_height_scale
    payload["mouth_open_width_scale"] = args.mouth_open_width_scale
    payload["mouth_open_height_scale"] = args.mouth_open_height_scale
    payload["jaw_drop_height_scale"] = args.jaw_drop_height_scale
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
