from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import event_guided_shared_box_surprise_v1 as v1  # noqa: E402
import event_guided_shared_box_surprise_v2 as v2  # noqa: E402


base = v2.base
DEFAULT_OUTPUT_ROOT = Path(r"D:\path1\outputs\samm_event_guided_shared_box_positive_v5")
DEFAULT_ALPHA = 0.95
DEFAULT_BETA = 0.22
DEFAULT_WEIGHT_CLIP_MIN = 0.78
DEFAULT_WEIGHT_CLIP_MAX = 1.75
DEFAULT_MEAN_TARGET = 1.04
DEFAULT_OUTSIDE_THRESHOLD = 0.88

DEFAULT_POSITIVE_MEAN_TARGET_BOOST = 0.06
DEFAULT_INNER_FACE_MIN_WEIGHT = 0.94
DEFAULT_INNER_FACE_BETA = 0.05
DEFAULT_POSITIVE_DETAIL_BLUR_KERNEL = 3
DEFAULT_POSITIVE_DETAIL_THRESHOLD = 0.08
DEFAULT_POSITIVE_RESIDUAL_SCALE = 0.55

DEFAULT_CORNER_ALPHA_BOOST = 1.30
DEFAULT_CHEEK_ALPHA_BOOST = 1.05
DEFAULT_NASOLABIAL_ALPHA_BOOST = 0.60
DEFAULT_UPPER_LIP_ALPHA_BOOST = 0.42

DEFAULT_SMILE_CORNER_WIDTH_SCALE = 0.92
DEFAULT_SMILE_CORNER_HEIGHT_SCALE = 1.08
DEFAULT_CHEEK_WIDTH_SCALE = 1.10
DEFAULT_CHEEK_HEIGHT_SCALE = 1.22
DEFAULT_NASOLABIAL_WIDTH_SCALE = 0.82
DEFAULT_UPPER_LIP_WIDTH_SCALE = 0.72
DEFAULT_UPPER_LIP_HEIGHT_SCALE = 0.42

DEFAULT_CORNER_OUTWARD_MIX = 0.66
DEFAULT_CORNER_UPWARD_MIX = 0.92

DEFAULT_POSITIVE_GATE_THRESHOLD = 0.20
DEFAULT_POSITIVE_GATE_WIDTH = 0.18
DEFAULT_POSITIVE_SIDE_STRENGTH_MIX = 0.78
DEFAULT_POSITIVE_BILATERAL_MIX = 0.30
DEFAULT_POSITIVE_SIDE_DETAIL_MIX = 0.85
DEFAULT_POSITIVE_LATERAL_ADVANTAGE_MIX = 0.22
DEFAULT_POSITIVE_CENTER_PENALTY_MIX = 0.85
DEFAULT_POSITIVE_CENTER_PENALTY_BIAS = 0.00
DEFAULT_POSITIVE_CENTRAL_SCALE = 0.45
DEFAULT_RESIDUAL_CENTRAL_SCALE = 0.35
DEFAULT_DRIVE_CORNER_MIX = 0.48
DEFAULT_DRIVE_CHEEK_MIX = 0.34
DEFAULT_DRIVE_DETAIL_MIX = 0.30
DEFAULT_DISGUST_PENALTY_MIX = 0.42
DEFAULT_DISGUST_FOLD_EXCESS_MIX = 0.75
DEFAULT_DISGUST_LIP_EXCESS_MIX = 0.50
DEFAULT_DISGUST_CHEEK_EXCESS_MIX = 0.22
DEFAULT_CORNER_PRESENCE_MIX = 0.18
DEFAULT_CORNER_PRESENCE_THRESHOLD = 0.14
DEFAULT_LATERAL_ALIGNMENT_MIX = 0.24
DEFAULT_LATERAL_ALIGNMENT_THRESHOLD = 0.57
DEFAULT_ALIGNMENT_SHORTFALL_MIX = 0.80


def option_provided(argv: List[str], flag: str) -> bool:
    return flag in argv


def parse_args() -> argparse.Namespace:
    original_argv = sys.argv[:]
    custom_parser = argparse.ArgumentParser(add_help=False)
    custom_parser.add_argument(
        "--positive-mean-target-boost",
        type=float,
        default=DEFAULT_POSITIVE_MEAN_TARGET_BOOST,
    )
    custom_parser.add_argument(
        "--inner-face-min-weight",
        type=float,
        default=DEFAULT_INNER_FACE_MIN_WEIGHT,
    )
    custom_parser.add_argument("--inner-face-beta", type=float, default=DEFAULT_INNER_FACE_BETA)
    custom_parser.add_argument(
        "--positive-detail-blur-kernel",
        type=int,
        default=DEFAULT_POSITIVE_DETAIL_BLUR_KERNEL,
    )
    custom_parser.add_argument(
        "--positive-detail-threshold",
        type=float,
        default=DEFAULT_POSITIVE_DETAIL_THRESHOLD,
    )
    custom_parser.add_argument(
        "--positive-residual-scale",
        type=float,
        default=DEFAULT_POSITIVE_RESIDUAL_SCALE,
    )
    custom_parser.add_argument(
        "--corner-alpha-boost",
        type=float,
        default=DEFAULT_CORNER_ALPHA_BOOST,
    )
    custom_parser.add_argument(
        "--cheek-alpha-boost",
        type=float,
        default=DEFAULT_CHEEK_ALPHA_BOOST,
    )
    custom_parser.add_argument(
        "--nasolabial-alpha-boost",
        type=float,
        default=DEFAULT_NASOLABIAL_ALPHA_BOOST,
    )
    custom_parser.add_argument(
        "--upper-lip-alpha-boost",
        type=float,
        default=DEFAULT_UPPER_LIP_ALPHA_BOOST,
    )
    custom_parser.add_argument(
        "--smile-corner-width-scale",
        type=float,
        default=DEFAULT_SMILE_CORNER_WIDTH_SCALE,
    )
    custom_parser.add_argument(
        "--smile-corner-height-scale",
        type=float,
        default=DEFAULT_SMILE_CORNER_HEIGHT_SCALE,
    )
    custom_parser.add_argument(
        "--cheek-width-scale",
        type=float,
        default=DEFAULT_CHEEK_WIDTH_SCALE,
    )
    custom_parser.add_argument(
        "--cheek-height-scale",
        type=float,
        default=DEFAULT_CHEEK_HEIGHT_SCALE,
    )
    custom_parser.add_argument(
        "--nasolabial-width-scale",
        type=float,
        default=DEFAULT_NASOLABIAL_WIDTH_SCALE,
    )
    custom_parser.add_argument(
        "--upper-lip-width-scale",
        type=float,
        default=DEFAULT_UPPER_LIP_WIDTH_SCALE,
    )
    custom_parser.add_argument(
        "--upper-lip-height-scale",
        type=float,
        default=DEFAULT_UPPER_LIP_HEIGHT_SCALE,
    )
    custom_parser.add_argument(
        "--corner-outward-mix",
        type=float,
        default=DEFAULT_CORNER_OUTWARD_MIX,
    )
    custom_parser.add_argument(
        "--corner-upward-mix",
        type=float,
        default=DEFAULT_CORNER_UPWARD_MIX,
    )
    custom_parser.add_argument(
        "--positive-gate-threshold",
        type=float,
        default=DEFAULT_POSITIVE_GATE_THRESHOLD,
    )
    custom_parser.add_argument(
        "--positive-gate-width",
        type=float,
        default=DEFAULT_POSITIVE_GATE_WIDTH,
    )
    custom_parser.add_argument(
        "--positive-side-strength-mix",
        type=float,
        default=DEFAULT_POSITIVE_SIDE_STRENGTH_MIX,
    )
    custom_parser.add_argument(
        "--positive-bilateral-mix",
        type=float,
        default=DEFAULT_POSITIVE_BILATERAL_MIX,
    )
    custom_parser.add_argument(
        "--positive-side-detail-mix",
        type=float,
        default=DEFAULT_POSITIVE_SIDE_DETAIL_MIX,
    )
    custom_parser.add_argument(
        "--positive-lateral-advantage-mix",
        type=float,
        default=DEFAULT_POSITIVE_LATERAL_ADVANTAGE_MIX,
    )
    custom_parser.add_argument(
        "--positive-center-penalty-mix",
        type=float,
        default=DEFAULT_POSITIVE_CENTER_PENALTY_MIX,
    )
    custom_parser.add_argument(
        "--positive-center-penalty-bias",
        type=float,
        default=DEFAULT_POSITIVE_CENTER_PENALTY_BIAS,
    )
    custom_parser.add_argument(
        "--positive-central-scale",
        type=float,
        default=DEFAULT_POSITIVE_CENTRAL_SCALE,
    )
    custom_parser.add_argument(
        "--residual-central-scale",
        type=float,
        default=DEFAULT_RESIDUAL_CENTRAL_SCALE,
    )
    custom_parser.add_argument(
        "--drive-corner-mix",
        type=float,
        default=DEFAULT_DRIVE_CORNER_MIX,
    )
    custom_parser.add_argument(
        "--drive-cheek-mix",
        type=float,
        default=DEFAULT_DRIVE_CHEEK_MIX,
    )
    custom_parser.add_argument(
        "--drive-detail-mix",
        type=float,
        default=DEFAULT_DRIVE_DETAIL_MIX,
    )
    custom_parser.add_argument(
        "--disgust-penalty-mix",
        type=float,
        default=DEFAULT_DISGUST_PENALTY_MIX,
    )
    custom_parser.add_argument(
        "--disgust-fold-excess-mix",
        type=float,
        default=DEFAULT_DISGUST_FOLD_EXCESS_MIX,
    )
    custom_parser.add_argument(
        "--disgust-lip-excess-mix",
        type=float,
        default=DEFAULT_DISGUST_LIP_EXCESS_MIX,
    )
    custom_parser.add_argument(
        "--disgust-cheek-excess-mix",
        type=float,
        default=DEFAULT_DISGUST_CHEEK_EXCESS_MIX,
    )
    custom_parser.add_argument(
        "--corner-presence-mix",
        type=float,
        default=DEFAULT_CORNER_PRESENCE_MIX,
    )
    custom_parser.add_argument(
        "--corner-presence-threshold",
        type=float,
        default=DEFAULT_CORNER_PRESENCE_THRESHOLD,
    )
    custom_parser.add_argument(
        "--lateral-alignment-mix",
        type=float,
        default=DEFAULT_LATERAL_ALIGNMENT_MIX,
    )
    custom_parser.add_argument(
        "--lateral-alignment-threshold",
        type=float,
        default=DEFAULT_LATERAL_ALIGNMENT_THRESHOLD,
    )
    custom_parser.add_argument(
        "--alignment-shortfall-mix",
        type=float,
        default=DEFAULT_ALIGNMENT_SHORTFALL_MIX,
    )
    custom_args, remaining = custom_parser.parse_known_args(original_argv[1:])

    try:
        sys.argv = [original_argv[0]] + remaining
        args = v2.parse_args()
    finally:
        sys.argv = original_argv

    if not option_provided(original_argv[1:], "--output-root"):
        args.output_root = DEFAULT_OUTPUT_ROOT
    if not option_provided(original_argv[1:], "--alpha"):
        args.alpha = DEFAULT_ALPHA
    if not option_provided(original_argv[1:], "--beta"):
        args.beta = DEFAULT_BETA
    if not option_provided(original_argv[1:], "--weight-clip-min"):
        args.weight_clip_min = DEFAULT_WEIGHT_CLIP_MIN
    if not option_provided(original_argv[1:], "--weight-clip-max"):
        args.weight_clip_max = DEFAULT_WEIGHT_CLIP_MAX
    if not option_provided(original_argv[1:], "--mean-target"):
        args.mean_target = DEFAULT_MEAN_TARGET
    if not option_provided(original_argv[1:], "--outside-threshold"):
        args.outside_threshold = DEFAULT_OUTSIDE_THRESHOLD

    args.positive_mean_target_boost = custom_args.positive_mean_target_boost
    args.inner_face_min_weight = custom_args.inner_face_min_weight
    args.inner_face_beta = custom_args.inner_face_beta
    args.positive_detail_blur_kernel = custom_args.positive_detail_blur_kernel
    args.positive_detail_threshold = custom_args.positive_detail_threshold
    args.positive_residual_scale = custom_args.positive_residual_scale
    args.corner_alpha_boost = custom_args.corner_alpha_boost
    args.cheek_alpha_boost = custom_args.cheek_alpha_boost
    args.nasolabial_alpha_boost = custom_args.nasolabial_alpha_boost
    args.upper_lip_alpha_boost = custom_args.upper_lip_alpha_boost
    args.smile_corner_width_scale = custom_args.smile_corner_width_scale
    args.smile_corner_height_scale = custom_args.smile_corner_height_scale
    args.cheek_width_scale = custom_args.cheek_width_scale
    args.cheek_height_scale = custom_args.cheek_height_scale
    args.nasolabial_width_scale = custom_args.nasolabial_width_scale
    args.upper_lip_width_scale = custom_args.upper_lip_width_scale
    args.upper_lip_height_scale = custom_args.upper_lip_height_scale
    args.corner_outward_mix = custom_args.corner_outward_mix
    args.corner_upward_mix = custom_args.corner_upward_mix
    args.positive_gate_threshold = custom_args.positive_gate_threshold
    args.positive_gate_width = custom_args.positive_gate_width
    args.positive_side_strength_mix = custom_args.positive_side_strength_mix
    args.positive_bilateral_mix = custom_args.positive_bilateral_mix
    args.positive_side_detail_mix = custom_args.positive_side_detail_mix
    args.positive_lateral_advantage_mix = custom_args.positive_lateral_advantage_mix
    args.positive_center_penalty_mix = custom_args.positive_center_penalty_mix
    args.positive_center_penalty_bias = custom_args.positive_center_penalty_bias
    args.positive_central_scale = custom_args.positive_central_scale
    args.residual_central_scale = custom_args.residual_central_scale
    args.drive_corner_mix = custom_args.drive_corner_mix
    args.drive_cheek_mix = custom_args.drive_cheek_mix
    args.drive_detail_mix = custom_args.drive_detail_mix
    args.disgust_penalty_mix = custom_args.disgust_penalty_mix
    args.disgust_fold_excess_mix = custom_args.disgust_fold_excess_mix
    args.disgust_lip_excess_mix = custom_args.disgust_lip_excess_mix
    args.disgust_cheek_excess_mix = custom_args.disgust_cheek_excess_mix
    args.corner_presence_mix = custom_args.corner_presence_mix
    args.corner_presence_threshold = custom_args.corner_presence_threshold
    args.lateral_alignment_mix = custom_args.lateral_alignment_mix
    args.lateral_alignment_threshold = custom_args.lateral_alignment_threshold
    args.alignment_shortfall_mix = custom_args.alignment_shortfall_mix
    return args


def segment_quad(
    mask: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    half_width: float,
) -> None:
    direction = v1.normalize_vector(end - start, np.array([1.0, 0.0], dtype=np.float32))
    normal = np.array([-direction[1], direction[0]], dtype=np.float32)
    points = [
        start + normal * half_width,
        end + normal * half_width,
        end - normal * half_width,
        start - normal * half_width,
    ]
    cv2.fillConvexPoly(mask, v1.polygon_from_points(points), color=1.0)


def fill_positive_corner_region(
    mask: np.ndarray,
    center: np.ndarray,
    tangent: np.ndarray,
    up: np.ndarray,
    side: float,
    eye_radius_x: int,
    mouth_radius_y: int,
    args: argparse.Namespace,
) -> None:
    outward = tangent * side
    shifted = (
        center
        + up * max(1.0, mouth_radius_y * 0.72)
        + outward * max(0.6, eye_radius_x * 0.32)
    )
    rx = max(2, int(round(eye_radius_x * args.smile_corner_width_scale)))
    ry = max(2, int(round(mouth_radius_y * args.smile_corner_height_scale)))
    angle = float(np.degrees(np.arctan2(tangent[1], tangent[0])))
    cv2.ellipse(
        mask,
        center=(int(round(shifted[0])), int(round(shifted[1]))),
        axes=(rx, ry),
        angle=angle,
        startAngle=0,
        endAngle=360,
        color=1.0,
        thickness=-1,
    )


def fill_positive_cheek_region(
    mask: np.ndarray,
    eye: np.ndarray,
    mouth_corner: np.ndarray,
    tangent: np.ndarray,
    up: np.ndarray,
    side: float,
    eye_radius_x: int,
    eye_radius_y: int,
    args: argparse.Namespace,
) -> None:
    outward = tangent * side
    cheek_center = (
        eye * 0.52
        + mouth_corner * 0.48
        + up * max(0.7, eye_radius_y * 0.55)
        + outward * max(0.7, eye_radius_x * 0.42)
    )
    cheek_axis = v1.normalize_vector(eye - mouth_corner, up)
    angle = float(np.degrees(np.arctan2(cheek_axis[1], cheek_axis[0])))
    rx = max(2, int(round(eye_radius_x * args.cheek_width_scale)))
    ry = max(2, int(round(eye_radius_y * args.cheek_height_scale)))
    cv2.ellipse(
        mask,
        center=(int(round(cheek_center[0])), int(round(cheek_center[1]))),
        axes=(rx, ry),
        angle=angle,
        startAngle=0,
        endAngle=360,
        color=1.0,
        thickness=-1,
    )


def fill_nasolabial_region(
    mask: np.ndarray,
    nose_anchor: np.ndarray,
    mouth_corner: np.ndarray,
    up: np.ndarray,
    eye_radius_x: int,
    args: argparse.Namespace,
) -> None:
    start = nose_anchor + up * 0.3
    end = mouth_corner + up * 1.0
    half_width = max(1.0, eye_radius_x * 0.28 * args.nasolabial_width_scale)
    segment_quad(mask, start=start, end=end, half_width=half_width)


def fill_upper_lip_band(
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
    center = mouth_mid + up * max(0.9, mouth_radius_y * 0.78)
    rx = max(
        2,
        int(
            round(
                max(eye_radius_x, float(np.linalg.norm(mouth_right - mouth_left)) * 0.45)
                * args.upper_lip_width_scale
            )
        ),
    )
    ry = max(1, int(round(mouth_radius_y * args.upper_lip_height_scale)))
    angle = float(np.degrees(np.arctan2(tangent[1], tangent[0])))
    cv2.ellipse(
        mask,
        center=(int(round(center[0])), int(round(center[1]))),
        axes=(rx, ry),
        angle=angle,
        startAngle=0,
        endAngle=360,
        color=1.0,
        thickness=-1,
    )


def blur_and_clip(mask: np.ndarray, kernel: int) -> np.ndarray:
    kernel = base.odd_kernel(kernel)
    result = np.asarray(mask, dtype=np.float32)
    if kernel > 1:
        result = cv2.GaussianBlur(result, (kernel, kernel), 0)
    return np.clip(result, 0.0, 1.0)


def build_positive_masks(
    landmarks: np.ndarray,
    image_size: int,
    eye_radius_x: int,
    eye_radius_y: int,
    mouth_radius_y: int,
    blur_kernel: int,
    args: argparse.Namespace,
) -> Dict[str, np.ndarray]:
    landmarks = np.asarray(landmarks, dtype=np.float32)
    left_eye, right_eye, nose, mouth_left, mouth_right = landmarks
    tangent = v1.normalize_vector(right_eye - left_eye, np.array([1.0, 0.0], dtype=np.float32))
    mouth_mid = (mouth_left + mouth_right) / 2.0
    up = v1.normalize_vector(nose - mouth_mid, np.array([0.0, -1.0], dtype=np.float32))
    down = -up

    left_corner = np.zeros((image_size, image_size), dtype=np.float32)
    right_corner = np.zeros((image_size, image_size), dtype=np.float32)
    left_cheek = np.zeros((image_size, image_size), dtype=np.float32)
    right_cheek = np.zeros((image_size, image_size), dtype=np.float32)
    left_fold = np.zeros((image_size, image_size), dtype=np.float32)
    right_fold = np.zeros((image_size, image_size), dtype=np.float32)
    upper_lip = np.zeros((image_size, image_size), dtype=np.float32)

    fill_positive_corner_region(
        mask=left_corner,
        center=mouth_left,
        tangent=tangent,
        up=up,
        side=-1.0,
        eye_radius_x=eye_radius_x,
        mouth_radius_y=mouth_radius_y,
        args=args,
    )
    fill_positive_corner_region(
        mask=right_corner,
        center=mouth_right,
        tangent=tangent,
        up=up,
        side=1.0,
        eye_radius_x=eye_radius_x,
        mouth_radius_y=mouth_radius_y,
        args=args,
    )
    fill_positive_cheek_region(
        mask=left_cheek,
        eye=left_eye,
        mouth_corner=mouth_left,
        tangent=tangent,
        up=up,
        side=-1.0,
        eye_radius_x=eye_radius_x,
        eye_radius_y=eye_radius_y,
        args=args,
    )
    fill_positive_cheek_region(
        mask=right_cheek,
        eye=right_eye,
        mouth_corner=mouth_right,
        tangent=tangent,
        up=up,
        side=1.0,
        eye_radius_x=eye_radius_x,
        eye_radius_y=eye_radius_y,
        args=args,
    )

    nose_left = nose - tangent * max(1.0, eye_radius_x * 0.55)
    nose_right = nose + tangent * max(1.0, eye_radius_x * 0.55)
    fill_nasolabial_region(
        mask=left_fold,
        nose_anchor=nose_left,
        mouth_corner=mouth_left,
        up=up,
        eye_radius_x=eye_radius_x,
        args=args,
    )
    fill_nasolabial_region(
        mask=right_fold,
        nose_anchor=nose_right,
        mouth_corner=mouth_right,
        up=up,
        eye_radius_x=eye_radius_x,
        args=args,
    )
    fill_upper_lip_band(
        mask=upper_lip,
        mouth_left=mouth_left,
        mouth_right=mouth_right,
        tangent=tangent,
        up=up,
        eye_radius_x=eye_radius_x,
        mouth_radius_y=mouth_radius_y,
        args=args,
    )

    face_support = v2.build_expanded_face_support(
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

    yy, xx = np.mgrid[0:image_size, 0:image_size].astype(np.float32)
    coords = np.stack([xx, yy], axis=-1)
    mouth_anchor = mouth_mid + up * max(0.2, mouth_radius_y * 0.15)
    central_limit_distance = max(1.0, mouth_radius_y * 0.70)
    cheek_limit_distance = max(2.0, mouth_radius_y * 1.25 + eye_radius_y * 0.45)
    central_cut = (np.sum((coords - mouth_anchor) * down, axis=2) <= central_limit_distance).astype(
        np.float32
    )
    cheek_cut = (np.sum((coords - mouth_mid) * down, axis=2) <= cheek_limit_distance).astype(
        np.float32
    )
    central_cut = blur_and_clip(central_cut, blur_kernel)
    cheek_cut = blur_and_clip(cheek_cut, blur_kernel)

    for key, mask in {
        "left_corner": left_corner,
        "right_corner": right_corner,
        "left_cheek": left_cheek,
        "right_cheek": right_cheek,
        "left_fold": left_fold,
        "right_fold": right_fold,
        "upper_lip": upper_lip,
    }.items():
        support_cut = central_cut if key in {"left_fold", "right_fold", "upper_lip"} else cheek_cut
        blurred = blur_and_clip(mask * face_support * support_cut, blur_kernel)
        if key == "left_corner":
            left_corner = blurred
        elif key == "right_corner":
            right_corner = blurred
        elif key == "left_cheek":
            left_cheek = blurred
        elif key == "right_cheek":
            right_cheek = blurred
        elif key == "left_fold":
            left_fold = blurred
        elif key == "right_fold":
            right_fold = blurred
        else:
            upper_lip = blurred

    corner_mask = np.clip(np.maximum(left_corner, right_corner), 0.0, 1.0)
    cheek_mask = np.clip(np.maximum(left_cheek, right_cheek), 0.0, 1.0)
    fold_mask = np.clip(np.maximum(left_fold, right_fold), 0.0, 1.0)
    lateral_mask = np.clip(np.maximum(corner_mask, cheek_mask), 0.0, 1.0)
    central_mask = np.clip(np.maximum(fold_mask, upper_lip), 0.0, 1.0)
    positive_mask = np.clip(
        np.maximum.reduce([lateral_mask, central_mask]),
        0.0,
        1.0,
    )

    return {
        "left_corner": left_corner,
        "right_corner": right_corner,
        "corner": corner_mask,
        "left_cheek": left_cheek,
        "right_cheek": right_cheek,
        "cheek": cheek_mask,
        "left_fold": left_fold,
        "right_fold": right_fold,
        "fold": fold_mask,
        "upper_lip": upper_lip,
        "lateral": lateral_mask,
        "central": central_mask,
        "positive": positive_mask,
        "face_support": face_support,
        "central_cut": central_cut,
        "cheek_cut": cheek_cut,
        "tangent": tangent,
        "up": up,
    }


def compute_detail_map(density_map: np.ndarray, blur_kernel: int) -> np.ndarray:
    kernel = base.odd_kernel(blur_kernel)
    density = np.asarray(density_map, dtype=np.float32)
    if kernel > 1:
        smooth = cv2.GaussianBlur(density, (kernel, kernel), 0)
    else:
        smooth = density
    detail = np.maximum(density - smooth, 0.0)
    detail -= detail.min()
    max_value = float(detail.max())
    if max_value > 0:
        detail /= max_value
    return detail


def gate_linear(value: float, threshold: float, width: float) -> float:
    width = max(float(width), 1e-6)
    return float(np.clip((float(value) - float(threshold)) / width, 0.0, 1.0))


def build_positive_prior_field(
    masks: Dict[str, np.ndarray],
    tangent: np.ndarray,
    up: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    left_dir = v1.normalize_vector(
        (-tangent * args.corner_outward_mix) + (up * args.corner_upward_mix),
        up,
    )
    right_dir = v1.normalize_vector(
        (tangent * args.corner_outward_mix) + (up * args.corner_upward_mix),
        up,
    )
    center_dir = v1.normalize_vector(up, up)

    field_x = (
        masks["left_corner"] * left_dir[0]
        + masks["right_corner"] * right_dir[0]
        + masks["left_cheek"] * left_dir[0]
        + masks["right_cheek"] * right_dir[0]
        + masks["left_fold"] * center_dir[0]
        + masks["right_fold"] * center_dir[0]
        + masks["upper_lip"] * center_dir[0]
    )
    field_y = (
        masks["left_corner"] * left_dir[1]
        + masks["right_corner"] * right_dir[1]
        + masks["left_cheek"] * left_dir[1]
        + masks["right_cheek"] * right_dir[1]
        + masks["left_fold"] * center_dir[1]
        + masks["right_fold"] * center_dir[1]
        + masks["upper_lip"] * center_dir[1]
    )
    field = np.stack([field_x, field_y], axis=-1).astype(np.float32)
    norm = np.linalg.norm(field, axis=2, keepdims=True)
    field = field / np.maximum(norm, 1e-6)
    return field


def compute_positive_gate_metrics(
    density_map: np.ndarray,
    detail_map: np.ndarray,
    positive_masks: Dict[str, np.ndarray],
    lateral_alignment_map: np.ndarray,
    args: argparse.Namespace,
) -> Dict[str, float]:
    left_corner_score = v2.weighted_mean(density_map, positive_masks["left_corner"])
    right_corner_score = v2.weighted_mean(density_map, positive_masks["right_corner"])
    left_cheek_score = v2.weighted_mean(density_map, positive_masks["left_cheek"])
    right_cheek_score = v2.weighted_mean(density_map, positive_masks["right_cheek"])
    left_fold_score = v2.weighted_mean(density_map, positive_masks["left_fold"])
    right_fold_score = v2.weighted_mean(density_map, positive_masks["right_fold"])
    upper_lip_score = v2.weighted_mean(density_map, positive_masks["upper_lip"])

    left_corner_detail = v2.weighted_mean(detail_map, positive_masks["left_corner"])
    right_corner_detail = v2.weighted_mean(detail_map, positive_masks["right_corner"])
    left_cheek_detail = v2.weighted_mean(detail_map, positive_masks["left_cheek"])
    right_cheek_detail = v2.weighted_mean(detail_map, positive_masks["right_cheek"])
    corner_alignment = v2.weighted_mean(lateral_alignment_map, positive_masks["corner"])
    cheek_alignment = v2.weighted_mean(lateral_alignment_map, positive_masks["cheek"])

    left_side_strength = float(np.sqrt(max(left_corner_score, 0.0) * max(left_cheek_score, 0.0)))
    right_side_strength = float(
        np.sqrt(max(right_corner_score, 0.0) * max(right_cheek_score, 0.0))
    )
    left_side_detail = float(np.sqrt(max(left_corner_detail, 0.0) * max(left_cheek_detail, 0.0)))
    right_side_detail = float(
        np.sqrt(max(right_corner_detail, 0.0) * max(right_cheek_detail, 0.0))
    )

    best_side_strength = max(left_side_strength, right_side_strength)
    bilateral_strength = min(left_side_strength, right_side_strength)
    best_side_detail = max(left_side_detail, right_side_detail)
    corner_presence = max(left_corner_score, right_corner_score)
    corner_presence_bonus = max(0.0, corner_presence - args.corner_presence_threshold)
    lateral_alignment = 0.58 * corner_alignment + 0.42 * cheek_alignment
    alignment_bonus = max(0.0, lateral_alignment - args.lateral_alignment_threshold)
    alignment_shortfall = max(0.0, args.lateral_alignment_threshold - lateral_alignment)
    lateral_advantage = (
        max(0.0, max(left_cheek_score, right_cheek_score) - 0.82 * max(left_fold_score, right_fold_score))
        + max(
            0.0,
            max(left_corner_score, right_corner_score) - 0.82 * upper_lip_score,
        )
    )
    center_penalty = max(
        0.0,
        0.68 * (max(left_fold_score, right_fold_score) + upper_lip_score)
        - 0.92 * (max(left_corner_score, right_corner_score) + max(left_cheek_score, right_cheek_score))
        - args.positive_center_penalty_bias,
    )
    fold_excess = max(
        0.0,
        max(left_fold_score, right_fold_score) - 0.96 * corner_presence,
    )
    lip_excess = max(0.0, upper_lip_score - 0.98 * corner_presence)
    cheek_excess = max(
        0.0,
        max(left_cheek_score, right_cheek_score) - 1.18 * corner_presence,
    )
    disgust_penalty_base = (
        args.disgust_fold_excess_mix * fold_excess
        + args.disgust_lip_excess_mix * lip_excess
        + args.disgust_cheek_excess_mix * cheek_excess
    )
    disgust_penalty = args.disgust_penalty_mix * disgust_penalty_base * (
        0.35 + args.alignment_shortfall_mix * alignment_shortfall
    )
    gate_raw_base = (
        args.positive_side_strength_mix * best_side_strength
        + args.positive_bilateral_mix * bilateral_strength
        + args.positive_side_detail_mix * best_side_detail
        + args.positive_lateral_advantage_mix * lateral_advantage
        - args.positive_center_penalty_mix * center_penalty
    )
    gate_raw = (
        gate_raw_base
        + args.corner_presence_mix * corner_presence_bonus
        + args.lateral_alignment_mix * alignment_bonus
        - disgust_penalty
    )
    positive_gate = gate_linear(
        gate_raw,
        threshold=args.positive_gate_threshold,
        width=args.positive_gate_width,
    )
    return {
        "left_corner_score": float(left_corner_score),
        "right_corner_score": float(right_corner_score),
        "left_cheek_score": float(left_cheek_score),
        "right_cheek_score": float(right_cheek_score),
        "left_fold_score": float(left_fold_score),
        "right_fold_score": float(right_fold_score),
        "upper_lip_score": float(upper_lip_score),
        "left_corner_detail": float(left_corner_detail),
        "right_corner_detail": float(right_corner_detail),
        "left_cheek_detail": float(left_cheek_detail),
        "right_cheek_detail": float(right_cheek_detail),
        "left_side_strength": float(left_side_strength),
        "right_side_strength": float(right_side_strength),
        "bilateral_strength": float(bilateral_strength),
        "best_side_strength": float(best_side_strength),
        "left_side_detail": float(left_side_detail),
        "right_side_detail": float(right_side_detail),
        "best_side_detail": float(best_side_detail),
        "corner_presence": float(corner_presence),
        "corner_presence_bonus": float(corner_presence_bonus),
        "corner_alignment": float(corner_alignment),
        "cheek_alignment": float(cheek_alignment),
        "lateral_alignment": float(lateral_alignment),
        "alignment_bonus": float(alignment_bonus),
        "alignment_shortfall": float(alignment_shortfall),
        "lateral_advantage": float(lateral_advantage),
        "center_penalty": float(center_penalty),
        "fold_excess": float(fold_excess),
        "lip_excess": float(lip_excess),
        "cheek_excess": float(cheek_excess),
        "disgust_penalty_base": float(disgust_penalty_base),
        "disgust_penalty": float(disgust_penalty),
        "gate_raw_base": float(gate_raw_base),
        "gate_raw": float(gate_raw),
        "positive_gate": float(positive_gate),
    }


def apply_positive_event_guidance(
    raw_flow: np.ndarray,
    raw_magnitude: np.ndarray,
    stats: Dict[str, float],
    density_map: np.ndarray,
    detail_map: np.ndarray,
    upper_mask: np.ndarray,
    lower_mask: np.ndarray,
    surprise_mask: np.ndarray,
    positive_masks: Dict[str, np.ndarray],
    alpha: float,
    beta: float,
    weight_clip_min: float,
    weight_clip_max: float,
    outside_threshold: float,
    mean_target: float,
    mean_target_boost: float,
    positive_mean_target_boost: float,
    upper_alpha_boost: float,
    lower_alpha_base: float,
    lower_alpha_boost: float,
    corner_alpha_boost: float,
    cheek_alpha_boost: float,
    nasolabial_alpha_boost: float,
    upper_lip_alpha_boost: float,
    inner_face_min_weight: float,
    inner_face_beta: float,
    positive_residual_scale: float,
    positive_detail_threshold: float,
    positive_prior_field: np.ndarray,
    positive_gate_threshold: float,
    positive_gate_width: float,
    positive_side_strength_mix: float,
    positive_bilateral_mix: float,
    positive_side_detail_mix: float,
    positive_lateral_advantage_mix: float,
    positive_center_penalty_mix: float,
    positive_center_penalty_bias: float,
    positive_central_scale: float,
    residual_central_scale: float,
    drive_corner_mix: float,
    drive_cheek_mix: float,
    drive_detail_mix: float,
    disgust_penalty_mix: float,
    disgust_fold_excess_mix: float,
    disgust_lip_excess_mix: float,
    disgust_cheek_excess_mix: float,
    corner_presence_mix: float,
    corner_presence_threshold: float,
    lateral_alignment_mix: float,
    lateral_alignment_threshold: float,
    alignment_shortfall_mix: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    corner_mask = positive_masks["corner"]
    cheek_mask = positive_masks["cheek"]
    fold_mask = positive_masks["fold"]
    upper_lip_mask = positive_masks["upper_lip"]
    lateral_mask = positive_masks["lateral"]
    central_mask = positive_masks["central"]
    positive_mask = positive_masks["positive"]
    face_support = positive_masks["face_support"]

    upper_score = v2.weighted_mean(density_map, upper_mask)
    lower_score = v2.weighted_mean(density_map, lower_mask)
    corner_score = v2.weighted_mean(density_map, corner_mask)
    cheek_score = v2.weighted_mean(density_map, cheek_mask)
    fold_score = v2.weighted_mean(density_map, fold_mask)
    lip_score = v2.weighted_mean(density_map, upper_lip_mask)
    positive_detail_score = v2.weighted_mean(detail_map, positive_mask)
    gate_args = argparse.Namespace(
        positive_gate_threshold=positive_gate_threshold,
        positive_gate_width=positive_gate_width,
        positive_side_strength_mix=positive_side_strength_mix,
        positive_bilateral_mix=positive_bilateral_mix,
        positive_side_detail_mix=positive_side_detail_mix,
        positive_lateral_advantage_mix=positive_lateral_advantage_mix,
        positive_center_penalty_mix=positive_center_penalty_mix,
        positive_center_penalty_bias=positive_center_penalty_bias,
        disgust_penalty_mix=disgust_penalty_mix,
        disgust_fold_excess_mix=disgust_fold_excess_mix,
        disgust_lip_excess_mix=disgust_lip_excess_mix,
        disgust_cheek_excess_mix=disgust_cheek_excess_mix,
        corner_presence_mix=corner_presence_mix,
        corner_presence_threshold=corner_presence_threshold,
        lateral_alignment_mix=lateral_alignment_mix,
        lateral_alignment_threshold=lateral_alignment_threshold,
        alignment_shortfall_mix=alignment_shortfall_mix,
    )
    magnitude_ref = max(
        float(np.percentile(raw_magnitude, 85)),
        float(raw_magnitude.mean() + raw_magnitude.std()),
        1e-6,
    )
    flow_unit = raw_flow / np.maximum(raw_magnitude[..., None], 1e-6)
    flow_confidence = np.clip(raw_magnitude / max(magnitude_ref, 1e-6), 0.0, 1.0)
    lateral_alignment_map = (
        np.clip(np.sum(flow_unit * positive_prior_field, axis=2), 0.0, 1.0) * flow_confidence
    ).astype(np.float32)
    gate_metrics = compute_positive_gate_metrics(
        density_map=density_map,
        detail_map=detail_map,
        positive_masks=positive_masks,
        lateral_alignment_map=lateral_alignment_map,
        args=gate_args,
    )
    positive_gate = gate_metrics["positive_gate"]
    central_gate = positive_gate * positive_central_scale

    positive_drive_base = np.clip(
        drive_corner_mix * corner_score
        + drive_cheek_mix * cheek_score
        + drive_detail_mix * positive_detail_score,
        0.0,
        1.2,
    )
    positive_drive = positive_drive_base * positive_gate
    upper_alpha = alpha * (1.0 + upper_alpha_boost * upper_score)
    lower_alpha = alpha * (lower_alpha_base + lower_alpha_boost * lower_score)
    corner_alpha = alpha * (0.95 + corner_alpha_boost * positive_drive)
    cheek_alpha = alpha * (0.78 + cheek_alpha_boost * positive_drive)
    fold_alpha = alpha * (0.72 + nasolabial_alpha_boost * positive_drive * positive_central_scale)
    lip_alpha = alpha * (0.65 + upper_lip_alpha_boost * positive_drive * positive_central_scale)

    target_mean = min(
        1.12,
        mean_target
        + mean_target_boost * max(0.0, upper_score - lower_score)
        + positive_mean_target_boost * positive_drive,
    )

    surprise_weight = upper_mask * upper_alpha + lower_mask * lower_alpha
    strict_positive_mask = np.clip(
        np.maximum(lateral_mask * positive_gate, central_mask * central_gate),
        0.0,
        1.0,
    )
    positive_weight = (
        corner_mask * corner_alpha * positive_gate
        + cheek_mask * cheek_alpha * positive_gate
        + fold_mask * fold_alpha * central_gate
        + upper_lip_mask * lip_alpha * central_gate
    )
    support_mask = np.clip(np.maximum(surprise_mask, strict_positive_mask), 0.0, 1.0)
    inner_face_region = np.clip(face_support - support_mask, 0.0, 1.0)

    outside_response = np.maximum(density_map - outside_threshold, 0.0)
    outside_weight = np.maximum(weight_clip_min, 1.0 - beta * outside_response)
    inner_face_weight = np.maximum(
        inner_face_min_weight,
        1.0 - inner_face_beta * outside_response * max(0.35, 1.0 - 0.75 * positive_gate),
    )
    inside_weight = 1.0 + density_map * (surprise_weight + positive_weight)
    weight_raw = (
        support_mask * inside_weight
        + inner_face_region * inner_face_weight
        + (1.0 - face_support) * outside_weight
    )

    raw_mean = float(weight_raw.mean())
    if raw_mean > 1e-6:
        weight_raw = weight_raw * (target_mean / raw_mean)
    weight_map = np.clip(weight_raw, weight_clip_min, weight_clip_max).astype(np.float32)

    residual_mask = np.clip(
        np.maximum(lateral_mask * positive_gate, central_mask * positive_gate * residual_central_scale),
        0.0,
        1.0,
    )
    residual_response = np.maximum(detail_map - positive_detail_threshold, 0.0) * residual_mask
    flow_confidence = np.clip(raw_magnitude / max(magnitude_ref, 1e-6), 0.0, 1.0)[..., None]
    residual_dir = flow_confidence * flow_unit + (1.0 - flow_confidence) * positive_prior_field
    residual_norm = np.linalg.norm(residual_dir, axis=2, keepdims=True)
    residual_dir = residual_dir / np.maximum(residual_norm, 1e-6)
    residual_map = (
        positive_residual_scale * positive_drive * magnitude_ref * residual_response
    ).astype(np.float32)

    guided_u = raw_flow[..., 0] * weight_map + residual_dir[..., 0] * residual_map
    guided_v = raw_flow[..., 1] * weight_map + residual_dir[..., 1] * residual_map
    guided_m = raw_magnitude * weight_map + residual_map
    guided_flow_image = np.stack(
        [
            base.scale_with_reference_range(guided_u, stats["u_min"], stats["u_max"]),
            base.scale_with_reference_range(guided_v, stats["v_min"], stats["v_max"]),
            base.scale_with_reference_range(guided_m, stats["m_min"], stats["m_max"]),
        ],
        axis=-1,
    )
    aux = {
        "upper_density_score": float(upper_score),
        "lower_density_score": float(lower_score),
        "corner_density_score": float(corner_score),
        "cheek_density_score": float(cheek_score),
        "fold_density_score": float(fold_score),
        "upper_lip_density_score": float(lip_score),
        "positive_detail_score": float(positive_detail_score),
        "positive_drive_base": float(positive_drive_base),
        "positive_drive": float(positive_drive),
        "positive_gate": float(positive_gate),
        "positive_gate_raw_base": float(gate_metrics["gate_raw_base"]),
        "positive_gate_raw": float(gate_metrics["gate_raw"]),
        "positive_gate_best_side_strength": float(gate_metrics["best_side_strength"]),
        "positive_gate_bilateral_strength": float(gate_metrics["bilateral_strength"]),
        "positive_gate_best_side_detail": float(gate_metrics["best_side_detail"]),
        "positive_gate_corner_presence": float(gate_metrics["corner_presence"]),
        "positive_gate_corner_presence_bonus": float(gate_metrics["corner_presence_bonus"]),
        "positive_gate_corner_alignment": float(gate_metrics["corner_alignment"]),
        "positive_gate_cheek_alignment": float(gate_metrics["cheek_alignment"]),
        "positive_gate_lateral_alignment": float(gate_metrics["lateral_alignment"]),
        "positive_gate_alignment_bonus": float(gate_metrics["alignment_bonus"]),
        "positive_gate_alignment_shortfall": float(gate_metrics["alignment_shortfall"]),
        "positive_gate_lateral_advantage": float(gate_metrics["lateral_advantage"]),
        "positive_gate_center_penalty": float(gate_metrics["center_penalty"]),
        "positive_gate_fold_excess": float(gate_metrics["fold_excess"]),
        "positive_gate_lip_excess": float(gate_metrics["lip_excess"]),
        "positive_gate_cheek_excess": float(gate_metrics["cheek_excess"]),
        "positive_gate_disgust_penalty_base": float(gate_metrics["disgust_penalty_base"]),
        "positive_gate_disgust_penalty": float(gate_metrics["disgust_penalty"]),
        "strict_positive_mask_mean": float(strict_positive_mask.mean()),
        "upper_alpha": float(upper_alpha),
        "lower_alpha": float(lower_alpha),
        "corner_alpha": float(corner_alpha),
        "cheek_alpha": float(cheek_alpha),
        "fold_alpha": float(fold_alpha),
        "lip_alpha": float(lip_alpha),
        "target_mean": float(target_mean),
        "residual_mean": float(residual_map.mean()),
        "residual_max": float(residual_map.max()),
    }
    return guided_flow_image, weight_map, residual_map, strict_positive_mask, aux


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
    detail_map = compute_detail_map(
        aligned_density,
        blur_kernel=args.positive_detail_blur_kernel,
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

    upper_mask, lower_mask, surprise_mask = v2.build_component_masks(
        landmarks=landmarks,
        image_size=args.image_size,
        eye_radius_x=args.eye_radius_x,
        eye_radius_y=args.eye_radius_y,
        mouth_radius_y=args.mouth_radius_y,
        blur_kernel=args.mask_blur_kernel,
        args=args,
    )
    positive_masks = build_positive_masks(
        landmarks=landmarks,
        image_size=args.image_size,
        eye_radius_x=args.eye_radius_x,
        eye_radius_y=args.eye_radius_y,
        mouth_radius_y=args.mouth_radius_y,
        blur_kernel=args.mask_blur_kernel,
        args=args,
    )
    positive_prior_field = build_positive_prior_field(
        masks=positive_masks,
        tangent=positive_masks["tangent"],
        up=positive_masks["up"],
        args=args,
    )
    guided_flow_image, weight_map, residual_map, strict_positive_mask, aux = apply_positive_event_guidance(
        raw_flow=flow_result["raw_flow"],
        raw_magnitude=flow_result["raw_magnitude"],
        stats=flow_result["stats"],
        density_map=aligned_density,
        detail_map=detail_map,
        upper_mask=upper_mask,
        lower_mask=lower_mask,
        surprise_mask=surprise_mask,
        positive_masks=positive_masks,
        alpha=args.alpha,
        beta=args.beta,
        weight_clip_min=args.weight_clip_min,
        weight_clip_max=args.weight_clip_max,
        outside_threshold=args.outside_threshold,
        mean_target=args.mean_target,
        mean_target_boost=args.mean_target_boost,
        positive_mean_target_boost=args.positive_mean_target_boost,
        upper_alpha_boost=args.upper_alpha_boost,
        lower_alpha_base=args.lower_alpha_base,
        lower_alpha_boost=args.lower_alpha_boost,
        corner_alpha_boost=args.corner_alpha_boost,
        cheek_alpha_boost=args.cheek_alpha_boost,
        nasolabial_alpha_boost=args.nasolabial_alpha_boost,
        upper_lip_alpha_boost=args.upper_lip_alpha_boost,
        inner_face_min_weight=args.inner_face_min_weight,
        inner_face_beta=args.inner_face_beta,
        positive_residual_scale=args.positive_residual_scale,
        positive_detail_threshold=args.positive_detail_threshold,
        positive_prior_field=positive_prior_field,
        positive_gate_threshold=args.positive_gate_threshold,
        positive_gate_width=args.positive_gate_width,
        positive_side_strength_mix=args.positive_side_strength_mix,
        positive_bilateral_mix=args.positive_bilateral_mix,
        positive_side_detail_mix=args.positive_side_detail_mix,
        positive_lateral_advantage_mix=args.positive_lateral_advantage_mix,
        positive_center_penalty_mix=args.positive_center_penalty_mix,
        positive_center_penalty_bias=args.positive_center_penalty_bias,
        positive_central_scale=args.positive_central_scale,
        residual_central_scale=args.residual_central_scale,
        drive_corner_mix=args.drive_corner_mix,
        drive_cheek_mix=args.drive_cheek_mix,
        drive_detail_mix=args.drive_detail_mix,
        disgust_penalty_mix=args.disgust_penalty_mix,
        disgust_fold_excess_mix=args.disgust_fold_excess_mix,
        disgust_lip_excess_mix=args.disgust_lip_excess_mix,
        disgust_cheek_excess_mix=args.disgust_cheek_excess_mix,
        corner_presence_mix=args.corner_presence_mix,
        corner_presence_threshold=args.corner_presence_threshold,
        lateral_alignment_mix=args.lateral_alignment_mix,
        lateral_alignment_threshold=args.lateral_alignment_threshold,
        alignment_shortfall_mix=args.alignment_shortfall_mix,
    )

    flow_output_path = flow_dir / sample.flow_output_name
    Image.fromarray(guided_flow_image).save(flow_output_path)

    sample_debug_dir = debug_root / sample.subject / sample.filename
    base.save_debug_outputs(
        debug_dir=sample_debug_dir,
        onset_face_rgb=onset_face,
        apex_face_rgb=apex_face,
        density_map=aligned_density,
        au_mask=np.maximum(surprise_mask, strict_positive_mask),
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
    Image.fromarray(np.clip(positive_masks["positive"] * 255.0, 0, 255).astype(np.uint8)).save(
        sample_debug_dir / "positive_mask.png"
    )
    Image.fromarray(np.clip(strict_positive_mask * 255.0, 0, 255).astype(np.uint8)).save(
        sample_debug_dir / "strict_positive_mask.png"
    )
    Image.fromarray(np.clip(positive_masks["lateral"] * 255.0, 0, 255).astype(np.uint8)).save(
        sample_debug_dir / "positive_lateral_mask.png"
    )
    Image.fromarray(np.clip(positive_masks["central"] * 255.0, 0, 255).astype(np.uint8)).save(
        sample_debug_dir / "positive_central_mask.png"
    )
    Image.fromarray(np.clip(positive_masks["corner"] * 255.0, 0, 255).astype(np.uint8)).save(
        sample_debug_dir / "positive_corner_mask.png"
    )
    Image.fromarray(np.clip(positive_masks["cheek"] * 255.0, 0, 255).astype(np.uint8)).save(
        sample_debug_dir / "positive_cheek_mask.png"
    )
    Image.fromarray(np.clip(positive_masks["fold"] * 255.0, 0, 255).astype(np.uint8)).save(
        sample_debug_dir / "positive_nasolabial_mask.png"
    )
    Image.fromarray(np.clip(positive_masks["upper_lip"] * 255.0, 0, 255).astype(np.uint8)).save(
        sample_debug_dir / "positive_upper_lip_mask.png"
    )
    Image.fromarray(np.clip(detail_map * 255.0, 0, 255).astype(np.uint8)).save(
        sample_debug_dir / "event_density_detail.png"
    )
    Image.fromarray(np.clip(base.to_uint8_image(residual_map), 0, 255).astype(np.uint8)).save(
        sample_debug_dir / "positive_residual.png"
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
        "detail_mean": float(detail_map.mean()),
        "detail_max": float(detail_map.max()),
        "base_flow_mean": float(base_flow_image.mean()),
        "guided_flow_mean": float(guided_flow_image.mean()),
        "upper_density_score": aux["upper_density_score"],
        "lower_density_score": aux["lower_density_score"],
        "corner_density_score": aux["corner_density_score"],
        "cheek_density_score": aux["cheek_density_score"],
        "fold_density_score": aux["fold_density_score"],
        "upper_lip_density_score": aux["upper_lip_density_score"],
        "positive_detail_score": aux["positive_detail_score"],
        "positive_drive_base": aux["positive_drive_base"],
        "positive_drive": aux["positive_drive"],
        "positive_gate": aux["positive_gate"],
        "positive_gate_raw_base": aux["positive_gate_raw_base"],
        "positive_gate_raw": aux["positive_gate_raw"],
        "positive_gate_best_side_strength": aux["positive_gate_best_side_strength"],
        "positive_gate_bilateral_strength": aux["positive_gate_bilateral_strength"],
        "positive_gate_best_side_detail": aux["positive_gate_best_side_detail"],
        "positive_gate_corner_presence": aux["positive_gate_corner_presence"],
        "positive_gate_corner_presence_bonus": aux["positive_gate_corner_presence_bonus"],
        "positive_gate_corner_alignment": aux["positive_gate_corner_alignment"],
        "positive_gate_cheek_alignment": aux["positive_gate_cheek_alignment"],
        "positive_gate_lateral_alignment": aux["positive_gate_lateral_alignment"],
        "positive_gate_alignment_bonus": aux["positive_gate_alignment_bonus"],
        "positive_gate_alignment_shortfall": aux["positive_gate_alignment_shortfall"],
        "positive_gate_lateral_advantage": aux["positive_gate_lateral_advantage"],
        "positive_gate_center_penalty": aux["positive_gate_center_penalty"],
        "positive_gate_fold_excess": aux["positive_gate_fold_excess"],
        "positive_gate_lip_excess": aux["positive_gate_lip_excess"],
        "positive_gate_cheek_excess": aux["positive_gate_cheek_excess"],
        "positive_gate_disgust_penalty_base": aux["positive_gate_disgust_penalty_base"],
        "positive_gate_disgust_penalty": aux["positive_gate_disgust_penalty"],
        "strict_positive_mask_mean": aux["strict_positive_mask_mean"],
        "upper_alpha": aux["upper_alpha"],
        "lower_alpha": aux["lower_alpha"],
        "corner_alpha": aux["corner_alpha"],
        "cheek_alpha": aux["cheek_alpha"],
        "fold_alpha": aux["fold_alpha"],
        "lip_alpha": aux["lip_alpha"],
        "target_mean": aux["target_mean"],
        "residual_mean": aux["residual_mean"],
        "residual_max": aux["residual_max"],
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
    payload["mask_builder"] = "shared_box_positive_v5_smile_gate_with_disgust_penalty"
    payload["mask_notes"] = (
        "Keeps the shared-box 28x28 warp, retains the v2 upper/lower surprise proxies, but "
        "keeps the v4 strict smile gate and adds a mild disgust-focused suppression term: when "
        "nasolabial / upper-lip / cheek evidence exceeds corner evidence under weak lateral flow "
        "alignment, the positive gate is reduced before lower-face support expands."
    )
    payload["guidance_formula"] = (
        "positive_gate = clip((gate_raw_base + corner_bonus + alignment_bonus - disgust_penalty - tau) / width); "
        "W_raw = support * (1 + D * (surprise_term + positive_term)) + "
        "inner_face * inner_weight + outer_face * outer_weight; "
        "W = clip(W_raw * target_mean / mean(W_raw), w_clip_min, w_clip_max); "
        "R = positive_residual_scale * positive_drive * mag_ref * relu(D_detail - tau) * M_strict; "
        "flow_guided = flow_raw * W + dir_residual * R"
    )
    payload["positive_mean_target_boost"] = args.positive_mean_target_boost
    payload["inner_face_min_weight"] = args.inner_face_min_weight
    payload["inner_face_beta"] = args.inner_face_beta
    payload["positive_detail_blur_kernel"] = args.positive_detail_blur_kernel
    payload["positive_detail_threshold"] = args.positive_detail_threshold
    payload["positive_residual_scale"] = args.positive_residual_scale
    payload["corner_alpha_boost"] = args.corner_alpha_boost
    payload["cheek_alpha_boost"] = args.cheek_alpha_boost
    payload["nasolabial_alpha_boost"] = args.nasolabial_alpha_boost
    payload["upper_lip_alpha_boost"] = args.upper_lip_alpha_boost
    payload["smile_corner_width_scale"] = args.smile_corner_width_scale
    payload["smile_corner_height_scale"] = args.smile_corner_height_scale
    payload["cheek_width_scale"] = args.cheek_width_scale
    payload["cheek_height_scale"] = args.cheek_height_scale
    payload["nasolabial_width_scale"] = args.nasolabial_width_scale
    payload["upper_lip_width_scale"] = args.upper_lip_width_scale
    payload["upper_lip_height_scale"] = args.upper_lip_height_scale
    payload["corner_outward_mix"] = args.corner_outward_mix
    payload["corner_upward_mix"] = args.corner_upward_mix
    payload["positive_gate_threshold"] = args.positive_gate_threshold
    payload["positive_gate_width"] = args.positive_gate_width
    payload["positive_side_strength_mix"] = args.positive_side_strength_mix
    payload["positive_bilateral_mix"] = args.positive_bilateral_mix
    payload["positive_side_detail_mix"] = args.positive_side_detail_mix
    payload["positive_lateral_advantage_mix"] = args.positive_lateral_advantage_mix
    payload["positive_center_penalty_mix"] = args.positive_center_penalty_mix
    payload["positive_center_penalty_bias"] = args.positive_center_penalty_bias
    payload["positive_central_scale"] = args.positive_central_scale
    payload["residual_central_scale"] = args.residual_central_scale
    payload["drive_corner_mix"] = args.drive_corner_mix
    payload["drive_cheek_mix"] = args.drive_cheek_mix
    payload["drive_detail_mix"] = args.drive_detail_mix
    payload["disgust_penalty_mix"] = args.disgust_penalty_mix
    payload["disgust_fold_excess_mix"] = args.disgust_fold_excess_mix
    payload["disgust_lip_excess_mix"] = args.disgust_lip_excess_mix
    payload["disgust_cheek_excess_mix"] = args.disgust_cheek_excess_mix
    payload["corner_presence_mix"] = args.corner_presence_mix
    payload["corner_presence_threshold"] = args.corner_presence_threshold
    payload["lateral_alignment_mix"] = args.lateral_alignment_mix
    payload["lateral_alignment_threshold"] = args.lateral_alignment_threshold
    payload["alignment_shortfall_mix"] = args.alignment_shortfall_mix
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
