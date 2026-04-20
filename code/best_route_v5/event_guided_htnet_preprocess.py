from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from facenet_pytorch import MTCNN
from facenet_pytorch.models.utils.detect_face import extract_face
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
HTNET_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = HTNET_ROOT.parent

DEFAULT_DETAIL_CSV = (
    HTNET_ROOT / "prepared" / "rebuilt_samm_133" / "official_like_samm_133_detail.csv"
)
DEFAULT_COMBINED_IMAGE_ROOT = HTNET_ROOT / "datasets" / "combined_datasets_whole"
DEFAULT_EVENT_DENSITY_ROOT = (
    WORKSPACE_ROOT / "EventMER_v2" / "data" / "SAMM" / "event_density_maps"
)
DEFAULT_EVENT_SUMMARY_CSV = DEFAULT_EVENT_DENSITY_ROOT / "generation_summary.csv"
DEFAULT_EVENTS_NPY_ROOT = WORKSPACE_ROOT / "EventMER_v2" / "data" / "SAMM" / "events_npy"
DEFAULT_OUTPUT_ROOT = HTNET_ROOT / "path1" / "outputs" / "event_guided_default"

CANONICAL_LANDMARKS = np.array(
    [
        [9.528073, 11.062551],
        [21.396168, 10.919773],
        [15.380184, 17.380562],
        [10.255435, 22.121233],
        [20.583706, 22.255840],
    ],
    dtype=np.float32,
)


@dataclass
class SampleSpec:
    subject: str
    filename: str
    onset_image: Path
    apex_image: Path
    combined_image: Optional[Path] = None
    dataset: str = "unknown"
    label: str = ""
    notes: str = ""

    @property
    def flow_output_name(self) -> str:
        return f"{self.subject}_{self.filename} .png"

    @property
    def sample_key(self) -> Tuple[str, str]:
        return self.subject, self.filename


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate HTNet-compatible event-guided whole-flow images without changing "
            "HTNet model structure."
        )
    )
    input_group = parser.add_mutually_exclusive_group(required=False)
    input_group.add_argument("--detail-csv", type=Path, default=DEFAULT_DETAIL_CSV)
    input_group.add_argument("--onset-image", type=Path)

    parser.add_argument("--apex-image", type=Path)
    parser.add_argument("--subject", type=str)
    parser.add_argument("--filename", type=str)
    parser.add_argument("--combined-image", type=Path)
    parser.add_argument("--combined-image-root", type=Path, default=DEFAULT_COMBINED_IMAGE_ROOT)

    parser.add_argument("--event-density-root", type=Path, default=DEFAULT_EVENT_DENSITY_ROOT)
    parser.add_argument("--event-summary-csv", type=Path, default=DEFAULT_EVENT_SUMMARY_CSV)
    parser.add_argument("--events-npy-root", type=Path, default=DEFAULT_EVENTS_NPY_ROOT)
    parser.add_argument("--event-density-path", type=Path)

    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--sample-limit", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")

    parser.add_argument(
        "--density-box-mode",
        type=str,
        choices=["apex", "onset", "mean", "union"],
        default="mean",
        help="Which face box to use when aligning event density to 28x28 face space.",
    )
    parser.add_argument(
        "--landmark-source",
        type=str,
        choices=["combined_apex", "aligned_apex"],
        default="combined_apex",
        help="Source used to estimate the coarse AU eye/mouth regions.",
    )

    parser.add_argument("--image-size", type=int, default=28)
    parser.add_argument("--alpha", type=float, default=0.90)
    parser.add_argument("--beta", type=float, default=0.60)
    parser.add_argument("--density-gamma", type=float, default=0.80)
    parser.add_argument("--density-blur-kernel", type=int, default=5)
    parser.add_argument("--mask-blur-kernel", type=int, default=5)
    parser.add_argument("--weight-clip-min", type=float, default=0.55)
    parser.add_argument("--weight-clip-max", type=float, default=1.90)
    parser.add_argument("--eye-radius-x", type=int, default=4)
    parser.add_argument("--eye-radius-y", type=int, default=3)
    parser.add_argument("--mouth-scale", type=float, default=1.30)
    parser.add_argument("--mouth-radius-y", type=int, default=4)
    parser.add_argument("--viz-scale", type=int, default=10)

    args = parser.parse_args()

    if args.onset_image and (not args.apex_image or not args.subject or not args.filename):
        parser.error(
            "--onset-image mode also requires --apex-image, --subject and --filename."
        )
    if args.weight_clip_min <= 0:
        parser.error("--weight-clip-min must be > 0.")
    if args.weight_clip_max < args.weight_clip_min:
        parser.error("--weight-clip-max must be >= --weight-clip-min.")
    return args


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def normalize_subject(value: str) -> str:
    text = str(value).strip()
    return text.zfill(3) if text.isdigit() else text


def odd_kernel(value: int) -> int:
    if value <= 1:
        return 0
    return value if value % 2 == 1 else value + 1


def load_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_event_array(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        array = np.array(Image.open(path))
    elif suffix == ".npy":
        array = np.load(path)
    elif suffix == ".npz":
        npz = np.load(path)
        if "density" in npz:
            array = npz["density"]
        else:
            first_key = list(npz.keys())[0]
            array = npz[first_key]
    else:
        raise ValueError(f"Unsupported event-density file: {path}")

    array = np.asarray(array)
    if array.ndim == 3:
        if array.shape[-1] <= 4:
            array = np.abs(array).sum(axis=-1)
        elif array.shape[0] <= 4:
            array = np.abs(array).sum(axis=0)
        else:
            array = np.abs(array).mean(axis=-1)
    while array.ndim > 2:
        array = np.abs(array).sum(axis=0)
    return array.astype(np.float32)


def events_to_density(events_path: Path, image_shape: Tuple[int, int]) -> np.ndarray:
    events = np.load(events_path)
    if events.ndim != 2 or events.shape[1] < 2:
        raise ValueError(f"Unexpected events_npy format: {events_path}")
    height, width = image_shape
    xs = np.clip(events[:, 0].astype(np.int32), 0, width - 1)
    ys = np.clip(events[:, 1].astype(np.int32), 0, height - 1)
    density = np.zeros((height, width), dtype=np.float32)
    np.add.at(density, (ys, xs), 1.0)
    return density


def build_mtcnn(device: str, image_size: int) -> MTCNN:
    return MTCNN(
        margin=0,
        image_size=image_size,
        select_largest=True,
        post_process=False,
        device=device,
    )


def detect_primary_face(
    mtcnn: MTCNN, image: Image.Image
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    boxes, probs, landmarks = mtcnn.detect(image, landmarks=True)
    if boxes is None or len(boxes) == 0:
        return None, None
    index = 0 if probs is None else int(np.argmax(probs))
    box = np.asarray(boxes[index], dtype=np.float32)
    landmark = None if landmarks is None else np.asarray(landmarks[index], dtype=np.float32)
    return box, landmark


def sanitize_box(box: np.ndarray, image_size: Tuple[int, int]) -> np.ndarray:
    width, height = image_size
    x1 = int(max(box[0], 0))
    y1 = int(max(box[1], 0))
    x2 = int(min(box[2], width))
    y2 = int(min(box[3], height))
    if x2 <= x1 or y2 <= y1:
        return np.array([0, 0, width, height], dtype=np.int32)
    return np.array([x1, y1, x2, y2], dtype=np.int32)


def extract_face_uint8(image_rgb: np.ndarray, box: Optional[np.ndarray], image_size: int) -> np.ndarray:
    if box is None:
        return cv2.resize(image_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    pil_image = Image.fromarray(image_rgb)
    face = extract_face(pil_image, box, image_size=image_size, margin=0)
    return np.array(face.permute(1, 2, 0).int().numpy(), dtype=np.uint8)


def combine_boxes(
    onset_box: Optional[np.ndarray], apex_box: Optional[np.ndarray], mode: str
) -> Optional[np.ndarray]:
    if mode == "onset":
        return onset_box if onset_box is not None else apex_box
    if mode == "apex":
        return apex_box if apex_box is not None else onset_box

    valid = [box for box in (onset_box, apex_box) if box is not None]
    if not valid:
        return None
    stacked = np.stack(valid, axis=0).astype(np.float32)
    if mode == "union":
        return np.array(
            [
                float(stacked[:, 0].min()),
                float(stacked[:, 1].min()),
                float(stacked[:, 2].max()),
                float(stacked[:, 3].max()),
            ],
            dtype=np.float32,
        )
    return stacked.mean(axis=0)


def crop_resize_array(
    array: np.ndarray, box: Optional[np.ndarray], image_size: int, interpolation: int
) -> np.ndarray:
    if box is None:
        return cv2.resize(array, (image_size, image_size), interpolation=interpolation)
    x1, y1, x2, y2 = box.astype(int).tolist()
    crop = array[y1:y2, x1:x2]
    if crop.size == 0:
        crop = array
    return cv2.resize(crop, (image_size, image_size), interpolation=interpolation)


def normalize_density_map(
    density_map: np.ndarray, blur_kernel: int, gamma: float
) -> np.ndarray:
    density = density_map.astype(np.float32)
    density -= density.min()
    max_value = float(density.max())
    if max_value > 0:
        density /= max_value
    blur_kernel = odd_kernel(blur_kernel)
    if blur_kernel > 1:
        density = cv2.GaussianBlur(density, (blur_kernel, blur_kernel), 0)
        density -= density.min()
        max_value = float(density.max())
        if max_value > 0:
            density /= max_value
    density = np.power(density, gamma)
    density -= density.min()
    max_value = float(density.max())
    if max_value > 0:
        density /= max_value
    return density


def clamp_landmarks(landmarks: np.ndarray, lower: int = 7, upper: int = 21) -> np.ndarray:
    return np.clip(np.asarray(landmarks, dtype=np.float32), lower, upper)


def detect_landmarks_for_mask(
    mtcnn: MTCNN,
    landmark_source: str,
    image_size: int,
    combined_image_path: Optional[Path],
    apex_face_rgb: np.ndarray,
) -> Tuple[np.ndarray, str]:
    if landmark_source == "combined_apex" and combined_image_path is not None and combined_image_path.exists():
        combined_rgb = load_rgb(combined_image_path)
        combined_28 = cv2.resize(combined_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
        _, landmarks = detect_primary_face(mtcnn, Image.fromarray(combined_28))
        if landmarks is not None:
            return clamp_landmarks(landmarks), "combined_apex_28"

    _, landmarks = detect_primary_face(mtcnn, Image.fromarray(apex_face_rgb))
    if landmarks is not None:
        return clamp_landmarks(landmarks), "aligned_apex_28"
    return CANONICAL_LANDMARKS.copy(), "canonical_fallback"


def build_au_mask(
    landmarks: np.ndarray,
    image_size: int,
    eye_radius_x: int,
    eye_radius_y: int,
    mouth_scale: float,
    mouth_radius_y: int,
    blur_kernel: int,
) -> np.ndarray:
    mask = np.zeros((image_size, image_size), dtype=np.float32)
    left_eye, right_eye, _, mouth_left, mouth_right = landmarks
    for center in (left_eye, right_eye):
        cv2.ellipse(
            mask,
            center=(int(round(center[0])), int(round(center[1]))),
            axes=(eye_radius_x, eye_radius_y),
            angle=0,
            startAngle=0,
            endAngle=360,
            color=1.0,
            thickness=-1,
        )

    mouth_center = (mouth_left + mouth_right) / 2.0
    mouth_half_width = max(
        eye_radius_x + 1,
        int(round(abs(float(mouth_right[0] - mouth_left[0])) * 0.5 * mouth_scale)),
    )
    cv2.ellipse(
        mask,
        center=(int(round(mouth_center[0])), int(round(mouth_center[1]))),
        axes=(mouth_half_width, mouth_radius_y),
        angle=0,
        startAngle=0,
        endAngle=360,
        color=1.0,
        thickness=-1,
    )

    blur_kernel = odd_kernel(blur_kernel)
    if blur_kernel > 1:
        mask = cv2.GaussianBlur(mask, (blur_kernel, blur_kernel), 0)
    return np.clip(mask, 0.0, 1.0)


def scale_with_reference_range(
    channel: np.ndarray, ref_min: float, ref_max: float
) -> np.ndarray:
    if ref_max <= ref_min:
        return np.zeros_like(channel, dtype=np.uint8)
    scaled = (channel - ref_min) / (ref_max - ref_min)
    scaled = np.clip(scaled, 0.0, 1.0) * 255.0
    return scaled.astype(np.uint8)


def compute_flow(onset_face_rgb: np.ndarray, apex_face_rgb: np.ndarray) -> Dict[str, np.ndarray]:
    # Keep the same BGR-to-gray conversion that HTNet currently uses after MTCNN extraction.
    onset_gray = cv2.cvtColor(onset_face_rgb, cv2.COLOR_BGR2GRAY)
    apex_gray = cv2.cvtColor(apex_face_rgb, cv2.COLOR_BGR2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        onset_gray,
        apex_gray,
        None,
        0.5,
        3,
        15,
        3,
        5,
        1.2,
        0,
    ).astype(np.float32)
    magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    stats = {
        "u_min": float(flow[..., 0].min()),
        "u_max": float(flow[..., 0].max()),
        "v_min": float(flow[..., 1].min()),
        "v_max": float(flow[..., 1].max()),
        "m_min": float(magnitude.min()),
        "m_max": float(magnitude.max()),
    }

    base_flow_image = np.stack(
        [
            scale_with_reference_range(flow[..., 0], stats["u_min"], stats["u_max"]),
            scale_with_reference_range(flow[..., 1], stats["v_min"], stats["v_max"]),
            scale_with_reference_range(magnitude, stats["m_min"], stats["m_max"]),
        ],
        axis=-1,
    )
    return {
        "raw_flow": flow,
        "raw_magnitude": magnitude,
        "base_flow_image": base_flow_image,
        "stats": stats,
    }


def apply_event_guidance(
    raw_flow: np.ndarray,
    raw_magnitude: np.ndarray,
    stats: Dict[str, float],
    density_map: np.ndarray,
    au_mask: np.ndarray,
    alpha: float,
    beta: float,
    weight_clip_min: float,
    weight_clip_max: float,
) -> Tuple[np.ndarray, np.ndarray]:
    outside_weight = np.maximum(weight_clip_min, 1.0 - beta * density_map)
    weight_map = au_mask * (1.0 + alpha * density_map) + (1.0 - au_mask) * outside_weight
    weight_map = np.clip(weight_map, weight_clip_min, weight_clip_max).astype(np.float32)

    guided_u = raw_flow[..., 0] * weight_map
    guided_v = raw_flow[..., 1] * weight_map
    guided_m = raw_magnitude * weight_map
    guided_flow_image = np.stack(
        [
            scale_with_reference_range(guided_u, stats["u_min"], stats["u_max"]),
            scale_with_reference_range(guided_v, stats["v_min"], stats["v_max"]),
            scale_with_reference_range(guided_m, stats["m_min"], stats["m_max"]),
        ],
        axis=-1,
    )
    return guided_flow_image, weight_map


def to_uint8_image(array: np.ndarray) -> np.ndarray:
    array = np.array(array, dtype=np.float32, copy=True)
    array -= array.min()
    max_value = float(array.max())
    if max_value > 0:
        array /= max_value
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


def heatmap_from_float(array: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap(to_uint8_image(array), cv2.COLORMAP_JET)
    return cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    mask_u8 = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
    return np.repeat(mask_u8[..., None], 3, axis=2)


def upsample(array: np.ndarray, scale: int, interpolation: int = cv2.INTER_NEAREST) -> np.ndarray:
    height, width = array.shape[:2]
    return cv2.resize(array, (width * scale, height * scale), interpolation=interpolation)


def add_title(image_rgb: np.ndarray, title: str) -> np.ndarray:
    panel = np.zeros((image_rgb.shape[0] + 28, image_rgb.shape[1], 3), dtype=np.uint8)
    panel[28:] = image_rgb
    cv2.putText(
        panel,
        title,
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return panel


def save_debug_outputs(
    debug_dir: Path,
    onset_face_rgb: np.ndarray,
    apex_face_rgb: np.ndarray,
    density_map: np.ndarray,
    au_mask: np.ndarray,
    weight_map: np.ndarray,
    base_flow_image: np.ndarray,
    guided_flow_image: np.ndarray,
    viz_scale: int,
) -> None:
    ensure_dir(debug_dir)

    density_heatmap = heatmap_from_float(density_map)
    weight_heatmap = heatmap_from_float(
        (weight_map - float(weight_map.min())) / (float(weight_map.max()) - float(weight_map.min()) + 1e-8)
    )
    au_mask_rgb = mask_to_rgb(au_mask)

    Image.fromarray(onset_face_rgb).save(debug_dir / "onset_face_28.png")
    Image.fromarray(apex_face_rgb).save(debug_dir / "apex_face_28.png")
    Image.fromarray(to_uint8_image(density_map)).save(debug_dir / "event_density_aligned.png")
    Image.fromarray(np.clip(au_mask * 255.0, 0, 255).astype(np.uint8)).save(debug_dir / "au_mask.png")
    Image.fromarray(to_uint8_image(weight_map)).save(debug_dir / "guidance_weight.png")
    Image.fromarray(base_flow_image).save(debug_dir / "base_flow.png")
    Image.fromarray(guided_flow_image).save(debug_dir / "guided_flow.png")

    diff_map = np.abs(
        guided_flow_image.astype(np.float32) - base_flow_image.astype(np.float32)
    ).mean(axis=2)
    tiles = [
        add_title(upsample(onset_face_rgb, viz_scale), "Onset Face 28x28"),
        add_title(upsample(apex_face_rgb, viz_scale), "Apex Face 28x28"),
        add_title(upsample(density_heatmap, viz_scale), "Aligned Event Density"),
        add_title(upsample(au_mask_rgb, viz_scale), "AU Coarse Mask"),
        add_title(upsample(base_flow_image, viz_scale), "Base Flow RGB"),
        add_title(upsample(guided_flow_image, viz_scale), "Guided Flow RGB"),
        add_title(upsample(weight_heatmap, viz_scale), "Guidance Weight"),
        add_title(upsample(heatmap_from_float(diff_map), viz_scale), "Mean Abs Channel Diff"),
    ]

    top = np.concatenate(tiles[:4], axis=1)
    bottom = np.concatenate(tiles[4:], axis=1)
    panel = np.concatenate([top, bottom], axis=0)
    Image.fromarray(panel).save(debug_dir / "flow_compare_panel.png")


def build_event_summary_lookup(summary_csv: Path) -> Dict[Tuple[str, str], Dict[str, str]]:
    if not summary_csv.exists():
        return {}
    df = pd.read_csv(summary_csv, dtype=str)
    lookup: Dict[Tuple[str, str], Dict[str, str]] = {}
    for row in df.itertuples(index=False):
        subject = normalize_subject(getattr(row, "subject"))
        filename = str(getattr(row, "sample_name")).strip()
        lookup[(subject, filename)] = {column: str(getattr(row, column)) for column in df.columns}
    return lookup


def resolve_event_source(
    sample: SampleSpec,
    event_density_path: Optional[Path],
    event_density_root: Path,
    event_summary_lookup: Dict[Tuple[str, str], Dict[str, str]],
    events_npy_root: Optional[Path],
    raw_image_shape: Tuple[int, int],
) -> Tuple[np.ndarray, str, str]:
    if event_density_path is not None:
        return load_event_array(event_density_path), str(event_density_path), "explicit_density_path"

    summary_row = event_summary_lookup.get(sample.sample_key)
    if summary_row is not None:
        density_path = Path(summary_row["density_npy_path"])
        if density_path.exists():
            return load_event_array(density_path), str(density_path), "generation_summary"
        png_path = Path(summary_row["density_png_path"])
        if png_path.exists():
            return load_event_array(png_path), str(png_path), "generation_summary_png"

    density_dir = event_density_root / sample.subject / sample.filename
    for candidate in ("event_density.npy", "event_density.png", "event_density.jpg", "event_density.npz"):
        candidate_path = density_dir / candidate
        if candidate_path.exists():
            return load_event_array(candidate_path), str(candidate_path), "event_density_root"

    if events_npy_root is not None:
        events_path = events_npy_root / sample.subject / f"{sample.filename}.npy"
        if events_path.exists():
            return (
                events_to_density(events_path, raw_image_shape),
                str(events_path),
                "events_npy_fallback",
            )

    raise FileNotFoundError(
        f"No event density input found for sample {sample.subject}/{sample.filename}."
    )


def collect_samples_from_detail_csv(
    detail_csv: Path,
    combined_image_root: Optional[Path],
) -> List[SampleSpec]:
    df = pd.read_csv(detail_csv, dtype=str)
    samples: List[SampleSpec] = []
    for row in df.itertuples(index=False):
        subject_raw = (
            getattr(row, "sub", None)
            or getattr(row, "subject", None)
            or getattr(row, "Subject", None)
        )
        filename_raw = (
            getattr(row, "filename_o", None)
            or getattr(row, "filename", None)
            or getattr(row, "Filename", None)
        )
        onset_image = getattr(row, "onset_image", None) or getattr(row, "imagename_onset", None)
        apex_image = getattr(row, "apex_image", None) or getattr(row, "imagename_apex", None)
        if subject_raw is None or filename_raw is None or onset_image is None or apex_image is None:
            continue

        subject = normalize_subject(subject_raw)
        combined_image = None
        imagename = getattr(row, "imagename", None)
        if combined_image_root is not None and imagename and str(imagename).strip():
            candidate = combined_image_root / str(imagename).strip()
            if candidate.exists():
                combined_image = candidate

        samples.append(
            SampleSpec(
                subject=subject,
                filename=str(filename_raw).strip(),
                onset_image=Path(str(onset_image).strip()),
                apex_image=Path(str(apex_image).strip()),
                combined_image=combined_image,
                dataset=str(getattr(row, "dataset", "unknown")),
                label=str(getattr(row, "label", "")),
                notes=str(getattr(row, "notes", "")) if getattr(row, "notes", None) is not None else "",
            )
        )
    return samples


def collect_single_sample(args: argparse.Namespace) -> List[SampleSpec]:
    return [
        SampleSpec(
            subject=normalize_subject(args.subject),
            filename=str(args.filename).strip(),
            onset_image=args.onset_image,
            apex_image=args.apex_image,
            combined_image=args.combined_image,
            dataset="manual",
            label="",
            notes="manual_single_sample",
        )
    ]


def process_sample(
    sample: SampleSpec,
    mtcnn: MTCNN,
    args: argparse.Namespace,
    event_summary_lookup: Dict[Tuple[str, str], Dict[str, str]],
    flow_dir: Path,
    debug_root: Path,
) -> Dict[str, object]:
    onset_rgb = load_rgb(sample.onset_image)
    apex_rgb = load_rgb(sample.apex_image)

    onset_box, _ = detect_primary_face(mtcnn, Image.fromarray(onset_rgb))
    apex_box, _ = detect_primary_face(mtcnn, Image.fromarray(apex_rgb))

    onset_face = extract_face_uint8(onset_rgb, onset_box, args.image_size)
    apex_face = extract_face_uint8(apex_rgb, apex_box, args.image_size)
    flow_result = compute_flow(onset_face, apex_face)
    base_flow_image = flow_result["base_flow_image"]

    density_raw, density_source_path, density_source_mode = resolve_event_source(
        sample=sample,
        event_density_path=args.event_density_path,
        event_density_root=args.event_density_root,
        event_summary_lookup=event_summary_lookup,
        events_npy_root=args.events_npy_root,
        raw_image_shape=onset_rgb.shape[:2],
    )

    density_box = combine_boxes(onset_box, apex_box, args.density_box_mode)
    if density_box is not None:
        density_box = sanitize_box(density_box, (onset_rgb.shape[1], onset_rgb.shape[0]))

    aligned_density = crop_resize_array(
        density_raw,
        density_box,
        image_size=args.image_size,
        interpolation=cv2.INTER_LINEAR,
    )
    aligned_density = normalize_density_map(
        aligned_density,
        blur_kernel=args.density_blur_kernel,
        gamma=args.density_gamma,
    )

    landmarks, landmark_mode = detect_landmarks_for_mask(
        mtcnn=mtcnn,
        landmark_source=args.landmark_source,
        image_size=args.image_size,
        combined_image_path=sample.combined_image,
        apex_face_rgb=apex_face,
    )
    au_mask = build_au_mask(
        landmarks=landmarks,
        image_size=args.image_size,
        eye_radius_x=args.eye_radius_x,
        eye_radius_y=args.eye_radius_y,
        mouth_scale=args.mouth_scale,
        mouth_radius_y=args.mouth_radius_y,
        blur_kernel=args.mask_blur_kernel,
    )

    guided_flow_image, weight_map = apply_event_guidance(
        raw_flow=flow_result["raw_flow"],
        raw_magnitude=flow_result["raw_magnitude"],
        stats=flow_result["stats"],
        density_map=aligned_density,
        au_mask=au_mask,
        alpha=args.alpha,
        beta=args.beta,
        weight_clip_min=args.weight_clip_min,
        weight_clip_max=args.weight_clip_max,
    )

    flow_output_path = flow_dir / sample.flow_output_name
    Image.fromarray(guided_flow_image).save(flow_output_path)

    sample_debug_dir = debug_root / sample.subject / sample.filename
    save_debug_outputs(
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
        "density_box_mode": args.density_box_mode,
        "density_box_xyxy": None if density_box is None else density_box.astype(int).tolist(),
        "landmark_mode": landmark_mode,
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
        "onset_box_xyxy": None if onset_box is None else sanitize_box(onset_box, (onset_rgb.shape[1], onset_rgb.shape[0])).tolist(),
        "apex_box_xyxy": None if apex_box is None else sanitize_box(apex_box, (apex_rgb.shape[1], apex_rgb.shape[0])).tolist(),
    }
    with open(sample_debug_dir / "sample_meta.json", "w", encoding="utf-8") as file:
        json.dump(meta, file, indent=2, ensure_ascii=False)
    return meta


def write_run_metadata(output_root: Path, args: argparse.Namespace, records: List[Dict[str, object]]) -> None:
    pd.DataFrame(records).to_csv(output_root / "summary.csv", index=False)

    run_meta = {
        "detail_csv": "" if args.detail_csv is None else str(args.detail_csv),
        "event_density_root": str(args.event_density_root),
        "event_summary_csv": str(args.event_summary_csv),
        "events_npy_root": "" if args.events_npy_root is None else str(args.events_npy_root),
        "combined_image_root": "" if args.combined_image_root is None else str(args.combined_image_root),
        "output_root": str(output_root),
        "alpha": args.alpha,
        "beta": args.beta,
        "density_gamma": args.density_gamma,
        "density_blur_kernel": args.density_blur_kernel,
        "mask_blur_kernel": args.mask_blur_kernel,
        "weight_clip_min": args.weight_clip_min,
        "weight_clip_max": args.weight_clip_max,
        "density_box_mode": args.density_box_mode,
        "landmark_source": args.landmark_source,
        "record_count": len(records),
    }
    with open(output_root / "run_config.json", "w", encoding="utf-8") as file:
        json.dump(run_meta, file, indent=2, ensure_ascii=False)


def main() -> None:
    args = parse_args()
    mtcnn = build_mtcnn(device=args.device, image_size=args.image_size)

    if args.onset_image:
        samples = collect_single_sample(args)
    else:
        samples = collect_samples_from_detail_csv(args.detail_csv, args.combined_image_root)

    if args.sample_limit > 0:
        samples = samples[: args.sample_limit]

    ensure_dir(args.output_root)
    flow_dir = args.output_root / "guided_whole_flow"
    debug_root = args.output_root / "debug"
    ensure_dir(flow_dir)
    ensure_dir(debug_root)

    event_summary_lookup = build_event_summary_lookup(args.event_summary_csv)

    records: List[Dict[str, object]] = []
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

    write_run_metadata(args.output_root, args, records)
    print(f"Processed {len(records)} samples.")
    print(f"Guided whole-flow directory: {flow_dir}")
    print(f"Debug directory: {debug_root}")
    print(f"Summary CSV: {args.output_root / 'summary.csv'}")


if __name__ == "__main__":
    main()
