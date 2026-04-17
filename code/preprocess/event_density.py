from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

SCRIPT_PATH = Path(__file__).resolve()
WORK_ROOT = Path(r"D:\path2")
SCRIPTS_DIR = WORK_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from legacy_gpu_bootstrap__agent_20260417 import HTNET_ROOT, bootstrap

bootstrap()

import cv2
import matplotlib
import numpy as np
import torch
from PIL import Image
from facenet_pytorch import MTCNN

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_SAMM_ROOT = Path(r"C:\Users\win11\Desktop\evet_camera\code\EventMER_v2\data\SAMM")
DEFAULT_CASME3_ROOT = Path(r"D:\BaiduNetdiskDownload\Compressed_version2_wholeDataset\part_A_split")
DEFAULT_COMBINED_CSV = HTNET_ROOT / "combined_3_class2_for_optical_flow.csv"
DEFAULT_FLOW_DIR = Path(r"D:\path1\outputs\samm_shared_box_baseline_v1\whole_flow")
DEFAULT_VIS_DIR = WORK_ROOT / "vis" / "stage1"
DEFAULT_LOG_DIR = WORK_ROOT / "logs"
DEFAULT_CACHE_ROOT = WORK_ROOT / "cache" / "event_density"


@dataclass
class ClipRecord:
    dataset: str
    subject: str
    clip: str
    label: str
    flow_name: str
    flow_path: Path
    samm_clip_dir: Path
    event_path: Path
    images_csv_path: Path
    onset_image_path: Path
    apex_image_path: Path
    onset_frame: int
    apex_frame: int
    onset_ts_ns: int
    apex_ts_ns: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate event-density maps aligned to the local SAMM shared-box whole-flow baseline. "
            "The script is standalone and does not import HTNet source files."
        )
    )
    parser.add_argument("--dataset", required=True, choices=["samm", "casme3_a"])
    parser.add_argument("--mode", required=True, choices=["D1", "D2", "D3"])
    parser.add_argument("--out-size", nargs=2, type=int, metavar=("H", "W"), required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--vis-dir", type=Path, default=DEFAULT_VIS_DIR)
    parser.add_argument("--flow-dir", type=Path, default=DEFAULT_FLOW_DIR)
    parser.add_argument("--combined-csv", type=Path, default=DEFAULT_COMBINED_CSV)
    parser.add_argument("--samm-root", type=Path, default=DEFAULT_SAMM_ROOT)
    parser.add_argument("--casme3-root", type=Path, default=DEFAULT_CASME3_ROOT)
    parser.add_argument("--detector-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-clips", type=int, default=0)
    parser.add_argument("--vis-count", type=int, default=5)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def normalize_subject(value: str) -> str:
    text = str(value).strip()
    return text.zfill(3) if text.isdigit() else text


def normalize_clip(value: str) -> str:
    return str(value).strip()


def flow_filename(subject: str, clip: str) -> str:
    return f"{normalize_subject(subject)}_{normalize_clip(clip)} .png"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_logger(log_path: Path) -> logging.Logger:
    ensure_dir(log_path.parent)
    logger = logging.getLogger(str(log_path))
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def resolve_detector_device(requested: str) -> str:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for MTCNN but torch.cuda.is_available() is False.")
        return "cuda:0"
    if requested == "cpu":
        return "cpu"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def extract_frame_id(filename: str) -> int | None:
    stem = Path(filename).stem
    if "_" not in stem:
        return None
    suffix = stem.rsplit("_", 1)[-1]
    if not suffix.isdigit():
        return None
    return int(suffix)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_samm_label_lookup(path: Path) -> Dict[tuple[str, str], Dict[str, str]]:
    lookup: Dict[tuple[str, str], Dict[str, str]] = {}
    for row in read_csv_rows(path):
        subject = normalize_subject(row["Subject"])
        clip = normalize_clip(row["Filename"])
        lookup[(subject, clip)] = row
    return lookup


def load_samm_combined_rows(path: Path) -> List[Dict[str, str]]:
    rows = []
    for row in read_csv_rows(path):
        if str(row.get("dataset", "")).strip().lower() != "samm":
            continue
        subject = normalize_subject(row["sub"])
        clip = normalize_clip(row["filename_o"])
        rows.append(
            {
                "dataset": "samm",
                "subject": subject,
                "clip": clip,
                "label": str(row["label"]).strip(),
                "flow_name": flow_filename(subject, clip),
            }
        )
    return rows


def read_images_csv(path: Path) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 2:
                continue
            mapping[str(row[1]).strip()] = int(row[0])
    return mapping


def build_image_frame_lookup(image_ts_lookup: Dict[str, int]) -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    for image_name in image_ts_lookup.keys():
        frame_id = extract_frame_id(image_name)
        if frame_id is None:
            continue
        mapping[frame_id] = image_name
    return mapping


def build_samm_records(args: argparse.Namespace, logger: logging.Logger) -> List[ClipRecord]:
    samm_root = args.samm_root.resolve()
    combined_csv = args.combined_csv.resolve()
    flow_dir = args.flow_dir.resolve()
    label_csv = samm_root / "SAMM" / "SAMM_fixed.csv"

    required_paths = [samm_root, combined_csv, flow_dir, label_csv]
    for required_path in required_paths:
        if not required_path.exists():
            raise FileNotFoundError(f"Required path not found: {required_path}")

    label_lookup = load_samm_label_lookup(label_csv)
    combined_rows = load_samm_combined_rows(combined_csv)
    if args.max_clips > 0:
        combined_rows = combined_rows[: args.max_clips]

    records: List[ClipRecord] = []
    for row in combined_rows:
        key = (row["subject"], row["clip"])
        if key not in label_lookup:
            logger.warning("Skipping SAMM row without label lookup: %s", row)
            continue
        label_row = label_lookup[key]
        onset_frame = int(label_row["Onset"])
        apex_frame = int(label_row["Apex"])
        clip_dir = samm_root / "SAMM" / row["subject"] / row["clip"]
        images_csv_path = clip_dir / "images.csv"
        if not images_csv_path.exists():
            logger.warning("Skipping SAMM clip without images.csv: %s", clip_dir)
            continue
        image_ts_lookup = read_images_csv(images_csv_path)
        image_frame_lookup = build_image_frame_lookup(image_ts_lookup)
        onset_name = image_frame_lookup.get(onset_frame)
        apex_name = image_frame_lookup.get(apex_frame)
        if onset_name is None or apex_name is None:
            logger.warning(
                "Skipping SAMM clip with missing onset/apex timestamp mapping: %s/%s",
                row["subject"],
                row["clip"],
            )
            continue
        onset_image_path = clip_dir / onset_name
        apex_image_path = clip_dir / apex_name
        if not onset_image_path.exists() or not apex_image_path.exists():
            logger.warning(
                "Skipping SAMM clip with missing onset/apex image: %s/%s",
                row["subject"],
                row["clip"],
            )
            continue
        event_path = samm_root / "events_npy" / row["subject"] / f"{row['clip']}.npy"
        records.append(
            ClipRecord(
                dataset="samm",
                subject=row["subject"],
                clip=row["clip"],
                label=row["label"],
                flow_name=row["flow_name"],
                flow_path=flow_dir / row["flow_name"],
                samm_clip_dir=clip_dir,
                event_path=event_path,
                images_csv_path=images_csv_path,
                onset_image_path=onset_image_path,
                apex_image_path=apex_image_path,
                onset_frame=onset_frame,
                apex_frame=apex_frame,
                onset_ts_ns=image_ts_lookup[onset_name],
                apex_ts_ns=image_ts_lookup[apex_name],
            )
        )
    return records


def select_box(boxes: np.ndarray | None) -> np.ndarray | None:
    if boxes is None:
        return None
    array = np.asarray(boxes, dtype=np.float32)
    if array.size == 0:
        return None
    if array.ndim == 1:
        return array.astype(np.float32)
    return array[0].astype(np.float32)


def detect_face_box(mtcnn: MTCNN, image_path: Path) -> np.ndarray | None:
    image = Image.open(image_path).convert("RGB")
    try:
        boxes, _ = mtcnn.detect(image)
    finally:
        image.close()
    return select_box(boxes)


def clamp_box(box: np.ndarray, width: int, height: int) -> np.ndarray:
    clipped = box.astype(np.float32).copy()
    clipped[0] = float(np.clip(clipped[0], 0.0, width - 1.0))
    clipped[1] = float(np.clip(clipped[1], 0.0, height - 1.0))
    clipped[2] = float(np.clip(clipped[2], clipped[0] + 1.0, width))
    clipped[3] = float(np.clip(clipped[3], clipped[1] + 1.0, height))
    return clipped


def build_mean_shared_box(
    onset_box: np.ndarray | None,
    apex_box: np.ndarray | None,
    width: int,
    height: int,
) -> tuple[np.ndarray | None, str]:
    if onset_box is None and apex_box is None:
        return None, "no_face_box"
    if onset_box is None:
        return clamp_box(apex_box, width, height), "apex_only"
    if apex_box is None:
        return clamp_box(onset_box, width, height), "onset_only"
    return clamp_box((onset_box + apex_box) / 2.0, width, height), "mean_shared"


def load_events(path: Path) -> np.ndarray:
    return np.load(path)


def filter_events_to_window(events: np.ndarray, onset_ts_ns: int, apex_ts_ns: int) -> np.ndarray:
    if events.size == 0:
        return events
    t0 = min(onset_ts_ns, apex_ts_ns)
    t1 = max(onset_ts_ns, apex_ts_ns)
    mask = (events[:, 2] >= t0) & (events[:, 2] <= t1)
    return events[mask]


def crop_events_to_box(events: np.ndarray, box: np.ndarray) -> np.ndarray:
    if events.size == 0:
        return events
    x1, y1, x2, y2 = box.tolist()
    mask = (
        (events[:, 0] >= x1)
        & (events[:, 0] < x2)
        & (events[:, 1] >= y1)
        & (events[:, 1] < y2)
    )
    return events[mask]


def density_histogram(
    events: np.ndarray,
    box: np.ndarray,
    out_h: int,
    out_w: int,
    polarity: int | None = None,
) -> np.ndarray:
    if events.size == 0:
        return np.zeros((out_h, out_w), dtype=np.float32)
    if polarity is not None:
        events = events[events[:, 3] == polarity]
    if events.size == 0:
        return np.zeros((out_h, out_w), dtype=np.float32)

    x1, y1, x2, y2 = box.tolist()
    crop_w = max(float(x2 - x1), 1.0)
    crop_h = max(float(y2 - y1), 1.0)
    x_local = events[:, 0].astype(np.float32) - float(x1)
    y_local = events[:, 1].astype(np.float32) - float(y1)
    hist, _, _ = np.histogram2d(
        y_local,
        x_local,
        bins=(out_h, out_w),
        range=[[0.0, crop_h], [0.0, crop_w]],
    )
    hist = np.log1p(hist.astype(np.float32))
    max_value = float(hist.max())
    if max_value > 0.0:
        hist = hist / max_value
    return hist.astype(np.float32)


def generate_density(
    mode: str,
    events_window: np.ndarray,
    box: np.ndarray,
    out_h: int,
    out_w: int,
) -> np.ndarray:
    mode_upper = mode.upper()
    if mode_upper == "D1":
        density = density_histogram(events_window, box, out_h, out_w)
        return density[np.newaxis, :, :]
    if mode_upper == "D2":
        if events_window.size == 0:
            return np.zeros((1, out_h, out_w), dtype=np.float32)
        index_splits = np.array_split(np.arange(events_window.shape[0]), 4)
        maps = []
        for index_group in index_splits:
            if len(index_group) == 0:
                maps.append(np.zeros((out_h, out_w), dtype=np.float32))
                continue
            maps.append(density_histogram(events_window[index_group], box, out_h, out_w))
        stacked = np.stack(maps, axis=0)
        return np.max(stacked, axis=0, keepdims=True).astype(np.float32)
    if mode_upper == "D3":
        on_map = density_histogram(events_window, box, out_h, out_w, polarity=1)
        off_map = density_histogram(events_window, box, out_h, out_w, polarity=0)
        return np.stack([on_map, off_map], axis=0).astype(np.float32)
    raise ValueError(f"Unsupported mode: {mode}")


def save_density(path: Path, density: np.ndarray) -> None:
    ensure_dir(path.parent)
    np.save(path, density.astype(np.float32))


def read_flow_channels(flow_path: Path) -> Dict[str, np.ndarray] | None:
    image = cv2.imread(str(flow_path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    return {
        "u": image[:, :, 0].astype(np.float32),
        "v": image[:, :, 1].astype(np.float32),
        "mag": image[:, :, 2].astype(np.float32),
    }


def choose_visualization_rows(rows: Sequence[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    successful = [row for row in rows if row.get("status") == "ok"]
    if not successful or limit <= 0:
        return []

    selected: List[Dict[str, Any]] = []
    used = set()
    covered_subjects = set()

    for row in successful:
        if row["subject"] in covered_subjects:
            continue
        selected.append(row)
        used.add((row["subject"], row["clip"]))
        covered_subjects.add(row["subject"])
        if len(selected) >= min(limit, 2):
            break

    for row in successful:
        key = (row["subject"], row["clip"])
        if key in used:
            continue
        selected.append(row)
        used.add(key)
        if len(selected) >= limit:
            break
    return selected[:limit]


def render_visualization(
    record_row: Dict[str, Any],
    vis_dir: Path,
    logger: logging.Logger,
) -> Path | None:
    flow_path = Path(record_row["flow_path"])
    density_path = Path(record_row["density_path"])
    channels = read_flow_channels(flow_path)
    if channels is None:
        logger.warning("Visualization skipped because flow image is missing: %s", flow_path)
        return None
    density = np.load(density_path)
    density_d1 = density[0] if density.ndim == 3 else density

    ensure_dir(vis_dir)
    vis_path = vis_dir / f"{record_row['dataset']}_{record_row['subject']}_{record_row['clip']}.png"
    figure, axes = plt.subplots(1, 4, figsize=(14, 4))
    axes[0].imshow(channels["u"], cmap="coolwarm")
    axes[0].set_title("Flow u")
    axes[1].imshow(channels["v"], cmap="coolwarm")
    axes[1].set_title("Flow v")
    axes[2].imshow(density_d1, cmap="hot")
    axes[2].set_title("Event D1")
    axes[3].imshow(channels["mag"], cmap="gray")
    axes[3].imshow(density_d1, cmap="Reds", alpha=0.55)
    axes[3].set_title("Overlay")
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle(
        (
            f"{record_row['dataset']} {record_row['subject']}/{record_row['clip']} | "
            f"box={record_row['box_method']} | "
            f"window_events={record_row['window_events']} | "
            f"cropped_events={record_row['cropped_events']}"
        ),
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(vis_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return vis_path


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )


def save_manifest(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(str(key))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            serialized = {}
            for key, value in row.items():
                if isinstance(value, Path):
                    serialized[key] = str(value)
                elif isinstance(value, np.ndarray):
                    serialized[key] = json.dumps(value.tolist(), ensure_ascii=False)
                else:
                    serialized[key] = value
            writer.writerow(serialized)


def append_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=json_default) + "\n")


def compute_dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def run_samm(args: argparse.Namespace, logger: logging.Logger) -> Dict[str, Any]:
    out_h, out_w = args.out_size
    out_dir = args.out_dir.resolve()
    vis_dir = args.vis_dir.resolve()
    records = build_samm_records(args, logger)
    if not records:
        raise RuntimeError("No SAMM records were built for Stage 1.")

    detector_device = resolve_detector_device(args.detector_device)
    mtcnn = MTCNN(
        margin=0,
        image_size=160,
        select_largest=True,
        keep_all=False,
        post_process=False,
        device=detector_device,
    )

    manifest_rows: List[Dict[str, Any]] = []
    skip_rows: List[Dict[str, Any]] = []
    visualizations: List[str] = []
    start_time = time.time()

    logger.info("dataset=samm mode=%s clips=%d out_dir=%s", args.mode, len(records), out_dir)
    logger.info("flow_dir=%s", args.flow_dir.resolve())
    logger.info("combined_csv=%s", args.combined_csv.resolve())
    logger.info("detector_device=%s", detector_device)
    logger.info("out_size=(%d, %d)", out_h, out_w)

    for record in records:
        clip_out_dir = out_dir / record.subject / record.clip
        density_path = clip_out_dir / f"{args.mode}.npy"
        row: Dict[str, Any] = {
            "dataset": record.dataset,
            "subject": record.subject,
            "clip": record.clip,
            "label": record.label,
            "flow_name": record.flow_name,
            "flow_path": str(record.flow_path),
            "event_path": str(record.event_path),
            "density_path": str(density_path),
            "mode": args.mode,
            "out_h": out_h,
            "out_w": out_w,
            "onset_frame": record.onset_frame,
            "apex_frame": record.apex_frame,
            "onset_ts_ns": record.onset_ts_ns,
            "apex_ts_ns": record.apex_ts_ns,
        }

        if args.skip_existing and density_path.exists():
            loaded = np.load(density_path)
            row.update(
                {
                    "status": "existing",
                    "k": int(loaded.shape[0]),
                    "window_events": "",
                    "cropped_events": "",
                    "box_method": "",
                }
            )
            manifest_rows.append(row)
            continue

        if not record.event_path.exists():
            row.update({"status": "skip_missing_event"})
            skip_rows.append(row)
            manifest_rows.append(row)
            logger.warning("Skip missing event file: %s", record.event_path)
            continue
        if not record.flow_path.exists():
            row.update({"status": "skip_missing_flow"})
            skip_rows.append(row)
            manifest_rows.append(row)
            logger.warning("Skip missing flow file: %s", record.flow_path)
            continue

        onset_img = cv2.imread(str(record.onset_image_path), cv2.IMREAD_COLOR)
        apex_img = cv2.imread(str(record.apex_image_path), cv2.IMREAD_COLOR)
        if onset_img is None or apex_img is None:
            row.update({"status": "skip_missing_rgb"})
            skip_rows.append(row)
            manifest_rows.append(row)
            logger.warning("Skip missing RGB frame for %s/%s", record.subject, record.clip)
            continue

        image_height, image_width = onset_img.shape[:2]
        onset_box = detect_face_box(mtcnn, record.onset_image_path)
        apex_box = detect_face_box(mtcnn, record.apex_image_path)
        shared_box, box_method = build_mean_shared_box(onset_box, apex_box, image_width, image_height)
        if shared_box is None:
            row.update({"status": "skip_no_face_box", "box_method": box_method})
            skip_rows.append(row)
            manifest_rows.append(row)
            logger.warning("Skip missing face box for %s/%s", record.subject, record.clip)
            continue

        events = load_events(record.event_path)
        window_events = filter_events_to_window(events, record.onset_ts_ns, record.apex_ts_ns)
        cropped_events = crop_events_to_box(window_events, shared_box)
        density = generate_density(args.mode, cropped_events, shared_box, out_h, out_w)
        save_density(density_path, density)

        row.update(
            {
                "status": "ok",
                "k": int(density.shape[0]),
                "box_method": box_method,
                "shared_box_xyxy": [round(float(value), 3) for value in shared_box.tolist()],
                "window_events": int(window_events.shape[0]),
                "cropped_events": int(cropped_events.shape[0]),
            }
        )
        manifest_rows.append(row)

    if args.mode.upper() == "D1":
        selected_rows = choose_visualization_rows(manifest_rows, args.vis_count)
        for row in selected_rows:
            vis_path = render_visualization(row, vis_dir, logger)
            if vis_path is not None:
                visualizations.append(str(vis_path))

    elapsed_seconds = time.time() - start_time
    summary = {
        "dataset": "samm",
        "mode": args.mode,
        "status": "ok",
        "clip_count": len(records),
        "ok_count": sum(1 for row in manifest_rows if row.get("status") == "ok"),
        "existing_count": sum(1 for row in manifest_rows if row.get("status") == "existing"),
        "skip_count": sum(1 for row in manifest_rows if str(row.get("status", "")).startswith("skip")),
        "elapsed_seconds": elapsed_seconds,
        "out_size": [out_h, out_w],
        "flow_dir": str(args.flow_dir.resolve()),
        "combined_csv": str(args.combined_csv.resolve()),
        "samm_root": str(args.samm_root.resolve()),
        "detector_device": detector_device,
        "cache_size_bytes": compute_dir_size_bytes(out_dir),
        "visualizations": visualizations,
        "manifest_path": str(out_dir / f"manifest_{args.mode}.csv"),
        "skip_log_path": str(out_dir / f"skips_{args.mode}.jsonl"),
    }

    save_manifest(out_dir / f"manifest_{args.mode}.csv", manifest_rows)
    append_jsonl(out_dir / f"skips_{args.mode}.jsonl", skip_rows)
    save_json(out_dir / f"summary_{args.mode}.json", summary)
    logger.info(
        "SAMM done mode=%s ok=%d skip=%d elapsed=%.2fs",
        args.mode,
        summary["ok_count"],
        summary["skip_count"],
        elapsed_seconds,
    )
    return summary


def run_casme3_a(args: argparse.Namespace, logger: logging.Logger) -> Dict[str, Any]:
    out_dir = args.out_dir.resolve()
    ensure_dir(out_dir)
    bag_paths = sorted(args.casme3_root.resolve().glob("*.bag"))
    import_errors: Dict[str, str] = {}
    for module_name in ("rosbag", "rosbags"):
        try:
            __import__(module_name)
        except Exception as exc:
            import_errors[module_name] = repr(exc)

    first_bag = str(bag_paths[0]) if bag_paths else ""
    summary = {
        "dataset": "casme3_a",
        "mode": args.mode,
        "status": "blocked",
        "reason": "raw_bag_reader_unavailable",
        "out_size": list(args.out_size),
        "casme3_root": str(args.casme3_root.resolve()),
        "bag_count_probe": len(bag_paths),
        "first_bag": first_bag,
        "import_errors": import_errors,
        "cache_size_bytes": compute_dir_size_bytes(out_dir),
    }
    save_json(out_dir / f"summary_{args.mode}.json", summary)
    append_jsonl(
        out_dir / f"skips_{args.mode}.jsonl",
        [
            {
                "dataset": "casme3_a",
                "mode": args.mode,
                "status": "blocked",
                "reason": "raw_bag_reader_unavailable",
                "first_bag": first_bag,
                "import_errors": import_errors,
            }
        ],
    )
    logger.warning(
        "CASME3_A blocked for mode=%s because no ROS bag reader is available in the current Stage 1 environment.",
        args.mode,
    )
    return summary


def main() -> None:
    args = parse_args()
    if args.out_dir is None:
        args.out_dir = DEFAULT_CACHE_ROOT / args.dataset

    log_path = DEFAULT_LOG_DIR / f"stage1_{args.dataset}_{args.mode.lower()}_run.log"
    logger = build_logger(log_path)
    logger.info("script=%s", SCRIPT_PATH)
    logger.info("work_root=%s", WORK_ROOT)
    logger.info("log_path=%s", log_path)
    logger.info("python=%s", sys.executable)
    logger.info("cuda_available=%s", torch.cuda.is_available())
    if torch.cuda.is_available():
        logger.info("cuda_name=%s", torch.cuda.get_device_name(0))

    if args.dataset == "samm":
        summary = run_samm(args, logger)
    else:
        summary = run_casme3_a(args, logger)

    logger.info("summary=%s", json.dumps(summary, ensure_ascii=False, default=json_default))


if __name__ == "__main__":
    main()
