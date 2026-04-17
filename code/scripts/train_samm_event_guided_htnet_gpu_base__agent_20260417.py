from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from legacy_gpu_bootstrap__agent_20260417 import HTNET_ROOT, bootstrap

bootstrap()

if str(HTNET_ROOT) not in sys.path:
    sys.path.insert(0, str(HTNET_ROOT))

import cv2
import numpy as np
import torch
import torch.nn as nn
from facenet_pytorch import MTCNN
from torch.utils.data import DataLoader, TensorDataset

from Model import HTNet


DEFAULT_PREPARED_DIR = HTNET_ROOT / "path1" / "prepared" / "samm_133_three_norm_u_v_os"
DEFAULT_WHOLE_FLOW_DIR = HTNET_ROOT / "datasets" / "STSNet_whole_norm_u_v_os"
DEFAULT_COMBINED_IMAGES_DIR = HTNET_ROOT / "datasets" / "combined_datasets_whole"
DEFAULT_COMBINED_CSV = HTNET_ROOT / "combined_3_class2_for_optical_flow.csv"
DEFAULT_OUTPUT_ROOT = Path(r"D:\path2\outputs\samm_gpu_base")
DEFAULT_WEIGHTS_ROOT = Path(r"D:\path2\weights\samm_gpu_base")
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
class SubjectRunResult:
    subject: str
    num_train: int
    num_test: int
    best_epoch: int
    final_acc: float
    best_acc: float
    final_loss: float
    best_loss: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a SAMM-only LOSO HTNet branch on whole-flow images with a GPU-first runtime bridge."
        )
    )
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--whole-flow-dir", type=Path, default=DEFAULT_WHOLE_FLOW_DIR)
    parser.add_argument("--combined-images-dir", type=Path, default=DEFAULT_COMBINED_IMAGES_DIR)
    parser.add_argument("--combined-csv", type=Path, default=DEFAULT_COMBINED_CSV)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-subjects", type=int, default=0)
    parser.add_argument("--save-weights", action="store_true")
    return parser.parse_args()


def normalize_subject(value: str) -> str:
    text = str(value).strip()
    return text.zfill(3) if text.isdigit() else text


def flow_filename(subject: str, filename: str) -> str:
    return f"{normalize_subject(subject)}_{str(filename).strip()} .png"


def reset_weights(module: nn.Module) -> None:
    for layer in module.children():
        if hasattr(layer, "reset_parameters"):
            layer.reset_parameters()


def confusion_matrix_binary(gt: Sequence[int], pred: Sequence[int]) -> Tuple[float, float | None]:
    tp = fp = fn = tn = 0
    for truth, guess in zip(gt, pred):
        if truth == 1 and guess == 1:
            tp += 1
        elif truth == 0 and guess == 1:
            fp += 1
        elif truth == 1 and guess == 0:
            fn += 1
        else:
            tn += 1
    denominator = (2 * tp) + fp + fn
    f1_score = 0.0 if denominator == 0 else (2 * tp) / denominator
    positives = sum(1 for value in gt if value == 1)
    average_recall = None if positives == 0 else tp / positives
    return float(f1_score), average_recall


def recognition_evaluation(final_gt: Sequence[int], final_pred: Sequence[int]) -> Tuple[float, float]:
    label_dict = {"negative": 0, "positive": 1, "surprise": 2}
    f1_list: List[float] = []
    ar_list: List[float] = []
    for emotion_index in label_dict.values():
        gt_recog = [1 if value == emotion_index else 0 for value in final_gt]
        pred_recog = [1 if value == emotion_index else 0 for value in final_pred]
        f1_recog, ar_recog = confusion_matrix_binary(gt_recog, pred_recog)
        f1_list.append(float(f1_recog))
        if ar_recog is not None:
            ar_list.append(float(ar_recog))
    return float(np.mean(f1_list)), float(np.mean(ar_list))


def accuracy_score(gt: Sequence[int], pred: Sequence[int]) -> float:
    gt_array = np.asarray(gt)
    pred_array = np.asarray(pred)
    if gt_array.size == 0:
        return 0.0
    return float((gt_array == pred_array).mean())


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> Tuple[torch.device, str]:
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda"), "cuda:0"
    if device_name == "cpu":
        return torch.device("cpu"), "cpu"
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda:0"
    return torch.device("cpu"), "cpu"


def build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(str(log_path))
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def list_subjects(prepared_dir: Path) -> List[str]:
    subjects = [item.name for item in prepared_dir.iterdir() if item.is_dir()]
    return sorted(subjects)


def collect_required_flow_names(prepared_dir: Path, subjects: Sequence[str]) -> List[str]:
    flow_names = set()
    for subject in subjects:
        for split_name in ("u_train", "u_test"):
            split_dir = prepared_dir / subject / split_name
            for label_dir in sorted(split_dir.iterdir()):
                for file_path in sorted(label_dir.iterdir()):
                    if file_path.is_file():
                        flow_names.add(file_path.name)
    return sorted(flow_names)


def load_combined_rows(
    combined_csv_path: Path,
    required_flow_names: Sequence[str],
) -> List[dict]:
    required_name_set = set(required_flow_names)
    filtered_rows: List[dict] = []
    seen_names = set()
    with combined_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            subject = normalize_subject(row["sub"])
            filename = str(row["filename_o"]).strip()
            flow_name = flow_filename(subject, filename)
            if flow_name not in required_name_set:
                continue
            filtered_rows.append(
                {
                    "subject": subject,
                    "filename": filename,
                    "flow_name": flow_name,
                    "imagename": str(row["imagename"]).strip(),
                }
            )
            seen_names.add(flow_name)
    missing_names = sorted(required_name_set.difference(seen_names))
    if missing_names:
        raise FileNotFoundError(
            "Missing combined CSV rows for flow files: %s" % ", ".join(missing_names[:10])
        )
    return filtered_rows


def whole_face_block_coordinates(
    combined_csv_path: Path,
    combined_images_dir: Path,
    mtcnn_device: str,
    required_flow_names: Sequence[str],
) -> Dict[str, np.ndarray]:
    filtered_rows = load_combined_rows(combined_csv_path, required_flow_names)
    mtcnn = MTCNN(
        margin=0,
        image_size=28,
        select_largest=True,
        post_process=False,
        device=mtcnn_device,
    )

    face_block_coordinates: Dict[str, np.ndarray] = {}
    for row in filtered_rows:
        image_path = combined_images_dir / row["imagename"]
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Failed to read combined image: {image_path}")
        resized_image = cv2.resize(image, (28, 28), interpolation=cv2.INTER_AREA)
        _, _, batch_landmarks = mtcnn.detect(resized_image, landmarks=True)
        if batch_landmarks is None:
            batch_landmarks = np.array([CANONICAL_LANDMARKS.copy()])

        landmarks = np.asarray(batch_landmarks[0], dtype=np.float32)
        landmarks = np.clip(landmarks, 7, 21).astype(int)
        face_block_coordinates[row["flow_name"]] = landmarks
    return face_block_coordinates


def crop_block_like_htnet(flow_image: np.ndarray, coordinate: np.ndarray) -> np.ndarray:
    return flow_image[
        coordinate[0] - 7 : coordinate[0] + 7,
        coordinate[1] - 7 : coordinate[1] + 7,
    ]


def build_four_part_flow(
    whole_flow_dir: Path,
    face_block_coordinates: Dict[str, np.ndarray],
    required_flow_names: Sequence[str],
) -> Dict[str, np.ndarray]:
    four_part_flows: Dict[str, np.ndarray] = {}
    missing_files: List[str] = []
    for flow_name in required_flow_names:
        flow_path = whole_flow_dir / flow_name
        flow_image = cv2.imread(str(flow_path))
        if flow_image is None:
            missing_files.append(flow_name)
            continue

        coordinates = face_block_coordinates[flow_name]
        left_eye = crop_block_like_htnet(flow_image, coordinates[0])
        right_eye = crop_block_like_htnet(flow_image, coordinates[1])
        mouth_left = crop_block_like_htnet(flow_image, coordinates[3])
        mouth_right = crop_block_like_htnet(flow_image, coordinates[4])
        top_row = cv2.hconcat([left_eye, right_eye])
        bottom_row = cv2.hconcat([mouth_left, mouth_right])
        four_part_flows[flow_name] = cv2.vconcat([top_row, bottom_row])

    if missing_files:
        raise FileNotFoundError(
            "Missing whole-flow files: %s" % ", ".join(missing_files[:10])
        )
    return four_part_flows


def load_split(
    prepared_dir: Path,
    subject: str,
    split_name: str,
) -> Tuple[List[str], List[int]]:
    filenames: List[str] = []
    labels: List[int] = []
    split_dir = prepared_dir / subject / split_name
    for label_dir in sorted(split_dir.iterdir(), key=lambda path: path.name):
        label = int(label_dir.name)
        for file_path in sorted(label_dir.iterdir(), key=lambda path: path.name):
            if file_path.is_file():
                filenames.append(file_path.name)
                labels.append(label)
    return filenames, labels


def tensors_from_filenames(
    filenames: Sequence[str], labels: Sequence[int], flow_lookup: Dict[str, np.ndarray]
) -> TensorDataset:
    images = np.stack([flow_lookup[name] for name in filenames], axis=0)
    tensor_x = torch.from_numpy(images).permute(0, 3, 1, 2).float()
    tensor_y = torch.tensor(labels, dtype=torch.long)
    return TensorDataset(tensor_x, tensor_y)


def create_model(device: torch.device) -> HTNet:
    model = HTNet(
        image_size=28,
        patch_size=7,
        dim=256,
        heads=3,
        num_hierarchies=3,
        block_repeats=(2, 2, 8),
        num_classes=3,
    )
    model.apply(reset_weights)
    return model.to(device)


def evaluate_model(
    model: HTNet,
    dataloader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
) -> Tuple[float, float, List[int], List[int]]:
    model.eval()
    pin_memory = device.type == "cuda"
    total_loss = 0.0
    num_correct = 0
    num_examples = 0
    all_preds: List[int] = []
    all_gt: List[int] = []
    with torch.no_grad():
        for batch in dataloader:
            x = batch[0].to(device, non_blocking=pin_memory)
            y = batch[1].to(device, non_blocking=pin_memory)
            logits = model(x)
            loss = loss_fn(logits, y)
            preds = torch.max(logits, 1)[1]
            total_loss += float(loss.item()) * x.size(0)
            num_correct += int((preds == y).sum().item())
            num_examples += int(y.shape[0])
            all_preds.extend(preds.cpu().tolist())
            all_gt.extend(y.cpu().tolist())
    average_loss = total_loss / max(num_examples, 1)
    accuracy = num_correct / max(num_examples, 1)
    return average_loss, accuracy, all_preds, all_gt


def train_one_subject(
    subject: str,
    prepared_dir: Path,
    flow_lookup: Dict[str, np.ndarray],
    device: torch.device,
    seed: int,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    save_weight_path: Path | None,
    logger: logging.Logger,
) -> Tuple[SubjectRunResult, List[dict]]:
    train_files, y_train = load_split(prepared_dir, subject, "u_train")
    test_files, y_test = load_split(prepared_dir, subject, "u_test")
    if not train_files or not test_files:
        raise ValueError(f"Subject {subject} has an empty split")

    model = create_model(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    dataset_train = tensors_from_filenames(train_files, y_train, flow_lookup)
    dataset_test = tensors_from_filenames(test_files, y_test, flow_lookup)
    generator = torch.Generator()
    generator.manual_seed(seed)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        dataset_train,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        dataset_test,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=pin_memory,
    )

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_preds: List[int] = []
    final_preds: List[int] = []
    final_val_acc = 0.0
    final_val_loss = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        num_train_correct = 0
        num_train_examples = 0
        for batch in train_loader:
            optimizer.zero_grad()
            x = batch[0].to(device, non_blocking=pin_memory)
            y = batch[1].to(device, non_blocking=pin_memory)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

            preds = torch.max(logits, 1)[1]
            train_loss += float(loss.item()) * x.size(0)
            num_train_correct += int((preds == y).sum().item())
            num_train_examples += int(x.shape[0])

        train_loss = train_loss / max(num_train_examples, 1)
        train_acc = num_train_correct / max(num_train_examples, 1)
        val_loss, val_acc, val_preds, val_gt = evaluate_model(model, test_loader, device, loss_fn)
        final_preds = val_preds
        final_val_acc = val_acc
        final_val_loss = val_loss

        if val_gt != y_test:
            raise RuntimeError(f"Validation GT mismatch for subject {subject}")

        if val_acc > best_val_acc or (abs(val_acc - best_val_acc) <= 1e-12 and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_preds = list(val_preds)

        logger.info(
            "subject=%s epoch=%03d/%03d train_loss=%.4f train_acc=%.4f val_loss=%.4f val_acc=%.4f best_epoch=%03d best_acc=%.4f",
            subject,
            epoch,
            epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            best_epoch,
            best_val_acc,
        )

    if save_weight_path is not None:
        save_weight_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_weight_path)

    subject_result = SubjectRunResult(
        subject=subject,
        num_train=len(train_files),
        num_test=len(test_files),
        best_epoch=best_epoch,
        final_acc=final_val_acc,
        best_acc=best_val_acc,
        final_loss=final_val_loss,
        best_loss=best_val_loss,
    )
    prediction_rows: List[dict] = []
    for index, flow_name in enumerate(test_files):
        prediction_rows.append(
            {
                "subject": subject,
                "flow_filename": flow_name,
                "gt": int(y_test[index]),
                "final_pred": int(final_preds[index]),
                "best_pred": int(best_preds[index]),
                "best_epoch": best_epoch,
            }
        )
    return subject_result, prediction_rows


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_rows_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                columns.append(str(key))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    prepared_dir = args.prepared_dir.resolve()
    whole_flow_dir = args.whole_flow_dir.resolve()
    combined_images_dir = args.combined_images_dir.resolve()
    combined_csv_path = args.combined_csv.resolve()
    output_root = args.output_root.resolve()
    weights_root = args.weights_root.resolve()

    for required_path in (prepared_dir, whole_flow_dir, combined_images_dir, combined_csv_path):
        if not required_path.exists():
            raise FileNotFoundError(f"Required path not found: {required_path}")

    subjects = list_subjects(prepared_dir)
    if args.max_subjects > 0:
        subjects = subjects[: args.max_subjects]
    if not subjects:
        raise ValueError(f"No subject folders found in {prepared_dir}")

    seed_output_dir = output_root / f"seed_{args.seed}"
    seed_output_dir.mkdir(parents=True, exist_ok=True)
    seed_weights_dir = weights_root / f"seed_{args.seed}"
    log_path = seed_output_dir / "train.log"
    logger = build_logger(log_path)

    set_seed(args.seed)
    device, mtcnn_device = resolve_device(args.device)
    logger.info("seed=%d device=%s subjects=%d", args.seed, device, len(subjects))
    if device.type == "cuda":
        logger.info("cuda_name=%s", torch.cuda.get_device_name(0))
    logger.info("prepared_dir=%s", prepared_dir)
    logger.info("whole_flow_dir=%s", whole_flow_dir)
    logger.info("combined_images_dir=%s", combined_images_dir)
    logger.info("combined_csv=%s", combined_csv_path)

    start_time = time.time()
    required_flow_names = collect_required_flow_names(prepared_dir, subjects)
    logger.info("required_guided_flows=%d", len(required_flow_names))
    face_block_coordinates = whole_face_block_coordinates(
        combined_csv_path=combined_csv_path,
        combined_images_dir=combined_images_dir,
        mtcnn_device=mtcnn_device,
        required_flow_names=required_flow_names,
    )
    four_part_flows = build_four_part_flow(
        whole_flow_dir=whole_flow_dir,
        face_block_coordinates=face_block_coordinates,
        required_flow_names=required_flow_names,
    )

    final_gt: List[int] = []
    final_pred: List[int] = []
    best_pred: List[int] = []
    prediction_rows: List[dict] = []
    subject_results: List[SubjectRunResult] = []

    for subject in subjects:
        logger.info("starting_subject=%s", subject)
        weight_path = seed_weights_dir / f"{subject}.pth" if args.save_weights else None
        subject_result, subject_prediction_rows = train_one_subject(
            subject=subject,
            prepared_dir=prepared_dir,
            flow_lookup=four_part_flows,
            device=device,
            seed=args.seed,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            save_weight_path=weight_path,
            logger=logger,
        )
        subject_results.append(subject_result)
        prediction_rows.extend(subject_prediction_rows)
        final_gt.extend([row["gt"] for row in subject_prediction_rows])
        final_pred.extend([row["final_pred"] for row in subject_prediction_rows])
        best_pred.extend([row["best_pred"] for row in subject_prediction_rows])
        logger.info(
            "finished_subject=%s num_test=%d final_acc=%.4f best_acc=%.4f best_epoch=%d",
            subject_result.subject,
            subject_result.num_test,
            subject_result.final_acc,
            subject_result.best_acc,
            subject_result.best_epoch,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    final_uf1, final_uar = recognition_evaluation(final_gt, final_pred)
    best_uf1, best_uar = recognition_evaluation(final_gt, best_pred)
    final_acc = accuracy_score(final_gt, final_pred)
    best_acc = accuracy_score(final_gt, best_pred)
    elapsed_seconds = time.time() - start_time

    metrics_base = {
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "device": str(device),
        "prepared_dir": str(prepared_dir),
        "whole_flow_dir": str(whole_flow_dir),
        "combined_images_dir": str(combined_images_dir),
        "combined_csv": str(combined_csv_path),
        "num_subjects": len(subjects),
        "num_samples": len(final_gt),
        "elapsed_seconds": elapsed_seconds,
        "subject_results": [asdict(result) for result in subject_results],
    }
    metrics_final = {**metrics_base, "metric_set": "final", "uar": final_uar, "uf1": final_uf1, "acc": final_acc}
    metrics_best = {**metrics_base, "metric_set": "best", "uar": best_uar, "uf1": best_uf1, "acc": best_acc}
    combined_results = {"final": metrics_final, "best": metrics_best}

    save_json(seed_output_dir / "metrics_final.json", metrics_final)
    save_json(seed_output_dir / "metrics_best.json", metrics_best)
    save_json(seed_output_dir / "full_results.json", combined_results)
    write_rows_csv(seed_output_dir / "predictions.csv", prediction_rows)
    (seed_output_dir / "smoke_test.log").write_text("This seed run completed successfully.\n", encoding="utf-8")

    logger.info("seed=%d final_uar=%.4f final_acc=%.4f final_uf1=%.4f", args.seed, final_uar, final_acc, final_uf1)
    logger.info("seed=%d best_uar=%.4f best_acc=%.4f best_uf1=%.4f", args.seed, best_uar, best_acc, best_uf1)
    logger.info("elapsed_seconds=%.2f", elapsed_seconds)


if __name__ == "__main__":
    main()
