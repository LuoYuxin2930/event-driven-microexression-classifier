from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


HTNET_PATH1 = Path(r"C:\Users\win11\Desktop\evet_camera\code\HTNet\path1")
if str(HTNET_PATH1) not in sys.path:
    sys.path.insert(0, str(HTNET_PATH1))

import train_samm_event_guided_htnet as base_train  # noqa: E402


DEFAULT_WHOLE_FLOW_DIR = Path(
    r"D:\path1\outputs\samm_event_guided_shared_box_surprise_v2\guided_whole_flow"
)
DEFAULT_OUTPUT_ROOT = Path(
    r"D:\path1\outputs\samm_event_guided_shared_box_surprise_v2_asym_focal_noise_v1_train"
)
DEFAULT_WEIGHTS_ROOT = Path(
    r"D:\path1\v5\samm_event_guided_shared_box_surprise_v2_asym_focal_noise_v1"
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
    train_class_counts: List[int]
    train_class_weights: List[float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a SAMM-only LOSO HTNet branch with asymmetric class-aware focal loss "
            "and additive Gaussian input noise."
        )
    )
    parser.add_argument("--prepared-dir", type=Path, default=base_train.DEFAULT_PREPARED_DIR)
    parser.add_argument("--whole-flow-dir", type=Path, default=DEFAULT_WHOLE_FLOW_DIR)
    parser.add_argument(
        "--combined-images-dir",
        type=Path,
        default=base_train.DEFAULT_COMBINED_IMAGES_DIR,
    )
    parser.add_argument("--combined-csv", type=Path, default=base_train.DEFAULT_COMBINED_CSV)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-subjects", type=int, default=0)
    parser.add_argument("--save-weights", action="store_true")
    parser.add_argument(
        "--class-weight-mode",
        type=str,
        choices=["none", "inverse_sqrt", "effective_num"],
        default="inverse_sqrt",
    )
    parser.add_argument("--class-balance-beta", type=float, default=0.995)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--neg-weight-scale", type=float, default=0.90)
    parser.add_argument("--pos-weight-scale", type=float, default=1.15)
    parser.add_argument("--sur-weight-scale", type=float, default=1.15)
    parser.add_argument("--gamma-negative", type=float, default=2.00)
    parser.add_argument("--gamma-positive", type=float, default=1.25)
    parser.add_argument("--gamma-surprise", type=float, default=1.25)
    parser.add_argument(
        "--noise-std",
        type=float,
        default=1.0,
        help="Gaussian noise std in raw 0-255 flow intensity units.",
    )
    parser.add_argument(
        "--noise-final-scale",
        type=float,
        default=0.5,
        help="Linear decay end scale for noise std at the last epoch.",
    )
    parser.add_argument("--noise-prob", type=float, default=1.0)
    return parser.parse_args()


def compute_class_weights(
    labels: Sequence[int],
    mode: str,
    beta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=3).astype(np.float32)
    if mode == "none":
        weights = np.ones(3, dtype=np.float32)
        return counts, weights

    if mode == "inverse_sqrt":
        weights = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    elif mode == "effective_num":
        weights = np.zeros(3, dtype=np.float32)
        for index, count in enumerate(counts):
            if count > 0:
                weights[index] = (1.0 - beta) / (1.0 - beta ** float(count))
    else:
        raise ValueError(f"Unsupported class-weight mode: {mode}")

    valid = weights > 0
    if valid.any():
        weights[valid] = weights[valid] * (float(valid.sum()) / float(weights[valid].sum()))
    else:
        weights = np.ones(3, dtype=np.float32)
    return counts, weights.astype(np.float32)


def current_noise_std(
    epoch: int,
    epochs: int,
    base_std: float,
    final_scale: float,
) -> float:
    if epochs <= 1:
        return base_std
    progress = float(epoch - 1) / float(epochs - 1)
    scale = 1.0 - progress * (1.0 - final_scale)
    return max(0.0, base_std * scale)


def apply_input_noise(
    x: torch.Tensor,
    std: float,
    prob: float,
) -> torch.Tensor:
    if std <= 0.0 or prob <= 0.0:
        return x
    sample_mask = (
        torch.rand((x.shape[0], 1, 1, 1), device=x.device, dtype=x.dtype) < float(prob)
    ).to(x.dtype)
    noise = torch.randn_like(x) * float(std)
    augmented = x + sample_mask * noise
    return augmented.clamp_(0.0, 255.0)


def build_scaled_class_weights(args: argparse.Namespace, base_weights: np.ndarray) -> np.ndarray:
    scaled = np.asarray(base_weights, dtype=np.float32).copy()
    scaled[0] *= float(args.neg_weight_scale)
    scaled[1] *= float(args.pos_weight_scale)
    scaled[2] *= float(args.sur_weight_scale)
    valid = scaled > 0
    if valid.any():
        scaled[valid] = scaled[valid] * (float(valid.sum()) / float(scaled[valid].sum()))
    return scaled.astype(np.float32)


class AsymmetricClasswiseFocalLoss(nn.Module):
    def __init__(
        self,
        class_weights: torch.Tensor,
        gammas: torch.Tensor,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights.detach().clone())
        self.register_buffer("gammas", gammas.detach().clone())
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_per_sample = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        probs = F.softmax(logits, dim=1)
        target_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp_(1e-8, 1.0)
        sample_gamma = self.gammas.gather(0, targets)
        focal_factor = (1.0 - target_probs) ** sample_gamma
        return (focal_factor * ce_per_sample).mean()


def build_loss_fn(args: argparse.Namespace, class_weights: torch.Tensor) -> nn.Module:
    gammas = torch.tensor(
        [args.gamma_negative, args.gamma_positive, args.gamma_surprise],
        dtype=torch.float32,
        device=class_weights.device,
    )
    return AsymmetricClasswiseFocalLoss(
        class_weights=class_weights,
        gammas=gammas,
        label_smoothing=float(args.label_smoothing),
    )


def train_one_subject(
    subject: str,
    prepared_dir: Path,
    flow_lookup: Dict[str, np.ndarray],
    device: torch.device,
    seed: int,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    train_args: argparse.Namespace,
    save_weight_path: Path | None,
    logger: logging.Logger,
) -> Tuple[SubjectRunResult, List[dict]]:
    train_files, y_train = base_train.load_split(prepared_dir, subject, "u_train")
    test_files, y_test = base_train.load_split(prepared_dir, subject, "u_test")
    if not train_files or not test_files:
        raise ValueError(f"Subject {subject} has an empty split")

    class_counts, raw_class_weights = compute_class_weights(
        labels=y_train,
        mode=train_args.class_weight_mode,
        beta=train_args.class_balance_beta,
    )
    class_weights_np = build_scaled_class_weights(train_args, raw_class_weights)
    class_weights = torch.tensor(class_weights_np, dtype=torch.float32, device=device)

    model = base_train.create_model(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = build_loss_fn(train_args, class_weights)

    dataset_train = base_train.tensors_from_filenames(train_files, y_train, flow_lookup)
    dataset_test = base_train.tensors_from_filenames(test_files, y_test, flow_lookup)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = base_train.DataLoader(
        dataset_train,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    test_loader = base_train.DataLoader(dataset_test, batch_size=batch_size, shuffle=False)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_preds: List[int] = []
    final_preds: List[int] = []
    final_val_acc = 0.0
    final_val_loss = 0.0

    logger.info(
        "subject=%s class_counts=%s class_weights=%s",
        subject,
        class_counts.astype(int).tolist(),
        [round(float(value), 4) for value in class_weights_np.tolist()],
    )

    for epoch in range(1, epochs + 1):
        epoch_noise_std = current_noise_std(
            epoch=epoch,
            epochs=epochs,
            base_std=float(train_args.noise_std),
            final_scale=float(train_args.noise_final_scale),
        )
        model.train()
        train_loss = 0.0
        num_train_correct = 0
        num_train_examples = 0
        for batch in train_loader:
            optimizer.zero_grad()
            x = batch[0].to(device)
            y = batch[1].to(device)
            x = apply_input_noise(x, std=epoch_noise_std, prob=float(train_args.noise_prob))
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
        val_loss, val_acc, val_preds, val_gt = base_train.evaluate_model(
            model,
            test_loader,
            device,
            loss_fn,
        )
        final_preds = val_preds
        final_val_acc = val_acc
        final_val_loss = val_loss

        if val_gt != y_test:
            raise RuntimeError(f"Validation GT mismatch for subject {subject}")

        if (
            val_acc > best_val_acc
            or (abs(val_acc - best_val_acc) <= 1e-12 and val_loss < best_val_loss)
        ):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_preds = list(val_preds)

        logger.info(
            (
                "subject=%s epoch=%03d/%03d train_loss=%.4f train_acc=%.4f "
                "val_loss=%.4f val_acc=%.4f best_epoch=%03d best_acc=%.4f noise_std=%.4f"
            ),
            subject,
            epoch,
            epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            best_epoch,
            best_val_acc,
            epoch_noise_std,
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
        train_class_counts=class_counts.astype(int).tolist(),
        train_class_weights=[float(value) for value in class_weights_np.tolist()],
    )
    prediction_rows = []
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


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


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

    subjects = base_train.list_subjects(prepared_dir)
    if args.max_subjects > 0:
        subjects = subjects[: args.max_subjects]
    if not subjects:
        raise ValueError(f"No subject folders found in {prepared_dir}")

    seed_output_dir = output_root / f"seed_{args.seed}"
    seed_output_dir.mkdir(parents=True, exist_ok=True)
    seed_weights_dir = weights_root / f"seed_{args.seed}"
    log_path = seed_output_dir / "train.log"
    logger = base_train.build_logger(log_path)

    base_train.set_seed(args.seed)
    device, mtcnn_device = base_train.resolve_device(args.device)
    logger.info("seed=%d device=%s subjects=%d", args.seed, device, len(subjects))
    logger.info("prepared_dir=%s", prepared_dir)
    logger.info("whole_flow_dir=%s", whole_flow_dir)
    logger.info("combined_images_dir=%s", combined_images_dir)
    logger.info("combined_csv=%s", combined_csv_path)
    logger.info(
        (
            "loss_type=asym_focal class_weight_mode=%s class_balance_beta=%.4f "
            "label_smoothing=%.4f neg_weight_scale=%.4f pos_weight_scale=%.4f "
            "sur_weight_scale=%.4f gamma_negative=%.4f gamma_positive=%.4f "
            "gamma_surprise=%.4f"
        ),
        args.class_weight_mode,
        args.class_balance_beta,
        args.label_smoothing,
        args.neg_weight_scale,
        args.pos_weight_scale,
        args.sur_weight_scale,
        args.gamma_negative,
        args.gamma_positive,
        args.gamma_surprise,
    )
    logger.info(
        "noise_std=%.4f noise_final_scale=%.4f noise_prob=%.4f",
        args.noise_std,
        args.noise_final_scale,
        args.noise_prob,
    )

    start_time = time.time()
    required_flow_names = base_train.collect_required_flow_names(prepared_dir, subjects)
    logger.info("required_guided_flows=%d", len(required_flow_names))
    face_block_coordinates = base_train.whole_face_block_coordinates(
        combined_csv_path=combined_csv_path,
        combined_images_dir=combined_images_dir,
        mtcnn_device=mtcnn_device,
        required_flow_names=required_flow_names,
    )
    four_part_flows = base_train.build_four_part_flow(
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
            train_args=args,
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

    final_uf1, final_uar = base_train.recognition_evaluation(final_gt, final_pred)
    best_uf1, best_uar = base_train.recognition_evaluation(final_gt, best_pred)
    final_acc = base_train.accuracy_score(final_gt, final_pred)
    best_acc = base_train.accuracy_score(final_gt, best_pred)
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
        "loss_type": "asym_focal",
        "class_weight_mode": args.class_weight_mode,
        "class_balance_beta": args.class_balance_beta,
        "label_smoothing": args.label_smoothing,
        "neg_weight_scale": args.neg_weight_scale,
        "pos_weight_scale": args.pos_weight_scale,
        "sur_weight_scale": args.sur_weight_scale,
        "gamma_negative": args.gamma_negative,
        "gamma_positive": args.gamma_positive,
        "gamma_surprise": args.gamma_surprise,
        "noise_std": args.noise_std,
        "noise_final_scale": args.noise_final_scale,
        "noise_prob": args.noise_prob,
        "subject_results": [asdict(result) for result in subject_results],
    }
    metrics_final = {
        **metrics_base,
        "metric_set": "final",
        "uar": final_uar,
        "uf1": final_uf1,
        "acc": final_acc,
    }
    metrics_best = {
        **metrics_base,
        "metric_set": "best",
        "uar": best_uar,
        "uf1": best_uf1,
        "acc": best_acc,
    }
    combined_results = {"final": metrics_final, "best": metrics_best}

    save_json(seed_output_dir / "metrics_final.json", metrics_final)
    save_json(seed_output_dir / "metrics_best.json", metrics_best)
    save_json(seed_output_dir / "full_results.json", combined_results)
    pd.DataFrame(prediction_rows).to_csv(seed_output_dir / "predictions.csv", index=False)
    (seed_output_dir / "smoke_test.log").write_text(
        "This seed run completed successfully.\n",
        encoding="utf-8",
    )

    logger.info(
        "seed=%d final_uar=%.4f final_acc=%.4f final_uf1=%.4f",
        args.seed,
        final_uar,
        final_acc,
        final_uf1,
    )
    logger.info(
        "seed=%d best_uar=%.4f best_acc=%.4f best_uf1=%.4f",
        args.seed,
        best_uar,
        best_acc,
        best_uf1,
    )
    logger.info("elapsed_seconds=%.2f", elapsed_seconds)


if __name__ == "__main__":
    main()
