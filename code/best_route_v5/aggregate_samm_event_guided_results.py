from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "outputs" / "samm_event_guided_v1"
DEFAULT_WEIGHTS_ROOT = SCRIPT_DIR / "weights" / "samm_event_guided_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate per-seed SAMM event-guided HTNet metrics into CSV/JSON/report outputs."
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def metric_summary(rows: List[dict], metric_set: str) -> Dict[str, Dict[str, float]]:
    filtered = [row for row in rows if row["metric_set"] == metric_set]
    return {
        metric_name: {
            "mean": float(np.mean([row[metric_name] for row in filtered])),
            "std": float(np.std([row[metric_name] for row in filtered], ddof=0)),
        }
        for metric_name in ("uar", "acc", "uf1")
    }


def format_mean_std(summary: Dict[str, Dict[str, float]], metric_name: str) -> str:
    value = summary[metric_name]
    return f"{value['mean']:.4f} +- {value['std']:.4f}"


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()
    weights_root = args.weights_root.resolve()
    seed_dirs = sorted(
        [path for path in output_root.iterdir() if path.is_dir() and path.name.startswith("seed_")]
    )
    if not seed_dirs:
        raise FileNotFoundError(f"No seed_* directories found under {output_root}")

    aggregate_rows: List[dict] = []
    config_payload = None
    for seed_dir in seed_dirs:
        metrics_final_path = seed_dir / "metrics_final.json"
        metrics_best_path = seed_dir / "metrics_best.json"
        if not metrics_final_path.exists() or not metrics_best_path.exists():
            raise FileNotFoundError(f"Missing metrics jsons under {seed_dir}")

        metrics_final = load_json(metrics_final_path)
        metrics_best = load_json(metrics_best_path)
        for payload in (metrics_final, metrics_best):
            aggregate_rows.append(
                {
                    "seed": int(payload["seed"]),
                    "metric_set": payload["metric_set"],
                    "uar": float(payload["uar"]),
                    "acc": float(payload["acc"]),
                    "uf1": float(payload["uf1"]),
                    "epochs": int(payload["epochs"]),
                    "num_subjects": int(payload["num_subjects"]),
                    "num_samples": int(payload["num_samples"]),
                    "elapsed_seconds": float(payload["elapsed_seconds"]),
                }
            )
        if config_payload is None:
            config_payload = metrics_final

    aggregate_df = pd.DataFrame(aggregate_rows).sort_values(["metric_set", "seed"]).reset_index(drop=True)
    aggregate_df.to_csv(output_root / "aggregate_metrics.csv", index=False)

    final_summary = metric_summary(aggregate_rows, "final")
    best_summary = metric_summary(aggregate_rows, "best")
    aggregate_json = {
        "output_root": str(output_root),
        "weights_root": str(weights_root),
        "per_seed": aggregate_rows,
        "summary": {"final": final_summary, "best": best_summary},
    }
    (output_root / "aggregate_metrics.json").write_text(
        json.dumps(aggregate_json, indent=2), encoding="utf-8"
    )

    guided_config_path = output_root / "run_config.json"
    guided_config = load_json(guided_config_path) if guided_config_path.exists() else {}
    report_lines = [
        "# SAMM Event-Guided HTNet Report",
        "",
        "## Training Configuration",
        f"- output_root: {output_root}",
        f"- weights_root: {weights_root}",
        f"- prepared_dir: {config_payload['prepared_dir']}",
        f"- whole_flow_dir: {config_payload['whole_flow_dir']}",
        f"- combined_images_dir: {config_payload['combined_images_dir']}",
        f"- combined_csv: {config_payload['combined_csv']}",
        f"- device: {config_payload['device']}",
        f"- epochs: {config_payload['epochs']}",
        f"- batch_size: {config_payload['batch_size']}",
        f"- learning_rate: {config_payload['learning_rate']}",
        "",
        "## Event Guidance Parameters",
    ]
    if guided_config:
        for key in (
            "alpha",
            "beta",
            "density_gamma",
            "density_blur_kernel",
            "mask_blur_kernel",
            "weight_clip_min",
            "weight_clip_max",
            "density_box_mode",
            "landmark_source",
        ):
            if key in guided_config:
                report_lines.append(f"- {key}: {guided_config[key]}")
    else:
        report_lines.append("- run_config.json not found under the experiment output root.")

    report_lines.extend(
        [
            "",
            "## Per-Seed Metrics",
            "",
            "| Seed | Metric Set | UAR | ACC | UF1 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in aggregate_rows:
        report_lines.append(
            f"| {row['seed']} | {row['metric_set'].capitalize()} | {row['uar']:.4f} | {row['acc']:.4f} | {row['uf1']:.4f} |"
        )

    report_lines.extend(
        [
            "",
            "## Mean +- Std",
            "",
            "| Metric Set | UAR | ACC | UF1 |",
            "| --- | --- | --- | --- |",
            f"| Final | {format_mean_std(final_summary, 'uar')} | {format_mean_std(final_summary, 'acc')} | {format_mean_std(final_summary, 'uf1')} |",
            f"| Best | {format_mean_std(best_summary, 'uar')} | {format_mean_std(best_summary, 'acc')} | {format_mean_std(best_summary, 'uf1')} |",
            "",
            "## Notes",
            "- This report aggregates the seed-level outputs emitted by train_samm_event_guided_htnet.py.",
            "- Metrics are computed on the 133 SAMM LOSO test samples collected across all holdout subjects.",
        ]
    )
    (output_root / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(f"Aggregate CSV: {output_root / 'aggregate_metrics.csv'}")
    print(f"Aggregate JSON: {output_root / 'aggregate_metrics.json'}")
    print(f"Report: {output_root / 'report.md'}")


if __name__ == "__main__":
    main()
