from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


VENV_PYTHON = Path(r"C:\Users\win11\Desktop\evet_camera\code\HTNet\.venv37\Scripts\python.exe")
TRAINER_V1 = Path(r"D:\path1\src\train_samm_event_guided_htnet_asym_focal_noise_v1.py")
PREPARED_DIR = Path(r"C:\Users\win11\Desktop\evet_camera\code\HTNet\path1\prepared\samm_133_three_norm_u_v_os")
COMBINED_IMAGES_DIR = Path(r"C:\Users\win11\Desktop\evet_camera\code\HTNet\datasets\combined_datasets_whole")
COMBINED_CSV = Path(r"C:\Users\win11\Desktop\evet_camera\code\HTNet\combined_3_class2_for_optical_flow.csv")
RUN_LOG_DIR = Path(r"D:\path1\outputs\_run_logs")


@dataclass(frozen=True)
class MethodConfig:
    name: str
    display_name: str
    whole_flow_dir: Path
    output_root: Path
    weights_root: Path
    batch_size: int
    learning_rate: float


METHODS: Dict[str, MethodConfig] = {
    "v5": MethodConfig(
        name="v5",
        display_name="event_guided_v5_bs64_asym_focal_noise_v1",
        whole_flow_dir=Path(r"D:\path1\outputs\samm_event_guided_shared_box_positive_v5\guided_whole_flow"),
        output_root=Path(r"D:\path1\outputs\samm_event_guided_shared_box_positive_v5_asym_focal_noise_v1_bs64_train"),
        weights_root=Path(r"D:\path1\weights\samm_event_guided_shared_box_positive_v5_asym_focal_noise_v1_bs64"),
        batch_size=64,
        learning_rate=5e-5,
    ),
    "shared_box": MethodConfig(
        name="shared_box",
        display_name="shared_box_baseline_asym_focal_noise_v1",
        whole_flow_dir=Path(r"D:\path1\outputs\samm_shared_box_baseline_v1\whole_flow"),
        output_root=Path(r"D:\path1\outputs\samm_shared_box_baseline_asym_focal_noise_v1_train"),
        weights_root=Path(r"D:\path1\weights\_unused_stage0_shared_box_baseline_asym_focal_noise_v1"),
        batch_size=256,
        learning_rate=5e-5,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run stage0 multi-seed sweeps for SAMM-only HTNet.")
    parser.add_argument("--method", choices=sorted(METHODS.keys()), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--threads", type=int, default=12)
    return parser.parse_args()


def seed_dir(output_root: Path, seed: int) -> Path:
    return output_root / f"seed_{seed}"


def metrics_path(output_root: Path, seed: int) -> Path:
    return seed_dir(output_root, seed) / "metrics_best.json"


def ensure_paths(method: MethodConfig) -> None:
    required = [
        VENV_PYTHON,
        TRAINER_V1,
        PREPARED_DIR,
        method.whole_flow_dir,
        COMBINED_IMAGES_DIR,
        COMBINED_CSV,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required paths:\n" + "\n".join(missing))
    RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    method.output_root.mkdir(parents=True, exist_ok=True)


def load_metrics(output_root: Path, seed: int) -> dict:
    path = metrics_path(output_root, seed)
    return json.loads(path.read_text(encoding="utf-8"))


def mean_std(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    if len(values) == 1:
        return {"mean": float(values[0]), "std": 0.0}
    return {
        "mean": float(statistics.mean(values)),
        "std": float(statistics.stdev(values)),
    }


def update_aggregate(method: MethodConfig) -> None:
    rows = []
    for metrics_file in sorted(method.output_root.glob("seed_*/metrics_best.json")):
        data = json.loads(metrics_file.read_text(encoding="utf-8"))
        rows.append(
            {
                "seed": int(data["seed"]),
                "uar": float(data["uar"]),
                "acc": float(data["acc"]),
                "uf1": float(data["uf1"]),
                "elapsed_seconds": float(data.get("elapsed_seconds", 0.0)),
                "metrics_path": str(metrics_file),
            }
        )

    aggregate = {
        "method": method.name,
        "display_name": method.display_name,
        "num_seeds": len(rows),
        "seeds": [row["seed"] for row in rows],
        "uar": mean_std([row["uar"] for row in rows]),
        "acc": mean_std([row["acc"] for row in rows]),
        "uf1": mean_std([row["uf1"] for row in rows]),
        "rows": rows,
    }

    aggregate_json = method.output_root / "aggregate_best_stage0.json"
    aggregate_csv = method.output_root / "aggregate_best_stage0.csv"
    aggregate_md = method.output_root / "aggregate_best_stage0.md"

    aggregate_json.write_text(json.dumps(aggregate, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_lines = ["seed,uar,acc,uf1,elapsed_seconds,metrics_path"]
    for row in rows:
        csv_lines.append(
            f"{row['seed']},{row['uar']:.6f},{row['acc']:.6f},{row['uf1']:.6f},{row['elapsed_seconds']:.2f},\"{row['metrics_path']}\""
        )
    aggregate_csv.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    md_lines = [
        f"# Stage0 Aggregate - {method.display_name}",
        "",
        f"- method: `{method.name}`",
        f"- num_seeds: `{aggregate['num_seeds']}`",
        f"- seeds: `{aggregate['seeds']}`",
        "",
        "## Mean ± Std",
        "",
        f"- UAR: `{aggregate['uar']['mean']:.4f} ± {aggregate['uar']['std']:.4f}`",
        f"- ACC: `{aggregate['acc']['mean']:.4f} ± {aggregate['acc']['std']:.4f}`",
        f"- UF1: `{aggregate['uf1']['mean']:.4f} ± {aggregate['uf1']['std']:.4f}`",
        "",
        "## Per Seed",
        "",
        "| seed | UAR | ACC | UF1 | elapsed_seconds |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['seed']} | {row['uar']:.4f} | {row['acc']:.4f} | {row['uf1']:.4f} | {row['elapsed_seconds']:.1f} |"
        )
    aggregate_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def run_one_seed(method: MethodConfig, seed: int, epochs: int, device: str, threads: int) -> int:
    log_path = RUN_LOG_DIR / f"stage0_{method.name}_seed_{seed}.stdout.log"
    command = [
        str(VENV_PYTHON),
        str(TRAINER_V1),
        "--prepared-dir",
        str(PREPARED_DIR),
        "--whole-flow-dir",
        str(method.whole_flow_dir),
        "--combined-images-dir",
        str(COMBINED_IMAGES_DIR),
        "--combined-csv",
        str(COMBINED_CSV),
        "--output-root",
        str(method.output_root),
        "--weights-root",
        str(method.weights_root),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(method.batch_size),
        "--learning-rate",
        str(method.learning_rate),
        "--device",
        device,
        "--seed",
        str(seed),
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env["NUMEXPR_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    started = time.time()
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("COMMAND: " + " ".join(command) + "\n")
        handle.write(f"THREADS: {threads}\n")
        handle.flush()
        process = subprocess.Popen(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            cwd=str(Path.cwd()),
            env=env,
        )
        return_code = process.wait()
    elapsed = time.time() - started
    print(
        f"[{method.name}] seed={seed} return_code={return_code} elapsed_seconds={elapsed:.1f}",
        flush=True,
    )
    return return_code


def main() -> None:
    args = parse_args()
    method = METHODS[args.method]
    ensure_paths(method)

    for seed in args.seeds:
        done = metrics_path(method.output_root, seed).exists()
        if done and args.skip_existing:
            print(f"[{method.name}] seed={seed} skip_existing=true", flush=True)
            update_aggregate(method)
            continue

        return_code = run_one_seed(
            method=method,
            seed=seed,
            epochs=args.epochs,
            device=args.device,
            threads=args.threads,
        )
        if return_code != 0:
            raise SystemExit(return_code)
        if not metrics_path(method.output_root, seed).exists():
            raise FileNotFoundError(f"Expected metrics not found: {metrics_path(method.output_root, seed)}")
        update_aggregate(method)


if __name__ == "__main__":
    main()
