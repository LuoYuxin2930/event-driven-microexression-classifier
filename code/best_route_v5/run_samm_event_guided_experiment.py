from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
TRAIN_SCRIPT = SCRIPT_DIR / "train_samm_event_guided_htnet.py"
AGGREGATE_SCRIPT = SCRIPT_DIR / "aggregate_samm_event_guided_results.py"

DEFAULT_PREPARED_DIR = SCRIPT_DIR / "prepared" / "samm_133_three_norm_u_v_os"
DEFAULT_WHOLE_FLOW_DIR = SCRIPT_DIR / "outputs" / "samm_event_guided_v1" / "guided_whole_flow"
DEFAULT_COMBINED_IMAGES_DIR = SCRIPT_DIR.parent / "datasets" / "combined_datasets_whole"
DEFAULT_COMBINED_CSV = SCRIPT_DIR.parent / "combined_3_class2_for_optical_flow.csv"
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "outputs" / "samm_event_guided_v1"
DEFAULT_WEIGHTS_ROOT = SCRIPT_DIR / "weights" / "samm_event_guided_v1"
DEFAULT_SEEDS = [3407, 3408, 3409]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the SAMM-only event-guided HTNet experiment for one or more seeds, then aggregate metrics."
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
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max-subjects", type=int, default=0)
    parser.add_argument("--save-weights", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    return parser.parse_args()


def run_command(command: list[str]) -> None:
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main() -> None:
    args = parse_args()
    python_executable = sys.executable

    for seed in args.seeds:
        command = [
            python_executable,
            str(TRAIN_SCRIPT),
            "--prepared-dir",
            str(args.prepared_dir.resolve()),
            "--whole-flow-dir",
            str(args.whole_flow_dir.resolve()),
            "--combined-images-dir",
            str(args.combined_images_dir.resolve()),
            "--combined-csv",
            str(args.combined_csv.resolve()),
            "--output-root",
            str(args.output_root.resolve()),
            "--weights-root",
            str(args.weights_root.resolve()),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--learning-rate",
            str(args.learning_rate),
            "--device",
            args.device,
            "--seed",
            str(seed),
        ]
        if args.max_subjects > 0:
            command.extend(["--max-subjects", str(args.max_subjects)])
        if args.save_weights:
            command.append("--save-weights")
        run_command(command)

    run_command(
        [
            python_executable,
            str(AGGREGATE_SCRIPT),
            "--output-root",
            str(args.output_root.resolve()),
            "--weights-root",
            str(args.weights_root.resolve()),
        ]
    )


if __name__ == "__main__":
    main()
