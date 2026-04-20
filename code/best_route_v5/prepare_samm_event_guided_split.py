from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
HTNET_ROOT = SCRIPT_DIR.parent

DEFAULT_REFERENCE_CSV = (
    HTNET_ROOT / "prepared" / "rebuilt_samm_133" / "official_like_samm_133.csv"
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "prepared" / "samm_133_three_norm_u_v_os"


def normalize_subject(value: str) -> str:
    text = str(value).strip()
    return text.zfill(3) if text.isdigit() else text


def flow_filename(subject: str, filename: str) -> str:
    return f"{normalize_subject(subject)}_{str(filename).strip()} .png"


def ensure_clean_dir(directory: Path) -> None:
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a SAMM-only LOSO placeholder split for HTNet event-guided training "
            "without reusing the legacy mask_samm_133 directory."
        )
    )
    parser.add_argument("--reference-csv", type=Path, default=DEFAULT_REFERENCE_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference_csv = args.reference_csv.resolve()
    output_dir = args.output_dir.resolve()

    if not reference_csv.exists():
        raise FileNotFoundError(f"Reference CSV not found: {reference_csv}")

    df = pd.read_csv(reference_csv, dtype={"sub": str, "filename_o": str, "label": int})
    df["sub"] = df["sub"].map(normalize_subject)
    df["filename_o"] = df["filename_o"].map(lambda value: str(value).strip())
    df["flow_filename"] = df.apply(
        lambda row: flow_filename(row["sub"], row["filename_o"]), axis=1
    )

    expected_samples = len(df)
    unique_subjects = sorted(df["sub"].unique().tolist())
    if expected_samples != 133:
        raise ValueError(f"Expected 133 SAMM samples, found {expected_samples}")

    ensure_clean_dir(output_dir)

    for subject in unique_subjects:
        for split_name in ("u_train", "u_test"):
            for label in (0, 1, 2):
                (output_dir / subject / split_name / str(label)).mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    for holdout_subject in unique_subjects:
        for row in df.itertuples(index=False):
            split_name = "u_test" if row.sub == holdout_subject else "u_train"
            target_path = output_dir / holdout_subject / split_name / str(int(row.label)) / row.flow_filename
            target_path.touch()
            manifest_rows.append(
                {
                    "holdout_subject": holdout_subject,
                    "sample_subject": row.sub,
                    "filename_o": row.filename_o,
                    "label": int(row.label),
                    "split": split_name,
                    "flow_filename": row.flow_filename,
                    "target_path": str(target_path),
                }
            )

    df.to_csv(output_dir / "official_like_samm_133.csv", index=False)
    pd.DataFrame(manifest_rows).to_csv(output_dir / "split_manifest.csv", index=False)

    print(f"Prepared SAMM-only split at: {output_dir}")
    print(f"Subjects: {len(unique_subjects)}")
    print(f"Samples: {expected_samples}")
    print(f"Placeholder files created: {len(manifest_rows)}")


if __name__ == "__main__":
    main()
