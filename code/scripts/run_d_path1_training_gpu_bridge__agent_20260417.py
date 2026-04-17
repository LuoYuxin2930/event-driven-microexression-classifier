from __future__ import annotations

import argparse
import importlib.util
import runpy
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from legacy_gpu_bootstrap__agent_20260417 import bootstrap

PANDAS_SHIM_PATH = SCRIPT_DIR / "pandas_shim__agent_20260417.py"
GPU_BASE_TRAINER_PATH = SCRIPT_DIR / "train_samm_event_guided_htnet_gpu_base__agent_20260417.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a D:\\path1\\src training script through the GPU bridge with legacy dependency shims."
        )
    )
    parser.add_argument("target_script", type=Path, help="Path to the D:\\path1\\src training script.")
    parser.add_argument(
        "script_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to the target script. Prefix with -- when needed.",
    )
    return parser.parse_args()


def load_module(module_name: str, module_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to build import spec for {module_name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def install_runtime_shims() -> None:
    bootstrap()
    load_module("pandas", PANDAS_SHIM_PATH)
    load_module("train_samm_event_guided_htnet", GPU_BASE_TRAINER_PATH)


def normalize_forward_args(script_args: list[str]) -> list[str]:
    if script_args and script_args[0] == "--":
        return script_args[1:]
    return script_args


def main() -> None:
    args = parse_args()
    target_script = args.target_script.resolve()
    if not target_script.exists():
        raise FileNotFoundError(f"Target script not found: {target_script}")

    install_runtime_shims()

    target_parent = str(target_script.parent)
    if target_parent not in sys.path:
        sys.path.insert(0, target_parent)

    forwarded_args = normalize_forward_args(list(args.script_args))
    sys.argv = [str(target_script), *forwarded_args]
    runpy.run_path(str(target_script), run_name="__main__")


if __name__ == "__main__":
    main()
