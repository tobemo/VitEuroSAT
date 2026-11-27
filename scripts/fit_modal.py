import os
import shlex
import subprocess
import sys
from pathlib import Path

import modal
from hydra import compose, initialize_config_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/root/project"
APP_NAME = os.getenv("MODAL_APP_NAME", "demo-eurosat-fit")
GPU = os.getenv("MODAL_GPU", "L4")
TIMEOUT_SECONDS = int(os.getenv("MODAL_TIMEOUT_SECONDS", "14400"))
LOGS_VOLUME_NAME = os.getenv("MODAL_LOGS_VOLUME", "demo-eurosat-logs")
SECRET_NAME = os.getenv("MODAL_SECRET_NAME")
BASE_IMAGE = os.getenv("MODAL_BASE_IMAGE", "nvcr.io/nvidia/pytorch:26.11-py3")
CPU_GPU_NAMES = {"", "cpu", "none"}
T4_PRECISION = "16-mixed"
DEFAULT_GPU_PRECISION = "bf16-mixed"
PRECISION_OVERRIDE_PREFIXES = (
    "trainer.precision=",
    "+trainer.precision=",
    "++trainer.precision=",
)
MODAL_OVERRIDES = ("callbacks=modal", "trainer=modal")
SOURCE_IGNORE = ["**/__pycache__/**", "**/*.pyc"]
PACKAGE_SPECS = (
    "lightning>=2.0.0",
    "torchmetrics>=0.11.4",
    "litdata>=0.2.76",
    "hydra-core==1.3.2",
    "hydra-colorlog==1.2.0",
    "hydra-optuna-sweeper==1.2.0",
    "mlflow",
    "rootutils",
    "rich",
    "transformers>=4.40.0",
    "datasets>=2.19.0",
)

app = modal.App(APP_NAME)
logs_volume = modal.Volume.from_name(LOGS_VOLUME_NAME, create_if_missing=True)
secrets = [modal.Secret.from_name(SECRET_NAME)] if SECRET_NAME else []


def build_image() -> modal.Image:
    image = modal.Image.from_registry(BASE_IMAGE).pip_install(*PACKAGE_SPECS)
    image = image.add_local_file(
        str(PROJECT_ROOT / ".project-root"),
        f"{REMOTE_ROOT}/.project-root",
        copy=True,
    )
    image = image.add_local_dir(
        str(PROJECT_ROOT / "src"),
        f"{REMOTE_ROOT}/src",
        copy=True,
        ignore=SOURCE_IGNORE,
    )
    image = image.add_local_dir(
        str(PROJECT_ROOT / "configs"),
        f"{REMOTE_ROOT}/configs",
        copy=True,
        ignore=SOURCE_IGNORE,
    )
    if (PROJECT_ROOT / "storage").exists():
        image = image.add_local_dir(
            str(PROJECT_ROOT / "storage"),
            f"{REMOTE_ROOT}/storage",
            copy=True,
        )
    return image


def preflight() -> None:
    required = (
        PROJECT_ROOT / ".project-root",
        PROJECT_ROOT / "src" / "train.py",
        PROJECT_ROOT / "configs" / "train.yaml",
    )
    missing = [str(path.relative_to(PROJECT_ROOT)) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required project files: " + ", ".join(missing))
    if not (PROJECT_ROOT / "storage").exists():
        print(
            "Warning: local storage/ is missing; Modal will download data during the run.",
            file=sys.stderr,
        )


def normalize_overrides(args: tuple[str, ...]) -> tuple[str, ...]:
    values = list(args)
    while values and values[0] == "--":
        values.pop(0)
    if "--overrides" in values:
        index = values.index("--overrides")
        if index + 1 >= len(values):
            raise ValueError("--overrides requires a quoted Hydra argument string")
        return tuple(shlex.split(values[index + 1]))
    return tuple(values)


def with_modal_overrides(overrides: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(MODAL_OVERRIDES) + overrides


def normalize_gpu_name(gpu: str | None) -> str:
    return (gpu or "").strip().lower()


def modal_gpu() -> str | None:
    if normalize_gpu_name(GPU) in CPU_GPU_NAMES:
        return None
    return GPU


def recommended_precision(gpu: str | None) -> str | None:
    gpu_name = normalize_gpu_name(gpu)
    if gpu_name in CPU_GPU_NAMES:
        return None
    if gpu_name == "t4":
        return T4_PRECISION
    return DEFAULT_GPU_PRECISION


def configured_precision(overrides: tuple[str, ...]) -> str:
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "configs")):
        cfg = compose(config_name="train.yaml", overrides=list(overrides))
    return str(cfg.trainer.precision)


def with_precision_override(overrides: tuple[str, ...], precision: str) -> tuple[str, ...]:
    kept = tuple(
        override for override in overrides if not override.startswith(PRECISION_OVERRIDE_PREFIXES)
    )
    return kept + (f"trainer.precision={precision}",)


def confirm_precision_change(gpu: str | None, current: str, recommended: str) -> bool:
    print(f"Modal GPU: {normalize_gpu_name(gpu) or 'cpu'}", flush=True)
    print(f"Requested trainer.precision: {current}", flush=True)
    print(f"Recommended trainer.precision: {recommended}", flush=True)
    while True:
        try:
            answer = input(f"Change precision to {recommended}? [Y/n]: ").strip().lower()
        except EOFError:
            return True
        if answer in {"", "y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("Please answer y or n.", file=sys.stderr)


def apply_precision_recommendation(overrides: tuple[str, ...], gpu: str | None) -> tuple[str, ...]:
    recommendation = recommended_precision(gpu)
    if recommendation is None:
        return overrides
    current = configured_precision(overrides)
    if current == recommendation:
        return overrides
    if confirm_precision_change(gpu, current, recommendation):
        return with_precision_override(overrides, recommendation)
    return overrides


@app.function(
    image=build_image(),
    gpu=modal_gpu(),
    timeout=TIMEOUT_SECONDS,
    volumes={f"{REMOTE_ROOT}/logs": logs_volume},
    secrets=secrets,
)
def fit_remote(hydra_overrides: tuple[str, ...]) -> int:
    os.chdir(REMOTE_ROOT)
    os.environ["PROJECT_ROOT"] = REMOTE_ROOT
    Path(f"{REMOTE_ROOT}/logs/mlflow").mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-B", "src/train.py", *hydra_overrides]
    try:
        return subprocess.run(command, check=False).returncode
    finally:
        logs_volume.commit()


@app.local_entrypoint()
def main(*hydra_overrides: str) -> None:
    preflight()
    overrides = normalize_overrides(hydra_overrides)
    if not overrides:
        raise ValueError(
            "Pass Hydra overrides, e.g. experiment=ijepa_rescaled trainer.max_epochs=6"
        )
    overrides = with_modal_overrides(overrides)
    overrides = apply_precision_recommendation(overrides, GPU)
    exit_code = fit_remote.remote(overrides)
    if exit_code:
        raise SystemExit(exit_code)
