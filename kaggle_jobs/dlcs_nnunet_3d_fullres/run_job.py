"""Runner fino Kaggle — Exp 08C: nnU-Net v2 3D Fullres (PlainConvUNet, 250 ep, CMR-MULTI + HU-UFJF)."""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/robertgvds/DL-Cardiac-Segmentation-Research.git"
BRANCH = "exp/cardiomix-xlstm-nnunet"
SCRATCH = Path("/tmp/dlcs_exp08c")


def bootstrap_and_run() -> None:
    """Clona branch do experimento, instala nnU-Net v2 e delega ao orquestrador."""
    repo_dir = SCRATCH / "repo"
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    SCRATCH.mkdir(parents=True, exist_ok=True)

    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, str(repo_dir)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nnunetv2", "nibabel"], check=True)
    subprocess.run(["nvidia-smi"], check=False)

    sys.path.insert(0, str(repo_dir))
    from src.nnunet_extensions.kaggle_cardiomix_runner import CardioMixKaggleConfig, KaggleCardioMixExperimentRunner

    config = CardioMixKaggleConfig(
        exp_key="exp08c_nnunet_3d_fullres",
        model_display_name="nnU-Net v2 3D Fullres (Exp 08C)",
        trainer="nnUNetTrainer_250epochs",
        configuration="3d_fullres",
        install_cardiomix_trainers=False,
        branch=BRANCH,
        scratch_dir=SCRATCH,
    )
    KaggleCardioMixExperimentRunner(config=config, repo_dir=repo_dir).run()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    bootstrap_and_run()
