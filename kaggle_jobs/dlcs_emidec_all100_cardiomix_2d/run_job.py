"""Runner fino Kaggle — Exp 10A: EMIDEC Todos os 100 casos (67 pat + 33 norm), CardioMix 2D."""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/robertgvds/DL-Cardiac-Segmentation-Research.git"
BRANCH = "exp/scar-loss-and-emidec"
SCRATCH = Path("/tmp/dlcs_exp10a")


def bootstrap_and_run() -> None:
    """Clona branch do experimento, instala nnU-Net v2 e executa Exp 10A (`all_100`)."""
    repo_dir = SCRATCH / "repo"
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    SCRATCH.mkdir(parents=True, exist_ok=True)

    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, str(repo_dir)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nnunetv2", "nibabel"], check=True)
    subprocess.run(["nvidia-smi"], check=False)

    sys.path.insert(0, str(repo_dir))
    from src.nnunet_extensions.kaggle_emidec_runner import EmidecKaggleConfig, KaggleEmidecExperimentRunner

    config = EmidecKaggleConfig(
        exp_key="exp10a_emidec_all100_cardiomix_2d",
        model_display_name="CardioMix 2D EMIDEC-100 (Exp 10A)",
        cohort_mode="all_100",
        trainer="nnUNetTrainerCardioMixBot_250epochs",
        configuration="2d",
        branch=BRANCH,
        scratch_dir=SCRATCH,
    )
    KaggleEmidecExperimentRunner(config=config, repo_dir=repo_dir).run()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    bootstrap_and_run()
