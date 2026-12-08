"""Runner fino Kaggle — Exp 09: CardioMix 2D com Loss Ponderada para Fibrose (250 ep).

Compara diretamente contra o Exp 08B (`CardioMix 2D Completo`) no mesmo split `SEED=42`
(`Dataset501_CMRMULTI_LGE` + HU-UFJF Zero-Shot), ativando:
  - `Weighted CE` (3.0x em Fibrose) + `FocalTversky` pró-recall (`alpha=0.25, beta=0.75`);
  - `TopK-CE` e `BoundaryLoss` ponderados para fibrose na resolução máxima;
  - `oversample_foreground_percent = 0.50` e espelhamento (`mirroring`) desativado.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/robertgvds/DL-Cardiac-Segmentation-Research.git"
BRANCH = "exp/scar-loss-and-emidec"
SCRATCH = Path("/tmp/dlcs_exp09")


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
        exp_key="exp09_cardiomix_scar_weighted_2d",
        model_display_name="CardioMix 2D Scar-Weighted (Exp 09)",
        trainer="nnUNetTrainerCardioMixScarWeighted_250epochs",
        configuration="2d",
        install_cardiomix_trainers=True,
        branch=BRANCH,
        scratch_dir=SCRATCH,
    )
    KaggleCardioMixExperimentRunner(config=config, repo_dir=repo_dir).run()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    bootstrap_and_run()
