"""Runner universal para executar experimentos `nnU-Net v2` / `CardioMix` no Google Colab CLI.

Permite executar os mesmos orquestradores (`KaggleCardioMixExperimentRunner` e
`KaggleEmidecExperimentRunner`) em GPUs **L4 (24 GB)** ou **A100 (40/80 GB)** do
Google AI Pro / Colab Pro sem duplicar datasets no GitHub:
  1. Clona a branch alvo do repositório no `/tmp/`.
  2. Baixa os Private Datasets necessários do Kaggle via API (não consome cota
     de GPU do Kaggle; exige apenas `~/.kaggle/kaggle.json` ou `~/.kaggle/access_token`
     enviado efemeramente para a VM do Colab).
  3. Executa o experimento completo (preparo, planejamento, treino, inferência,
     avaliação 3D e empacotamento de pesos).
  4. Compacta `/content/dlcs_out/export/` em `/content/export_<exp>.tar.gz` para
     download único via `colab download` antes de encerrar a VM (`colab stop`).
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

LOGGER = logging.getLogger(__name__)

REPO_URL = "https://github.com/robertgvds/DL-Cardiac-Segmentation-Research.git"
DEFAULT_BRANCH = "exp/scar-loss-and-emidec"


@dataclass(frozen=True)
class ColabExperimentSpec:
    """Especificação imutável de um experimento executável no Google Colab."""

    key: str
    runner_kind: str  # "cmr", "emidec" ou "hu_coft"
    exp_key: str
    model_display_name: str
    trainer: str
    configuration: str
    datasets: Tuple[str, ...]
    cohort_mode: str = "all_100"
    merge_pathology: bool = False
    install_cardiomix_trainers: bool = True


EXPERIMENT_SPECS: Dict[str, ColabExperimentSpec] = {
    "exp10b_emidec_patho67_2d": ColabExperimentSpec(
        key="exp10b_emidec_patho67_2d",
        runner_kind="emidec",
        exp_key="exp10b_emidec_patho67_cardiomix_2d",
        model_display_name="CardioMix 2D EMIDEC-67Pat (Exp 10B)",
        trainer="nnUNetTrainerCardioMixBot_250epochs",
        configuration="2d",
        cohort_mode="pathological_only",
        datasets=("emidec-lge-sax", "cmr-multi-lge-sax", "hu-ufjf-lge-sax"),
    ),
    "exp08d_cardiomix_3d": ColabExperimentSpec(
        key="exp08d_cardiomix_3d",
        runner_kind="cmr",
        exp_key="exp08d_cardiomix_3d_fullres",
        model_display_name="CardioMix 3D Fullres Completo (Exp 08D)",
        trainer="nnUNetTrainerCardioMixBot_250epochs",
        configuration="3d_fullres",
        datasets=("cmr-multi-lge-sax", "hu-ufjf-lge-sax"),
    ),
    "exp09b_cardiomix_scar_weighted_3d": ColabExperimentSpec(
        key="exp09b_cardiomix_scar_weighted_3d",
        runner_kind="cmr",
        exp_key="exp09b_cardiomix_scar_weighted_3d",
        model_display_name="CardioMix 3D Scar-Weighted (Exp 09B)",
        trainer="nnUNetTrainerCardioMixScarWeighted_250epochs",
        configuration="3d_fullres",
        datasets=("cmr-multi-lge-sax", "hu-ufjf-lge-sax"),
    ),
    "exp10c_emidec_all100_3d": ColabExperimentSpec(
        key="exp10c_emidec_all100_3d",
        runner_kind="emidec",
        exp_key="exp10c_emidec_all100_cardiomix_3d",
        model_display_name="CardioMix 3D Scar-Weighted EMIDEC-100 (Exp 10C)",
        trainer="nnUNetTrainerCardioMixScarWeighted_250epochs",
        configuration="3d_fullres",
        cohort_mode="all_100",
        datasets=("emidec-lge-sax", "cmr-multi-lge-sax", "hu-ufjf-lge-sax"),
    ),
    "exp10d_emidec_all100_4c_2d": ColabExperimentSpec(
        key="exp10d_emidec_all100_4c_2d",
        runner_kind="emidec",
        exp_key="exp10d_emidec_all100_4c_cardiomix_2d",
        model_display_name="CardioMix 2D EMIDEC-100 4c Unificado (Exp 10D)",
        trainer="nnUNetTrainerCardioMixBot_250epochs",
        configuration="2d",
        cohort_mode="all_100",
        merge_pathology=True,
        datasets=("emidec-lge-sax", "cmr-multi-lge-sax", "hu-ufjf-lge-sax"),
    ),
    "exp12_hu_co_finetune_cardiomix_sw_2d": ColabExperimentSpec(
        key="exp12_hu_co_finetune_cardiomix_sw_2d",
        runner_kind="hu_coft",
        exp_key="exp12_hu_co_finetune_cardiomix_sw_2d",
        model_display_name="CardioMix 2D Scar-Weighted Co-FT HU 4x+CMR (Exp 12)",
        trainer="nnUNetTrainerCardioMixScarWeighted_60epochs_FT",
        configuration="2d",
        datasets=("cmr-multi-lge-sax", "hu-ufjf-lge-sax"),
    ),
}


class ColabExperimentLauncher:
    """Provisiona dependências, baixa datasets privados do Kaggle e executa o experimento no Colab."""

    def __init__(
        self,
        spec: ColabExperimentSpec,
        branch: str = DEFAULT_BRANCH,
        kaggle_owner: str = "robertgvds",
        scratch_root: Path = Path("/tmp/dlcs_colab"),
        output_root: Path = Path("/content/dlcs_out"),
        num_da_workers: int = 6,
    ) -> None:
        self.spec = spec
        self.branch = branch
        self.kaggle_owner = kaggle_owner
        self.scratch_root = scratch_root / spec.key
        self.input_root = self.scratch_root / "inputs"
        self.repo_dir = self.scratch_root / "repo"
        self.output_root = output_root / spec.key
        self.num_da_workers = int(num_da_workers)

    @staticmethod
    def _run_cmd(cmd: Sequence[str], cwd: Optional[Path] = None) -> None:
        LOGGER.info(">>> %s", " ".join(cmd))
        subprocess.run(list(cmd), cwd=str(cwd) if cwd else None, check=True)

    def _clone_and_install(self) -> None:
        """Clona a branch atualizada e instala dependências mínimas no runtime do Colab."""
        if self.repo_dir.exists():
            shutil.rmtree(self.repo_dir)
        self.scratch_root.mkdir(parents=True, exist_ok=True)
        self.output_root.mkdir(parents=True, exist_ok=True)

        self._run_cmd(["git", "clone", "--depth", "1", "--branch", self.branch, REPO_URL, str(self.repo_dir)])
        overlay_tar = Path("/content/code_overlay.tar.gz")
        if overlay_tar.is_file():
            LOGGER.info("Aplicando overlay local de código %s sobre %s", overlay_tar, self.repo_dir)
            with tarfile.open(overlay_tar, "r:gz") as tf:
                tf.extractall(path=self.repo_dir)
        self._run_cmd([sys.executable, "-m", "pip", "install", "-q", "nnunetv2", "nibabel", "kaggle"])
        subprocess.run(["nvidia-smi"], check=False)

    def _download_private_datasets(self) -> None:
        """Baixa datasets privados do Kaggle para `/tmp/.../inputs/<slug>/` sem usar cota de GPU."""
        kaggle_dir = Path.home() / ".kaggle"
        for fname in ("kaggle.json", "access_token"):
            cred = kaggle_dir / fname
            if cred.is_file():
                os.chmod(cred, 0o600)

        for slug in self.spec.datasets:
            target_dir = self.input_root / slug
            if target_dir.exists() and any(target_dir.iterdir()):
                LOGGER.info("Dataset '%s' já presente em %s; reutilizando.", slug, target_dir)
                continue
            target_dir.mkdir(parents=True, exist_ok=True)
            self._run_cmd(
                [
                    "kaggle",
                    "datasets",
                    "download",
                    "-d",
                    f"{self.kaggle_owner}/{slug}",
                    "-p",
                    str(target_dir),
                    "--unzip",
                ]
            )

    def _package_export_tarball(self) -> Path:
        """Empacota `export/` em um único `.tar.gz` para download rápido via `colab download`."""
        export_dir = self.output_root / "export"
        tar_path = Path("/content") / f"export_{self.spec.exp_key}.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(export_dir, arcname="export")
        size_mb = tar_path.stat().st_size / (1024 * 1024)
        LOGGER.info("Pacote consolidado pronto para download em %s (%.1f MB)", tar_path, size_mb)
        return tar_path

    def run(self) -> Path:
        """Executa ponta a ponta o experimento selecionado no Google Colab."""
        self._clone_and_install()
        self._download_private_datasets()

        sys.path.insert(0, str(self.repo_dir))
        if self.spec.runner_kind == "emidec":
            from src.nnunet_extensions.kaggle_emidec_runner import EmidecKaggleConfig, KaggleEmidecExperimentRunner

            cfg = EmidecKaggleConfig(
                exp_key=self.spec.exp_key,
                model_display_name=self.spec.model_display_name,
                cohort_mode=self.spec.cohort_mode,
                merge_pathology=self.spec.merge_pathology,
                trainer=self.spec.trainer,
                configuration=self.spec.configuration,
                install_cardiomix_trainers=self.spec.install_cardiomix_trainers,
                branch=self.branch,
                kaggle_owner=self.kaggle_owner,
                num_da_workers=self.num_da_workers,
                kaggle_input_root=self.input_root,
                scratch_dir=self.scratch_root / "work",
                working_dir=self.output_root,
            )
            KaggleEmidecExperimentRunner(config=cfg, repo_dir=self.repo_dir).run()
        elif self.spec.runner_kind == "hu_coft":
            from src.nnunet_extensions.colab_hu_co_finetune_runner import (
                HuCoFinetuneConfig,
                HuCoFinetuneExperimentRunner,
            )

            cfg = HuCoFinetuneConfig(
                exp_key=self.spec.exp_key,
                model_display_name=self.spec.model_display_name,
                trainer=self.spec.trainer,
                configuration=self.spec.configuration,
                kaggle_owner=self.kaggle_owner,
                num_da_workers=self.num_da_workers,
                kaggle_input_root=self.input_root,
                scratch_dir=self.scratch_root / "work",
                working_dir=self.output_root,
            )
            HuCoFinetuneExperimentRunner(config=cfg, repo_dir=self.repo_dir).run()
        else:
            from src.nnunet_extensions.kaggle_cardiomix_runner import (
                CardioMixKaggleConfig,
                KaggleCardioMixExperimentRunner,
            )

            cfg = CardioMixKaggleConfig(
                exp_key=self.spec.exp_key,
                model_display_name=self.spec.model_display_name,
                trainer=self.spec.trainer,
                configuration=self.spec.configuration,
                install_cardiomix_trainers=self.spec.install_cardiomix_trainers,
                branch=self.branch,
                kaggle_owner=self.kaggle_owner,
                num_da_workers=self.num_da_workers,
                kaggle_input_root=self.input_root,
                scratch_dir=self.scratch_root / "work",
                working_dir=self.output_root,
            )
            KaggleCardioMixExperimentRunner(config=cfg, repo_dir=self.repo_dir).run()

        return self._package_export_tarball()


def build_arg_parser() -> argparse.ArgumentParser:
    """Define argumentos CLI em inglês."""
    parser = argparse.ArgumentParser(description="Executa experimentos CardioMix/EMIDEC no Google Colab CLI.")
    parser.add_argument(
        "--experiment",
        type=str,
        choices=sorted(EXPERIMENT_SPECS.keys()),
        required=True,
        help="Chave do experimento a executar.",
    )
    parser.add_argument("--branch", type=str, default=DEFAULT_BRANCH, help="Branch GitHub do código.")
    parser.add_argument("--num-da-workers", type=int, default=6, help="Número de workers de Data Augmentation.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ponto de entrada CLI."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    args = build_arg_parser().parse_args(argv)
    spec = EXPERIMENT_SPECS[args.experiment]
    ColabExperimentLauncher(
        spec=spec,
        branch=args.branch,
        num_da_workers=args.num_da_workers,
    ).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
