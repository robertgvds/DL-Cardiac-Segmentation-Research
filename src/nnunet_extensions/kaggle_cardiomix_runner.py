"""Orquestrador reutilizável para experimentos `nnU-Net v2` / `CardioMix` no Kaggle.

Centraliza toda a lógica de preparação (`Dataset501` + `HU-UFJF`), validação rápida
pré-treino, execução `nnUNetv2_train` / `nnUNetv2_predict`, avaliação dupla
(CMR-MULTI Test `N=7` + HU-UFJF Zero-Shot `N=10` + `patient_20`), varredura de
limiar de probabilidade de fibrose e exportação do pacote de pesos `.pth`.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import nibabel as nib
import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CardioMixKaggleConfig:
    """Parâmetros imutáveis de um experimento `nnU-Net v2` / `CardioMix` no Kaggle."""

    exp_key: str
    model_display_name: str
    trainer: str
    configuration: str = "2d"
    install_cardiomix_trainers: bool = True
    branch: str = "exp/cardiomix-xlstm-nnunet"
    repo_url: str = "https://github.com/robertgvds/DL-Cardiac-Segmentation-Research.git"
    task_mode: str = "full_5c"
    dataset_id: int = 501
    dataset_name: str = "Dataset501_CMRMULTI_LGE"
    cmr_slug: str = "cmr-multi-lge-sax"
    hu_slug: str = "hu-ufjf-lge-sax"
    kaggle_owner: str = "robertgvds"
    fold: int = 0
    num_da_workers: int = 4
    kaggle_input_root: Path = Path("/kaggle/input")
    scratch_dir: Path = Path("/tmp/dlcs_cardiomix")
    working_dir: Path = Path("/kaggle/working")


class KaggleCardioMixExperimentRunner:
    """Executa ponta a ponta os experimentos Exp 08A, 08B e 08C na GPU do Kaggle."""

    def __init__(self, config: CardioMixKaggleConfig, repo_dir: Path) -> None:
        self.config = config
        self.repo_dir = repo_dir.resolve()
        self.nnunet_raw = self.config.scratch_dir / "nnUNet_raw"
        self.nnunet_preprocessed = self.config.scratch_dir / "nnUNet_preprocessed"
        self.nnunet_results = self.config.scratch_dir / "nnUNet_results"
        self.hu_work_dir = self.config.scratch_dir / "hu_prepared"
        self.export_dir = self.config.working_dir / "export"

    def _resolve_input_dataset(self, slug: str) -> Path:
        """Resolve o diretório montado de um dataset privado no Kaggle."""
        candidates = [
            self.config.kaggle_input_root / "datasets" / self.config.kaggle_owner / slug,
            self.config.kaggle_input_root / slug,
        ]
        for cand in candidates:
            if cand.exists():
                LOGGER.info("Dataset '%s' localizado em: %s", slug, cand)
                return cand
        if self.config.kaggle_input_root.exists():
            for path in sorted(self.config.kaggle_input_root.rglob(slug)):
                if path.is_dir():
                    LOGGER.info("Dataset '%s' localizado via busca dinâmica: %s", slug, path)
                    return path
        raise FileNotFoundError(f"Dataset '{slug}' não encontrado em {self.config.kaggle_input_root}")

    @staticmethod
    def _run_cmd(cmd: Sequence[str], cwd: Optional[Path] = None) -> None:
        """Executa comando de shell validando código de retorno."""
        LOGGER.info(">>> %s", " ".join(cmd))
        subprocess.run(list(cmd), cwd=str(cwd) if cwd else None, check=True)

    def _prepare_env_and_trainers(self) -> None:
        """Configura variáveis de ambiente e registra trainers CardioMix na nnU-Net v2."""
        for folder in (self.nnunet_raw, self.nnunet_preprocessed, self.nnunet_results, self.hu_work_dir, self.export_dir):
            folder.mkdir(parents=True, exist_ok=True)

        os.environ["nnUNet_raw"] = str(self.nnunet_raw)
        os.environ["nnUNet_preprocessed"] = str(self.nnunet_preprocessed)
        os.environ["nnUNet_results"] = str(self.nnunet_results)
        os.environ["nnUNet_n_proc_DA"] = str(self.config.num_da_workers)
        os.environ["nnUNet_compile"] = "false"

        if self.config.install_cardiomix_trainers:
            from src.nnunet_extensions.trainer_installer import CardioMixTrainerInstaller

            CardioMixTrainerInstaller.install(self.repo_dir)
            self._run_fast_torch_smoke_test()

    @staticmethod
    def _run_fast_torch_smoke_test() -> None:
        """Valida forward/backward de UxLSTM + HybridLoss + MRIAugmentor antes do treino."""
        import torch
        from torch import nn

        from src.nnunet_extensions.cardiomix_augmentations import CardioMixMRIAugmentor
        from src.nnunet_extensions.cardiomix_losses import CardioMixDeepSupervisionLoss
        from src.nnunet_extensions.vision_lstm_bottleneck import BidirectionalUxLSTMBottleneck

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x = torch.randn(2, 1, 32, 32, device=device)
        aug = CardioMixMRIAugmentor().to(device)
        aug.train()
        x_aug = aug(x)
        assert x_aug.shape == x.shape

        feat = torch.randn(2, 64, 4, 4, device=device, requires_grad=True)
        bot = BidirectionalUxLSTMBottleneck(dim=64).to(device)
        out_bot = bot(feat)
        assert out_bot.shape == feat.shape

        logits = torch.randn(2, 5, 32, 32, device=device, requires_grad=True)
        tgt = torch.randint(0, 5, (2, 1, 32, 32), device=device)
        base_ce = lambda l, t: nn.functional.cross_entropy(l, t[:, 0].long())
        loss_fn = CardioMixDeepSupervisionLoss(
            base_loss=base_ce,
            weights=[0.7, 0.3],
            lambda_focal_tversky=0.5,
            class_weights=[1.0, 1.0, 1.2, 3.0, 1.0],
            fg_class_weights=[1.0, 1.2, 2.5, 1.0],
        )
        loss_val = loss_fn([logits, logits[:, :, ::2, ::2]], [tgt, tgt[:, :, ::2, ::2]])
        loss_val.backward()
        assert torch.isfinite(loss_val).item()
        LOGGER.info("Smoke test PyTorch (UxLSTM + Hybrid/FocalTversky Loss + MRIAugmentor) aprovado em %s!", device)

    def _package_cohort_niftis(
        self,
        cohort_key: str,
        images_dir: Path,
        labels_dir: Optional[Path],
        pred_dir: Path,
        out_dir: Path,
    ) -> Path:
        """Empacota LGE + GT + PRED (`int16`, affine/pixdim nativos) em ZIP para 3D Slicer."""
        bundle_dir = self.config.scratch_dir / f"bundle_{cohort_key}"
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir)
        bundle_dir.mkdir(parents=True, exist_ok=True)

        for pred_file in sorted(pred_dir.glob("*.nii.gz")):
            pid = pred_file.name[:-7]
            p_dir = bundle_dir / pid
            p_dir.mkdir(parents=True, exist_ok=True)

            img_src = images_dir / f"{pid}_0000.nii.gz"
            gt_src = (labels_dir / f"{pid}.nii.gz") if labels_dir is not None else None
            if img_src.exists():
                shutil.copy2(img_src, p_dir / f"{pid}_LGE.nii.gz")
            if gt_src is not None and gt_src.exists():
                shutil.copy2(gt_src, p_dir / f"{pid}_GT_{self.config.task_mode}.nii.gz")

            ref_nii = nib.load(str(img_src if img_src.exists() else pred_file))
            pred_arr = np.rint(np.squeeze(nib.load(str(pred_file)).get_fdata())).astype(np.int16)
            out_nii = nib.Nifti1Image(pred_arr, ref_nii.affine)
            out_nii.header["pixdim"] = ref_nii.header["pixdim"]
            out_nii.set_data_dtype(np.int16)
            nib.save(out_nii, str(p_dir / f"{pid}_PRED_{self.config.task_mode}.nii.gz"))

        zip_base = out_dir / f"niftis_predicoes_{cohort_key}_{self.config.exp_key}"
        zip_path = Path(shutil.make_archive(str(zip_base), "zip", str(bundle_dir)))
        shutil.rmtree(bundle_dir, ignore_errors=True)
        return zip_path

    @staticmethod
    def _analyze_scar_probability_thresholds(
        prob_dir: Path,
        labels_dir: Path,
        out_json: Path,
        thresholds: Sequence[float] = (0.15, 0.25, 0.35, 0.50),
    ) -> None:
        """Avalia sensibilidade da fibrose variando o limiar probabilístico sobre os `.npz`."""
        npz_files = sorted(prob_dir.glob("*.npz"))
        if not npz_files:
            return
        results: Dict[str, Dict[str, float]] = {}
        for thr in thresholds:
            dices: List[float] = []
            for npz_path in npz_files:
                pid = npz_path.stem
                gt_path = labels_dir / f"{pid}.nii.gz"
                if not gt_path.is_file():
                    continue
                gt = np.rint(np.squeeze(nib.load(str(gt_path)).get_fdata())).astype(np.int16)
                gt_scar = gt == 3
                if not np.any(gt_scar):
                    continue
                probs = np.load(str(npz_path))["probabilities"]
                # nnU-Net salva probabilidades em (C, Z, Y, X); transpõe para alinhar com NIfTI (X, Y, Z)
                scar_prob = probs[3]
                if scar_prob.shape != gt_scar.shape and scar_prob.T.shape == gt_scar.shape:
                    scar_prob = scar_prob.T
                if scar_prob.shape != gt_scar.shape:
                    continue
                pred_scar = scar_prob >= thr
                inter = float(np.logical_and(gt_scar, pred_scar).sum())
                denom = float(gt_scar.sum() + pred_scar.sum())
                dices.append((2.0 * inter) / denom if denom > 0 else 1.0)
            if dices:
                results[f"t_{thr:.2f}"] = {
                    "n_scar_cases": len(dices),
                    "dice_scar_mean": round(float(np.mean(dices)), 4),
                    "dice_scar_median": round(float(np.median(dices)), 4),
                    "dice_scar_max": round(float(np.max(dices)), 4),
                }
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        LOGGER.info("Análise de limiar de fibrose salva em %s", out_json)

    def _export_reusable_model_bundle(self, plans_name: str) -> Path:
        """Empacota `plans.json`, `dataset.json`, `progress.png` e pesos `.pth` sem `.npz`."""
        model_root = (
            self.nnunet_results
            / self.config.dataset_name
            / f"{self.config.trainer}__{plans_name}__{self.config.configuration}"
        )
        fold_dir = model_root / f"fold_{self.config.fold}"

        for name in ("plans.json", "dataset.json"):
            src = model_root / name
            if src.is_file():
                shutil.copy2(src, self.export_dir / name)
        for fname in ("progress.png", "training_log.txt"):
            src = fold_dir / fname
            if src.is_file():
                shutil.copy2(src, self.export_dir / fname)

        bundle_zip = self.export_dir / f"nnunet_model_bundle_{self.config.exp_key}.zip"
        with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(model_root.rglob("*")):
                if not item.is_file() or item.suffix == ".npz":
                    continue
                if "validation" in item.parts and item.suffix in (".gz", ".nii"):
                    continue
                zf.write(item, arcname=str(item.relative_to(self.nnunet_results)))

        LOGGER.info("Pacote reutilizável de pesos salvo em %s", bundle_zip)
        return bundle_zip

    def _evaluate_cohort(
        self,
        cohort_key: str,
        cohort_display: str,
        images_dir: Path,
        labels_dir: Path,
        raw_pred_dir: Path,
        unlabeled_ids: Sequence[str] = (),
    ) -> None:
        """Avalia predições brutas e pós-processadas (LCC 3D), gera figuras, ZIP e limiares."""
        cohort_out = self.export_dir / cohort_key
        raw_eval_dir = cohort_out / "raw_eval"
        post_pred_dir = self.config.scratch_dir / f"preds_{cohort_key}_postproc"
        cohort_out.mkdir(parents=True, exist_ok=True)

        self._run_cmd(
            [
                sys.executable,
                "-m",
                "src.postprocessing.cardiac_postproc",
                "--pred-dir",
                str(raw_pred_dir),
                "--output-dir",
                str(post_pred_dir),
                "--ref-image-dir",
                str(images_dir),
                "--task-mode",
                self.config.task_mode,
            ],
            cwd=self.repo_dir,
        )

        self._run_cmd(
            [
                sys.executable,
                "-m",
                "src.evaluation.metrics_3d",
                "--gt-dir",
                str(labels_dir),
                "--pred-dir",
                str(raw_pred_dir),
                "--output-dir",
                str(raw_eval_dir),
                "--task-mode",
                self.config.task_mode,
                "--cohort-name",
                f"{cohort_display} (Raw)",
            ],
            cwd=self.repo_dir,
        )
        self._run_cmd(
            [
                sys.executable,
                "-m",
                "src.evaluation.metrics_3d",
                "--gt-dir",
                str(labels_dir),
                "--pred-dir",
                str(post_pred_dir),
                "--output-dir",
                str(cohort_out),
                "--task-mode",
                self.config.task_mode,
                "--cohort-name",
                cohort_display,
            ],
            cwd=self.repo_dir,
        )

        self._analyze_scar_probability_thresholds(
            prob_dir=raw_pred_dir,
            labels_dir=labels_dir,
            out_json=cohort_out / "scar_threshold_analysis.json",
        )

        self._run_cmd(
            [
                sys.executable,
                "-m",
                "src.evaluation.visualize",
                "--image-dir",
                str(images_dir),
                "--gt-dir",
                str(labels_dir),
                "--pred-dir",
                str(post_pred_dir),
                "--output-dir",
                str(cohort_out / "figures"),
                "--task-mode",
                self.config.task_mode,
                "--model-label",
                self.config.model_display_name,
            ],
            cwd=self.repo_dir,
        )

        if unlabeled_ids:
            from src.data.cardiac_dataset import TaskMode
            from src.evaluation.visualize import SegmentationPanelVisualizer

            vis = SegmentationPanelVisualizer(
                image_dir=images_dir,
                gt_dir=None,
                pred_dir=post_pred_dir,
                output_dir=cohort_out / "figures",
                task_mode=TaskMode(self.config.task_mode),
                model_label=self.config.model_display_name,
            )
            for pid in unlabeled_ids:
                img_p = images_dir / f"{pid}_0000.nii.gz"
                pred_p = post_pred_dir / f"{pid}.nii.gz"
                if img_p.is_file() and pred_p.is_file():
                    vis.render_unlabeled_case(pid, img_p, pred_p)

        self._package_cohort_niftis(cohort_key, images_dir, labels_dir, post_pred_dir, cohort_out)

    def run(self) -> None:
        """Executa preparação, planejamento padrão, treino, inferência dupla e avaliação."""
        self._prepare_env_and_trainers()
        cmr_dir = self._resolve_input_dataset(self.config.cmr_slug)
        hu_dir = self._resolve_input_dataset(self.config.hu_slug)

        dataset_dir = self.nnunet_raw / self.config.dataset_name
        images_ts = dataset_dir / "imagesTs"
        labels_ts = dataset_dir / "labelsTs"
        preds_cmr_raw = self.config.scratch_dir / "preds_cmr_raw"
        preds_hu_raw = self.config.scratch_dir / "preds_hu_raw"
        preds_cmr_raw.mkdir(parents=True, exist_ok=True)
        preds_hu_raw.mkdir(parents=True, exist_ok=True)

        # 1. Prepara Dataset501 (SEED=42) e coorte clínica HU-UFJF
        self._run_cmd(
            [
                sys.executable,
                "-m",
                "src.data.prepare_nnunet",
                "--input-dir",
                str(cmr_dir),
                "--nnunet-raw",
                str(self.nnunet_raw),
                "--task-mode",
                self.config.task_mode,
                "--hu-input-dir",
                str(hu_dir),
                "--hu-output-dir",
                str(self.hu_work_dir),
            ],
            cwd=self.repo_dir,
        )

        # 2. Planejamento padrão ExperimentPlanner (rápido e seguro na Tesla T4)
        self._run_cmd(
            [
                "nnUNetv2_plan_and_preprocess",
                "-d",
                str(self.config.dataset_id),
                "--verify_dataset_integrity",
                "-c",
                self.config.configuration,
            ]
        )

        # 3. Injeta splits_final.json garantindo Fold 0 idêntico ao SEED=42
        self._run_cmd(
            [
                sys.executable,
                "-m",
                "src.data.prepare_nnunet",
                "--input-dir",
                str(cmr_dir),
                "--nnunet-raw",
                str(self.nnunet_raw),
                "--task-mode",
                self.config.task_mode,
                "--nnunet-preprocessed",
                str(self.nnunet_preprocessed),
                "--inject-splits-only",
            ],
            cwd=self.repo_dir,
        )

        # 4. Treinamento com --npz para preservar probabilidades de validação
        self._run_cmd(
            [
                "nnUNetv2_train",
                str(self.config.dataset_id),
                self.config.configuration,
                str(self.config.fold),
                "-tr",
                self.config.trainer,
                "--npz",
            ]
        )

        # 5. Inferência com probabilidades em CMR-MULTI Test (N=7) e HU-UFJF (N=10 + patient_20)
        for in_dir, out_dir in (
            (images_ts, preds_cmr_raw),
            (self.hu_work_dir / "imagesHu", preds_hu_raw),
        ):
            self._run_cmd(
                [
                    "nnUNetv2_predict",
                    "-i",
                    str(in_dir),
                    "-o",
                    str(out_dir),
                    "-d",
                    str(self.config.dataset_id),
                    "-c",
                    self.config.configuration,
                    "-f",
                    str(self.config.fold),
                    "-tr",
                    self.config.trainer,
                    "--save_probabilities",
                ]
            )

        # 6. Avaliação completa (CMR-MULTI Test + HU-UFJF Zero-Shot)
        self._evaluate_cohort(
            cohort_key="cmr_multi_test",
            cohort_display=f"CMR-MULTI Test ({self.config.model_display_name})",
            images_dir=images_ts,
            labels_dir=labels_ts,
            raw_pred_dir=preds_cmr_raw,
        )
        hu_manifest = json.loads((self.hu_work_dir / "hu_manifest.json").read_text(encoding="utf-8"))
        self._evaluate_cohort(
            cohort_key="hu_ufjf_external",
            cohort_display=f"HU-UFJF Zero-Shot ({self.config.model_display_name})",
            images_dir=self.hu_work_dir / "imagesHu",
            labels_dir=self.hu_work_dir / "labelsHu",
            raw_pred_dir=preds_hu_raw,
            unlabeled_ids=hu_manifest.get("unlabeled_ids", []),
        )

        # 7. Exporta planos, progresso e pacote reutilizável de pesos
        plans_src = self.nnunet_preprocessed / self.config.dataset_name / "nnUNetPlans.json"
        if plans_src.is_file():
            shutil.copy2(plans_src, self.export_dir / "nnUNetPlans.json")
        self._export_reusable_model_bundle("nnUNetPlans")
        LOGGER.info("Experimento %s concluído com sucesso! Saídas em %s", self.config.exp_key, self.export_dir)
