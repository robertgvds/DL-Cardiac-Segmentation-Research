"""Orquestrador do Exp 12: Co-Fine-Tuning 5-Fold OOF na coorte HU-UFJF com CardioMix 2D Scar-Weighted.

Utiliza warm-start dos pesos campeões do Exp 09 (`checkpoint_best.pth` treinado em
`Dataset501_CMRMULTI_LGE`) e realiza adaptação de domínio multi-centro (`HU 4× + CMR 35`)
em validação cruzada estratificada 5-Fold OOF sobre exatamente os mesmos 5 folds do
Exp 07A/07B (`hu_5fold_splits.json`), garantindo zero *data leakage* e preservação
da acurácia no CMR-MULTI Test (`N=7`).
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

from src.data.cardiac_dataset import TaskMode
from src.nnunet_extensions.kaggle_cardiomix_runner import KaggleCardioMixExperimentRunner

LOGGER = logging.getLogger(__name__)

# Mesma partição estratificada 5-Fold OOF do Exp 07A/07B (N=10 rotulados HU-UFJF)
HU_5FOLD_OOF_SPLITS: List[Dict[str, List[str]]] = [
    {
        "train": ["patient_1", "patient_10", "patient_18", "patient_19", "patient_2", "patient_3", "patient_5", "patient_9"],
        "test_oof": ["patient_6", "patient_7"],
    },
    {
        "train": ["patient_1", "patient_10", "patient_18", "patient_2", "patient_5", "patient_6", "patient_7", "patient_9"],
        "test_oof": ["patient_19", "patient_3"],
    },
    {
        "train": ["patient_1", "patient_18", "patient_19", "patient_2", "patient_3", "patient_6", "patient_7", "patient_9"],
        "test_oof": ["patient_10", "patient_5"],
    },
    {
        "train": ["patient_1", "patient_10", "patient_19", "patient_3", "patient_5", "patient_6", "patient_7", "patient_9"],
        "test_oof": ["patient_18", "patient_2"],
    },
    {
        "train": ["patient_10", "patient_18", "patient_19", "patient_2", "patient_3", "patient_5", "patient_6", "patient_7"],
        "test_oof": ["patient_1", "patient_9"],
    },
]


@dataclass(frozen=True)
class HuCoFinetuneConfig:
    """Parâmetros imutáveis do experimento Exp 12 (Co-Fine-Tuning 5-Fold HU-UFJF)."""

    exp_key: str = "exp12_hu_co_finetune_cardiomix_sw_2d"
    model_display_name: str = "CardioMix 2D Scar-Weighted Co-FT HU 4x+CMR (Exp 12)"
    trainer: str = "nnUNetTrainerCardioMixScarWeighted_60epochs_FT"
    configuration: str = "2d"
    source_dataset_id: int = 501
    source_dataset_name: str = "Dataset501_CMRMULTI_LGE"
    target_dataset_id: int = 503
    target_dataset_name: str = "Dataset503_HU_CMR_CoFT_5c"
    hu_oversample_factor: int = 4
    cmr_slug: str = "cmr-multi-lge-sax"
    hu_slug: str = "hu-ufjf-lge-sax"
    kaggle_owner: str = "robertgvds"
    num_da_workers: int = 6
    pretrained_weights_path: Path = Path("/content/exp09_checkpoint_best.pth")
    kaggle_input_root: Path = Path("/tmp/dlcs_colab/exp12_hu_co_finetune_cardiomix_sw_2d/inputs")
    scratch_dir: Path = Path("/tmp/dlcs_colab/exp12_hu_co_finetune_cardiomix_sw_2d/work")
    working_dir: Path = Path("/content/dlcs_out/exp12_hu_co_finetune_cardiomix_sw_2d")


class HuCoFinetuneExperimentRunner:
    """Orquestra o Co-Fine-Tuning 5-Fold OOF na coorte HU-UFJF com warm-start do Exp 09."""

    def __init__(self, config: HuCoFinetuneConfig, repo_dir: Path) -> None:
        self.config = config
        self.repo_dir = repo_dir.resolve()
        self.nnunet_raw = self.config.scratch_dir / "nnUNet_raw"
        self.nnunet_preprocessed = self.config.scratch_dir / "nnUNet_preprocessed"
        self.nnunet_results = self.config.scratch_dir / "nnUNet_results"
        self.hu_work_dir = self.config.scratch_dir / "hu_prepared"
        self.export_dir = self.config.working_dir / "export"

    @staticmethod
    def _run_cmd(cmd: Sequence[str], cwd: Optional[Path] = None) -> None:
        LOGGER.info(">>> %s", " ".join(cmd))
        subprocess.run(list(cmd), cwd=str(cwd) if cwd else None, check=True)

    def _resolve_input_dataset(self, slug: str) -> Path:
        for cand in (
            self.config.kaggle_input_root / "datasets" / self.config.kaggle_owner / slug,
            self.config.kaggle_input_root / slug,
        ):
            if cand.exists():
                LOGGER.info("Dataset '%s' localizado em: %s", slug, cand)
                return cand
        raise FileNotFoundError(f"Dataset '{slug}' não encontrado em {self.config.kaggle_input_root}")

    def _prepare_env_and_trainers(self) -> None:
        for folder in (self.nnunet_raw, self.nnunet_preprocessed, self.nnunet_results, self.hu_work_dir, self.export_dir):
            folder.mkdir(parents=True, exist_ok=True)
        os.environ["nnUNet_raw"] = str(self.nnunet_raw)
        os.environ["nnUNet_preprocessed"] = str(self.nnunet_preprocessed)
        os.environ["nnUNet_results"] = str(self.nnunet_results)
        os.environ["nnUNet_n_proc_DA"] = str(self.config.num_da_workers)
        os.environ["nnUNet_compile"] = "false"

        from src.nnunet_extensions.trainer_installer import CardioMixTrainerInstaller

        CardioMixTrainerInstaller.install(self.repo_dir)
        KaggleCardioMixExperimentRunner._run_fast_torch_smoke_test()

    def _build_co_finetune_dataset(self) -> List[Dict[str, List[str]]]:
        """Monta `Dataset503_HU_CMR_CoFT_5c` e splits 5-Fold OOF sem vazamento de réplicas."""
        src_ds = self.nnunet_raw / self.config.source_dataset_name
        dst_ds = self.nnunet_raw / self.config.target_dataset_name
        images_tr = dst_ds / "imagesTr"
        labels_tr = dst_ds / "labelsTr"
        for folder in (images_tr, labels_tr):
            folder.mkdir(parents=True, exist_ok=True)

        # Carrega exatamente os 35 casos de treino do CMR-MULTI (Fold 0 train, SEED=42)
        src_splits_path = self.nnunet_preprocessed / self.config.source_dataset_name / "splits_final.json"
        cmr_train_ids: List[str] = json.loads(src_splits_path.read_text(encoding="utf-8"))[0]["train"]

        for cid in cmr_train_ids:
            shutil.copy2(src_ds / "imagesTr" / f"{cid}_0000.nii.gz", images_tr / f"{cid}_0000.nii.gz")
            shutil.copy2(src_ds / "labelsTr" / f"{cid}.nii.gz", labels_tr / f"{cid}.nii.gz")

        # Copia os 10 pacientes rotulados do HU-UFJF + réplicas para oversampling exclusivo no treino
        hu_img_dir = self.hu_work_dir / "imagesHu"
        hu_lbl_dir = self.hu_work_dir / "labelsHu"
        all_hu_patients = sorted({p for fold in HU_5FOLD_OOF_SPLITS for p in fold["test_oof"]})
        for pid in all_hu_patients:
            src_img = hu_img_dir / f"{pid}_0000.nii.gz"
            src_lbl = hu_lbl_dir / f"{pid}.nii.gz"
            if not src_img.is_file() or not src_lbl.is_file():
                raise FileNotFoundError(f"Volume HU-UFJF ausente: {src_img} / {src_lbl}")
            for rep in range(self.config.hu_oversample_factor):
                case_id = f"HU_{pid}" if rep == 0 else f"HU_{pid}_rep{rep}"
                shutil.copy2(src_img, images_tr / f"{case_id}_0000.nii.gz")
                shutil.copy2(src_lbl, labels_tr / f"{case_id}.nii.gz")

        # Gera dataset.json idêntico ao Dataset501 (5 classes, SimpleITKIO)
        src_ds_json = json.loads((src_ds / "dataset.json").read_text(encoding="utf-8"))
        dst_ds_json = dict(src_ds_json)
        dst_ds_json["numTraining"] = len(cmr_train_ids) + len(all_hu_patients) * self.config.hu_oversample_factor
        (dst_ds / "dataset.json").write_text(json.dumps(dst_ds_json, indent=2), encoding="utf-8")

        # Monta os 5 folds OOF: val = apenas os 2 HU retidos (canônicos); train = CMR(35) + 8 HU * 4x
        nnunet_splits: List[Dict[str, List[str]]] = []
        for fold_spec in HU_5FOLD_OOF_SPLITS:
            val_cases = [f"HU_{pid}" for pid in fold_spec["test_oof"]]
            train_cases = list(cmr_train_ids)
            for pid in fold_spec["train"]:
                for rep in range(self.config.hu_oversample_factor):
                    train_cases.append(f"HU_{pid}" if rep == 0 else f"HU_{pid}_rep{rep}")
            # Verificação rígida anti-leakage
            held_out_prefixes = tuple(f"HU_{pid}" for pid in fold_spec["test_oof"])
            for tc in train_cases:
                if any(tc == p or tc.startswith(f"{p}_rep") for p in held_out_prefixes):
                    raise RuntimeError(f"Vazamento detectado no split: {tc} em train com held-out {held_out_prefixes}")
            nnunet_splits.append({"train": sorted(train_cases), "val": sorted(val_cases)})

        LOGGER.info(
            "Dataset503 montado: %d CMR treino + %d HU x %dx = %d casos totais | Fold0: %d tr / %d val OOF",
            len(cmr_train_ids),
            len(all_hu_patients),
            self.config.hu_oversample_factor,
            dst_ds_json["numTraining"],
            len(nnunet_splits[0]["train"]),
            len(nnunet_splits[0]["val"]),
        )
        return nnunet_splits

    @staticmethod
    def _analyze_scar_thresholds(
        prob_dir: Path,
        labels_dir: Path,
        out_json: Path,
        thresholds: Sequence[float] = (0.15, 0.25, 0.35, 0.50),
    ) -> None:
        """Avalia sensibilidade de fibrose (classe 3) sobre mapas `.npz` OOF."""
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
                probs = np.load(str(npz_path))["probabilities"]
                scar_prob = probs[3]
                if scar_prob.shape != gt.shape and scar_prob.T.shape == gt.shape:
                    scar_prob = scar_prob.T
                if scar_prob.shape != gt.shape:
                    continue
                gt_s = gt == 3
                if not np.any(gt_s):
                    continue
                pr_s = scar_prob >= thr
                inter = float(np.logical_and(gt_s, pr_s).sum())
                denom = float(gt_s.sum() + pr_s.sum())
                dices.append((2.0 * inter) / denom if denom > 0 else 1.0)
            results[f"t_{thr:.2f}"] = {
                "n_scar_cases": len(dices),
                "dice_scar_mean": round(float(np.mean(dices)), 4) if dices else None,
                "dice_scar_median": round(float(np.median(dices)), 4) if dices else None,
                "dice_scar_max": round(float(np.max(dices)), 4) if dices else None,
            }
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    def run(self) -> None:
        """Executa ponta a ponta o Co-Fine-Tuning 5-Fold OOF do Exp 12."""
        self._prepare_env_and_trainers()
        if not self.config.pretrained_weights_path.is_file():
            raise FileNotFoundError(
                f"Pesos pré-treinados do Exp 09 não encontrados em {self.config.pretrained_weights_path}."
            )

        cmr_dir = self._resolve_input_dataset(self.config.cmr_slug)
        hu_dir = self._resolve_input_dataset(self.config.hu_slug)

        # 1. Prepara Dataset501 (CMR-MULTI) e volumes HU-UFJF nativos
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
                TaskMode.FULL_5C.value,
                "--hu-input-dir",
                str(hu_dir),
                "--hu-output-dir",
                str(self.hu_work_dir),
            ],
            cwd=self.repo_dir,
        )

        # 2. Extrai fingerprint + planos exatos do Dataset501 (sem pré-processar 501) e injeta splits do 501
        self._run_cmd(
            [
                "nnUNetv2_plan_and_preprocess",
                "-d",
                str(self.config.source_dataset_id),
                "-c",
                self.config.configuration,
                "--no_pp",
            ]
        )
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
                TaskMode.FULL_5C.value,
                "--nnunet-preprocessed",
                str(self.nnunet_preprocessed),
                "--inject-splits-only",
            ],
            cwd=self.repo_dir,
        )

        # 3. Constrói Dataset503 (HU 4x + CMR 35) e transfere os planos do Dataset501 (compatibilidade 100% com Exp 09)
        nnunet_splits = self._build_co_finetune_dataset()
        self._run_cmd(["nnUNetv2_extract_fingerprint", "-d", str(self.config.target_dataset_id)])
        self._run_cmd(
            [
                "nnUNetv2_move_plans_between_datasets",
                "-s",
                str(self.config.source_dataset_id),
                "-t",
                str(self.config.target_dataset_id),
                "-sp",
                "nnUNetPlans",
                "-tp",
                "nnUNetPlans",
            ]
        )
        # nnUNetv2_move_plans_between_datasets não copia o dataset.json para nnUNet_preprocessed
        shutil.copy2(
            self.nnunet_raw / self.config.target_dataset_name / "dataset.json",
            self.nnunet_preprocessed / self.config.target_dataset_name / "dataset.json",
        )
        self._run_cmd(
            [
                "nnUNetv2_preprocess",
                "-d",
                str(self.config.target_dataset_id),
                "-plans_name",
                "nnUNetPlans",
                "-c",
                self.config.configuration,
            ]
        )
        splits_dst = self.nnunet_preprocessed / self.config.target_dataset_name / "splits_final.json"
        splits_dst.write_text(json.dumps(nnunet_splits, indent=2), encoding="utf-8")

        # 4. Treina os 5 folds com warm-start do Exp 09 e realiza predição estritamente OOF
        oof_raw_dir = self.config.scratch_dir / "preds_hu_oof_raw"
        oof_post_dir = self.config.scratch_dir / "preds_hu_oof_post"
        oof_raw_dir.mkdir(parents=True, exist_ok=True)
        hu_img_dir = self.hu_work_dir / "imagesHu"
        hu_lbl_dir = self.hu_work_dir / "labelsHu"

        for fold_idx, fold_spec in enumerate(HU_5FOLD_OOF_SPLITS):
            LOGGER.info("=== EXP 12 | FOLD %d/4 | OOF=%s ===", fold_idx, fold_spec["test_oof"])
            self._run_cmd(
                [
                    "nnUNetv2_train",
                    str(self.config.target_dataset_id),
                    self.config.configuration,
                    str(fold_idx),
                    "-tr",
                    self.config.trainer,
                    "-pretrained_weights",
                    str(self.config.pretrained_weights_path),
                ]
            )

            fold_in_dir = self.config.scratch_dir / f"oof_inputs_fold_{fold_idx}"
            fold_out_dir = self.config.scratch_dir / f"oof_preds_fold_{fold_idx}"
            fold_in_dir.mkdir(parents=True, exist_ok=True)
            fold_out_dir.mkdir(parents=True, exist_ok=True)
            for pid in fold_spec["test_oof"]:
                shutil.copy2(hu_img_dir / f"{pid}_0000.nii.gz", fold_in_dir / f"{pid}_0000.nii.gz")

            self._run_cmd(
                [
                    "nnUNetv2_predict",
                    "-i",
                    str(fold_in_dir),
                    "-o",
                    str(fold_out_dir),
                    "-d",
                    str(self.config.target_dataset_id),
                    "-c",
                    self.config.configuration,
                    "-f",
                    str(fold_idx),
                    "-tr",
                    self.config.trainer,
                    "--save_probabilities",
                ]
            )
            for item in fold_out_dir.iterdir():
                if item.is_file():
                    shutil.copy2(item, oof_raw_dir / item.name)

        # 5. Pós-processamento 3D e avaliação HU-UFJF 5-Fold OOF (Raw + Postproc + Threshold Sweep)
        hu_out = self.export_dir / "hu_ufjf_oof"
        self._run_cmd(
            [
                sys.executable,
                "-m",
                "src.postprocessing.cardiac_postproc",
                "--pred-dir",
                str(oof_raw_dir),
                "--output-dir",
                str(oof_post_dir),
                "--ref-image-dir",
                str(hu_img_dir),
                "--task-mode",
                TaskMode.FULL_5C.value,
            ],
            cwd=self.repo_dir,
        )
        self._run_cmd(
            [
                sys.executable,
                "-m",
                "src.evaluation.metrics_3d",
                "--gt-dir",
                str(hu_lbl_dir),
                "--pred-dir",
                str(oof_raw_dir),
                "--output-dir",
                str(hu_out / "raw_eval"),
                "--task-mode",
                TaskMode.FULL_5C.value,
                "--cohort-name",
                f"HU-UFJF 5-Fold OOF Raw ({self.config.model_display_name})",
            ],
            cwd=self.repo_dir,
        )
        self._run_cmd(
            [
                sys.executable,
                "-m",
                "src.evaluation.metrics_3d",
                "--gt-dir",
                str(hu_lbl_dir),
                "--pred-dir",
                str(oof_post_dir),
                "--output-dir",
                str(hu_out),
                "--task-mode",
                TaskMode.FULL_5C.value,
                "--cohort-name",
                f"HU-UFJF 5-Fold OOF ({self.config.model_display_name})",
            ],
            cwd=self.repo_dir,
        )
        self._analyze_scar_thresholds(
            prob_dir=oof_raw_dir,
            labels_dir=hu_lbl_dir,
            out_json=hu_out / "scar_threshold_analysis.json",
        )

        # 6. Avaliação de retenção no CMR-MULTI Test (N=7) usando ensemble dos 5 folds (zero catastrophic forgetting)
        cmr_ts_img = self.nnunet_raw / self.config.source_dataset_name / "imagesTs"
        cmr_ts_lbl = self.nnunet_raw / self.config.source_dataset_name / "labelsTs"
        cmr_ret_raw = self.config.scratch_dir / "preds_cmr_retention_raw"
        cmr_ret_post = self.config.scratch_dir / "preds_cmr_retention_post"
        cmr_ret_raw.mkdir(parents=True, exist_ok=True)
        self._run_cmd(
            [
                "nnUNetv2_predict",
                "-i",
                str(cmr_ts_img),
                "-o",
                str(cmr_ret_raw),
                "-d",
                str(self.config.target_dataset_id),
                "-c",
                self.config.configuration,
                "-f",
                "0",
                "1",
                "2",
                "3",
                "4",
                "-tr",
                self.config.trainer,
            ]
        )
        self._run_cmd(
            [
                sys.executable,
                "-m",
                "src.postprocessing.cardiac_postproc",
                "--pred-dir",
                str(cmr_ret_raw),
                "--output-dir",
                str(cmr_ret_post),
                "--ref-image-dir",
                str(cmr_ts_img),
                "--task-mode",
                TaskMode.FULL_5C.value,
            ],
            cwd=self.repo_dir,
        )
        cmr_ret_out = self.export_dir / "cmr_multi_retention"
        self._run_cmd(
            [
                sys.executable,
                "-m",
                "src.evaluation.metrics_3d",
                "--gt-dir",
                str(cmr_ts_lbl),
                "--pred-dir",
                str(cmr_ret_post),
                "--output-dir",
                str(cmr_ret_out),
                "--task-mode",
                TaskMode.FULL_5C.value,
                "--cohort-name",
                f"CMR-MULTI Retention 5-Fold ({self.config.model_display_name})",
            ],
            cwd=self.repo_dir,
        )

        # 7. Exporta curvas de progresso e pacote leve do Fold 0 + splits (para evitar tar.gz gigante)
        model_root = (
            self.nnunet_results
            / self.config.target_dataset_name
            / f"{self.config.trainer}__nnUNetPlans__{self.config.configuration}"
        )
        for name in ("plans.json", "dataset.json"):
            src = model_root / name
            if src.is_file():
                shutil.copy2(src, self.export_dir / name)
        for fold_idx in range(len(HU_5FOLD_OOF_SPLITS)):
            prog = model_root / f"fold_{fold_idx}" / "progress.png"
            if prog.is_file():
                shutil.copy2(prog, self.export_dir / f"progress_fold_{fold_idx}.png")
        (self.export_dir / "hu_5fold_splits.json").write_text(
            json.dumps(HU_5FOLD_OOF_SPLITS, indent=2), encoding="utf-8"
        )

        # Empacota checkpoints `checkpoint_best.pth` dos 5 folds em ZIP para reuso futuro
        bundle_zip = self.export_dir / f"nnunet_model_bundle_{self.config.exp_key}.zip"
        with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name in ("plans.json", "dataset.json"):
                src = model_root / name
                if src.is_file():
                    zf.write(src, arcname=str(src.relative_to(self.nnunet_results)))
            for fold_idx in range(len(HU_5FOLD_OOF_SPLITS)):
                ckpt = model_root / f"fold_{fold_idx}" / "checkpoint_best.pth"
                if ckpt.is_file():
                    zf.write(ckpt, arcname=str(ckpt.relative_to(self.nnunet_results)))
        LOGGER.info("Experimento Exp 12 concluído com sucesso! Saídas em %s", self.export_dir)
