"""Orquestrador reutilizável para experimentos EMIDEC (`Dataset502_EMIDEC_LGE`) no Kaggle.

Suporta diretamente a ablação controlada Exp 10A (`all_100`: 67 patológicos + 33 normais)
vs. Exp 10B (`pathological_only`: somente patológicos no treino) utilizando exatamente o
mesmo modelo (`CardioMix 2D`) e avaliando no mesmo teste inédito fixo (`N=20`: 13 pat +
7 norm). Quando `cmr-multi-lge-sax` e `hu-ufjf-lge-sax` também estão montados, executa
adicionalmente avaliação *zero-shot* de transferência de fibrose (harmonizando `MI|MVO -> Scar`).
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

from src.data.cardiac_dataset import NiftiVolumeIO, TaskMode
from src.data.prepare_emidec_nnunet import EmidecCohortMode
from src.evaluation.emidec_metrics_3d import (
    EmidecMaskPostProcessor,
    EmidecMetrics3DEvaluator,
    EmidecPanelVisualizer,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmidecKaggleConfig:
    """Parâmetros imutáveis de um experimento EMIDEC (`Dataset502`) no Kaggle."""

    exp_key: str
    model_display_name: str
    cohort_mode: str = EmidecCohortMode.ALL_100.value
    merge_pathology: bool = False
    trainer: str = "nnUNetTrainerCardioMixBot_250epochs"
    configuration: str = "2d"
    install_cardiomix_trainers: bool = True
    branch: str = "exp/scar-loss-and-emidec"
    dataset_id: int = 502
    dataset_name: str = "Dataset502_EMIDEC_LGE"
    emidec_slug: str = "emidec-lge-sax"
    cmr_slug: str = "cmr-multi-lge-sax"
    hu_slug: str = "hu-ufjf-lge-sax"
    kaggle_owner: str = "robertgvds"
    fold: int = 0
    num_da_workers: int = 4
    kaggle_input_root: Path = Path("/kaggle/input")
    scratch_dir: Path = Path("/tmp/dlcs_emidec")
    working_dir: Path = Path("/kaggle/working")


class KaggleEmidecExperimentRunner:
    """Executa ponta a ponta os experimentos Exp 10A e Exp 10B na GPU do Kaggle."""

    def __init__(self, config: EmidecKaggleConfig, repo_dir: Path) -> None:
        self.config = config
        self.repo_dir = repo_dir.resolve()
        self.nnunet_raw = self.config.scratch_dir / "nnUNet_raw"
        self.nnunet_preprocessed = self.config.scratch_dir / "nnUNet_preprocessed"
        self.nnunet_results = self.config.scratch_dir / "nnUNet_results"
        self.export_dir = self.config.working_dir / "export"

    def _resolve_input_dataset(self, slug: str, required: bool = True) -> Optional[Path]:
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
        if required:
            raise FileNotFoundError(f"Dataset obrigatório '{slug}' não encontrado em {self.config.kaggle_input_root}")
        LOGGER.info("Dataset opcional '%s' não montado; pulando avaliação externa correspondente.", slug)
        return None

    @staticmethod
    def _run_cmd(cmd: Sequence[str], cwd: Optional[Path] = None) -> None:
        LOGGER.info(">>> %s", " ".join(cmd))
        subprocess.run(list(cmd), cwd=str(cwd) if cwd else None, check=True)

    def _prepare_env_and_trainers(self) -> None:
        for folder in (self.nnunet_raw, self.nnunet_preprocessed, self.nnunet_results, self.export_dir):
            folder.mkdir(parents=True, exist_ok=True)
        os.environ["nnUNet_raw"] = str(self.nnunet_raw)
        os.environ["nnUNet_preprocessed"] = str(self.nnunet_preprocessed)
        os.environ["nnUNet_results"] = str(self.nnunet_results)
        os.environ["nnUNet_n_proc_DA"] = str(self.config.num_da_workers)
        os.environ["nnUNet_compile"] = "false"

        if self.config.install_cardiomix_trainers:
            from src.nnunet_extensions.kaggle_cardiomix_runner import KaggleCardioMixExperimentRunner
            from src.nnunet_extensions.trainer_installer import CardioMixTrainerInstaller

            CardioMixTrainerInstaller.install(self.repo_dir)
            KaggleCardioMixExperimentRunner._run_fast_torch_smoke_test()

    @staticmethod
    def _analyze_pathology_probability_thresholds(
        prob_dir: Path,
        labels_dir: Path,
        out_json: Path,
        thresholds: Sequence[float] = (0.15, 0.25, 0.35, 0.50),
    ) -> None:
        """Avalia sensibilidade da patologia combinada (`P(MI) + P(MVO)`) e MI isolado sobre `.npz`."""
        npz_files = sorted(prob_dir.glob("*.npz"))
        if not npz_files:
            return
        results: Dict[str, Dict[str, float]] = {}
        for thr in thresholds:
            mi_dices: List[float] = []
            pat_dices: List[float] = []
            fp_healthy_mls: List[float] = []
            for npz_path in npz_files:
                pid = npz_path.stem
                gt_path = labels_dir / f"{pid}.nii.gz"
                if not gt_path.is_file():
                    continue
                gt_nii = nib.load(str(gt_path))
                gt = np.rint(np.squeeze(gt_nii.get_fdata())).astype(np.int16)
                zooms = gt_nii.header.get_zooms()[:3]
                voxel_vol_ml = float(zooms[0]) * float(zooms[1]) * float(zooms[2]) / 1000.0

                probs = np.load(str(npz_path))["probabilities"]
                mi_prob = probs[3]
                pat_prob = (probs[3] + probs[4]) if probs.shape[0] > 4 else probs[3]
                if mi_prob.shape != gt.shape and mi_prob.T.shape == gt.shape:
                    mi_prob = mi_prob.T
                    pat_prob = pat_prob.T
                if mi_prob.shape != gt.shape:
                    continue

                gt_mi = gt == 3
                gt_pat = (gt == 3) | (gt == 4)
                pr_mi = mi_prob >= thr
                pr_pat = pat_prob >= thr

                if np.any(gt_mi):
                    inter = float(np.logical_and(gt_mi, pr_mi).sum())
                    denom = float(gt_mi.sum() + pr_mi.sum())
                    mi_dices.append((2.0 * inter) / denom if denom > 0 else 1.0)
                if np.any(gt_pat):
                    inter = float(np.logical_and(gt_pat, pr_pat).sum())
                    denom = float(gt_pat.sum() + pr_pat.sum())
                    pat_dices.append((2.0 * inter) / denom if denom > 0 else 1.0)
                else:
                    fp_healthy_mls.append(float(pr_pat.sum()) * voxel_vol_ml)

            results[f"t_{thr:.2f}"] = {
                "n_mi_cases": len(mi_dices),
                "dice_mi_mean": round(float(np.mean(mi_dices)), 4) if mi_dices else None,
                "dice_mi_median": round(float(np.median(mi_dices)), 4) if mi_dices else None,
                "n_pathology_cases": len(pat_dices),
                "dice_pathology_mean": round(float(np.mean(pat_dices)), 4) if pat_dices else None,
                "dice_pathology_median": round(float(np.median(pat_dices)), 4) if pat_dices else None,
                "healthy_fp_mean_ml": round(float(np.mean(fp_healthy_mls)), 4) if fp_healthy_mls else None,
            }
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        LOGGER.info("Análise de limiar EMIDEC salva em %s", out_json)

    def _package_niftis(
        self,
        cohort_key: str,
        images_dir: Path,
        labels_dir: Path,
        pred_dir: Path,
        out_dir: Path,
    ) -> Path:
        """Empacota LGE + GT + PRED em ZIP para inspeção no 3D Slicer."""
        bundle_dir = self.config.scratch_dir / f"bundle_{cohort_key}"
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir)
        bundle_dir.mkdir(parents=True, exist_ok=True)

        for pred_file in sorted(pred_dir.glob("*.nii.gz")):
            pid = pred_file.name[:-7]
            p_dir = bundle_dir / pid
            p_dir.mkdir(parents=True, exist_ok=True)
            img_src = images_dir / f"{pid}_0000.nii.gz"
            gt_src = labels_dir / f"{pid}.nii.gz"
            if img_src.exists():
                shutil.copy2(img_src, p_dir / f"{pid}_LGE.nii.gz")
            if gt_src.exists():
                shutil.copy2(gt_src, p_dir / f"{pid}_GT.nii.gz")
            shutil.copy2(pred_file, p_dir / f"{pid}_PRED.nii.gz")

        zip_base = out_dir / f"niftis_predicoes_{cohort_key}_{self.config.exp_key}"
        zip_path = Path(shutil.make_archive(str(zip_base), "zip", str(bundle_dir)))
        shutil.rmtree(bundle_dir, ignore_errors=True)
        return zip_path

    @staticmethod
    def _harmonize_emidec_preds_for_5c_scar(src_pred_dir: Path, dst_pred_dir: Path) -> None:
        """Converte predições EMIDEC (`3=MI, 4=MVO`) para `3=Scar` (sem VD -> classe 4 zerada)."""
        dst_pred_dir.mkdir(parents=True, exist_ok=True)
        for pred_path in sorted(src_pred_dir.iterdir()):
            if not NiftiVolumeIO.is_nifti_file(pred_path):
                continue
            cid = NiftiVolumeIO.strip_suffix(pred_path.name)
            arr, nii = NiftiVolumeIO.load_volume(pred_path, is_mask=True)
            harmonized = np.zeros_like(arr, dtype=np.int16)
            harmonized[arr == 1] = 1
            harmonized[arr == 2] = 2
            harmonized[(arr == 3) | (arr == 4)] = 3
            NiftiVolumeIO.save_mask_like(
                harmonized,
                nii.affine.copy(),
                nii.header["pixdim"].copy(),
                dst_pred_dir / f"{cid}.nii.gz",
                dtype=np.int16,
            )

    def _evaluate_zero_shot_external(self, cmr_dir: Optional[Path], hu_dir: Optional[Path]) -> None:
        """Executa avaliação *zero-shot* de transferência de fibrose em CMR-MULTI Test e HU-UFJF."""
        if cmr_dir is None:
            return
        ext_raw = self.config.scratch_dir / "external_cmr_raw"
        hu_work = self.config.scratch_dir / "external_hu_prepared"
        cmd = [
            sys.executable,
            "-m",
            "src.data.prepare_nnunet",
            "--input-dir",
            str(cmr_dir),
            "--nnunet-raw",
            str(ext_raw),
            "--task-mode",
            TaskMode.FULL_5C.value,
        ]
        if hu_dir is not None:
            cmd.extend(["--hu-input-dir", str(hu_dir), "--hu-output-dir", str(hu_work)])
        self._run_cmd(cmd, cwd=self.repo_dir)

        cohorts = [
            (
                "cmr_multi_zeroshot",
                f"CMR-MULTI Zero-Shot ({self.config.model_display_name})",
                ext_raw / "Dataset501_CMRMULTI_LGE" / "imagesTs",
                ext_raw / "Dataset501_CMRMULTI_LGE" / "labelsTs",
            )
        ]
        if hu_dir is not None:
            cohorts.append(
                (
                    "hu_ufjf_zeroshot",
                    f"HU-UFJF Zero-Shot ({self.config.model_display_name})",
                    hu_work / "imagesHu",
                    hu_work / "labelsHu",
                )
            )

        postproc = EmidecMaskPostProcessor()
        for key, display, img_dir, lbl_dir in cohorts:
            raw_pred = self.config.scratch_dir / f"preds_{key}_raw"
            post_pred = self.config.scratch_dir / f"preds_{key}_post"
            harm_pred = self.config.scratch_dir / f"preds_{key}_harmonized"
            raw_pred.mkdir(parents=True, exist_ok=True)
            self._run_cmd(
                [
                    "nnUNetv2_predict",
                    "-i",
                    str(img_dir),
                    "-o",
                    str(raw_pred),
                    "-d",
                    str(self.config.dataset_id),
                    "-c",
                    self.config.configuration,
                    "-f",
                    str(self.config.fold),
                    "-tr",
                    self.config.trainer,
                ]
            )
            postproc.process_directory(raw_pred, post_pred, ref_image_dir=img_dir)
            self._harmonize_emidec_preds_for_5c_scar(post_pred, harm_pred)
            self._run_cmd(
                [
                    sys.executable,
                    "-m",
                    "src.evaluation.metrics_3d",
                    "--gt-dir",
                    str(lbl_dir),
                    "--pred-dir",
                    str(harm_pred),
                    "--output-dir",
                    str(self.export_dir / key),
                    "--task-mode",
                    TaskMode.FULL_5C.value,
                    "--cohort-name",
                    display,
                ],
                cwd=self.repo_dir,
            )

    def _export_reusable_model_bundle(self, plans_name: str = "nnUNetPlans") -> Path:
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
        LOGGER.info("Pacote de pesos EMIDEC salvo em %s", bundle_zip)
        return bundle_zip

    def run(self) -> None:
        """Executa preparação EMIDEC, treino, avaliação no teste fixo N=20 e transferência zero-shot."""
        self._prepare_env_and_trainers()
        emidec_dir = self._resolve_input_dataset(self.config.emidec_slug, required=True)
        assert emidec_dir is not None
        cmr_dir = self._resolve_input_dataset(self.config.cmr_slug, required=False)
        hu_dir = self._resolve_input_dataset(self.config.hu_slug, required=False)

        dataset_dir = self.nnunet_raw / self.config.dataset_name
        images_ts = dataset_dir / "imagesTs"
        labels_ts = dataset_dir / "labelsTs"
        preds_raw = self.config.scratch_dir / "preds_emidec_raw"
        preds_post = self.config.scratch_dir / "preds_emidec_post"
        preds_raw.mkdir(parents=True, exist_ok=True)

        # 1. Converte EMIDEC para Dataset502_EMIDEC_LGE (all_100 ou pathological_only; 5c ou 4c unificado)
        prep_cmd = [
            sys.executable,
            "-m",
            "src.data.prepare_emidec_nnunet",
            "--input-dir",
            str(emidec_dir),
            "--nnunet-raw",
            str(self.nnunet_raw),
            "--cohort-mode",
            self.config.cohort_mode,
        ]
        if self.config.merge_pathology:
            prep_cmd.append("--merge-pathology")
        self._run_cmd(prep_cmd, cwd=self.repo_dir)

        # 2. Planejamento e pré-processamento padrão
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

        # 3. Injeta splits determinísticos SEED=42
        self._run_cmd(
            [
                sys.executable,
                "-m",
                "src.data.prepare_emidec_nnunet",
                "--input-dir",
                str(emidec_dir),
                "--nnunet-raw",
                str(self.nnunet_raw),
                "--cohort-mode",
                self.config.cohort_mode,
                "--nnunet-preprocessed",
                str(self.nnunet_preprocessed),
                "--inject-splits-only",
            ],
            cwd=self.repo_dir,
        )

        # 4. Treinamento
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

        # 5. Inferência no teste fixo EMIDEC (N=20: 13 patológicos + 7 normais)
        self._run_cmd(
            [
                "nnUNetv2_predict",
                "-i",
                str(images_ts),
                "-o",
                str(preds_raw),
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

        # 6. Pós-processamento e avaliação dupla (Raw + Postproc) no EMIDEC Test N=20
        emidec_out = self.export_dir / "emidec_test"
        EmidecMaskPostProcessor().process_directory(preds_raw, preds_post, ref_image_dir=images_ts)
        EmidecMetrics3DEvaluator(
            gt_dir=labels_ts,
            pred_dir=preds_raw,
            output_dir=emidec_out / "raw_eval",
            cohort_name=f"EMIDEC Test Raw ({self.config.model_display_name})",
        ).run()
        EmidecMetrics3DEvaluator(
            gt_dir=labels_ts,
            pred_dir=preds_post,
            output_dir=emidec_out,
            cohort_name=f"EMIDEC Test ({self.config.model_display_name})",
        ).run()
        self._analyze_pathology_probability_thresholds(
            prob_dir=preds_raw,
            labels_dir=labels_ts,
            out_json=emidec_out / "pathology_threshold_analysis.json",
        )
        EmidecPanelVisualizer(
            image_dir=images_ts,
            gt_dir=labels_ts,
            pred_dir=preds_post,
            output_dir=emidec_out / "figures",
            model_label=self.config.model_display_name,
        ).render_overview(max_cases=8)
        self._package_niftis("emidec_test", images_ts, labels_ts, preds_post, emidec_out)

        # Copia manifesto de splits para rastreabilidade 100% reproduzível
        manifest_src = dataset_dir / "emidec_manifest.json"
        if manifest_src.is_file():
            shutil.copy2(manifest_src, self.export_dir / "emidec_manifest.json")

        # 7. Avaliação bônus Zero-Shot em CMR-MULTI e HU-UFJF (transferência de fibrose)
        self._evaluate_zero_shot_external(cmr_dir=cmr_dir, hu_dir=hu_dir)

        # 8. Exporta planos e pacote reutilizável de pesos
        plans_src = self.nnunet_preprocessed / self.config.dataset_name / "nnUNetPlans.json"
        if plans_src.is_file():
            shutil.copy2(plans_src, self.export_dir / "nnUNetPlans.json")
        self._export_reusable_model_bundle("nnUNetPlans")
        LOGGER.info("Experimento EMIDEC %s concluído! Saídas em %s", self.config.exp_key, self.export_dir)
