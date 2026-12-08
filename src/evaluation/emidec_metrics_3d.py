"""Avaliação 3D oficial EMIDEC (`0=Bg, 1=VE, 2=Mio, 3=MI/Scar, 4=MVO`), pós-processamento e visualização.

Calcula na resolução física nativa (`pixdim`) todas as métricas oficiais do
benchmark EMIDEC (Lalande et al. / MICCAI) e métricas clínicas comparáveis:
  - Dice 3D GT+: `VE (1)`, `Miocárdio Total (2|3|4)`, `Miocárdio Saudável (2)`,
    `Infarto/MI (3)`, `MVO (4)` e **`Patologia Combinada (3|4)`** (MI + MVO).
  - Board DSC estrito (`both empty = 1.0`, `one empty = 0.0`).
  - Distâncias de superfície 3D em mm (`HD95` e `ASD`).
  - Métricas volumétricas oficiais EMIDEC: `AVD` (mL), `AVDR` (% do miocárdio),
    `vPCC` e `RAE` de massa patológica.
  - Análise dedicada de **Falsos Positivos em pacientes saudáveis** (essencial
    para a ablação Exp 10A `100 casos` vs. Exp 10B `67 patológicos`).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, label as cc_label
from scipy.stats import pearsonr

from src.data.cardiac_dataset import NiftiVolumeIO
from src.evaluation.metrics_3d import MYOCARDIAL_DENSITY_G_PER_ML, BinarySurfaceMetrics

LOGGER = logging.getLogger(__name__)

EMIDEC_PALETTE_RGBA: Dict[int, Tuple[float, float, float, float]] = {
    1: (0.18, 0.55, 0.96, 0.55),  # VE (Azul)
    2: (0.16, 0.78, 0.45, 0.55),  # Miocárdio Saudável (Verde)
    3: (0.94, 0.22, 0.22, 0.85),  # Infarto / MI (Vermelho)
    4: (0.85, 0.20, 0.85, 0.90),  # MVO / No-reflow (Magenta)
}

EMIDEC_LABELS_PT: Dict[int, str] = {
    1: "VE",
    2: "Mio Saudável",
    3: "Infarto (MI)",
    4: "MVO (No-Reflow)",
}


class EmidecMaskPostProcessor:
    """Pós-processamento anatômico 3D para máscaras EMIDEC (`0=Bg,1=VE,2=Mio,3=MI,4=MVO`).

    Mantém o maior componente conexo cardíaco 3D e reatribui micro-componentes
    isolados de patologia (`MI`/`MVO`) encostados ao miocárdio para `Myo (2)`
    (inspirado em Chen & Peng, `CMRSeg_018`, MICCAI 2026), preservando a parede
    miocárdica sem gerar buracos.
    """

    def __init__(self, min_isolated_lesion_voxels: int = 10) -> None:
        self.min_isolated_lesion_voxels = int(min_isolated_lesion_voxels)

    def apply(self, pred_mask_3d: np.ndarray) -> np.ndarray:
        """Aplica LCC cardíaco 3D e limpeza conservadora de micro-ruídos patológicos."""
        cleaned = np.rint(pred_mask_3d).astype(np.int16, copy=True)
        fg = cleaned > 0
        if not np.any(fg):
            return cleaned

        struct_26 = np.ones((3, 3, 3), dtype=np.int32)
        xy_struct = np.zeros((3, 3, 3), dtype=bool)
        xy_struct[:, :, 1] = True
        fg_grouped = binary_dilation(fg, structure=xy_struct, iterations=2)
        labeled_fg, num_fg = cc_label(fg_grouped, structure=struct_26)
        if num_fg > 1:
            best_group = max(
                range(1, num_fg + 1),
                key=lambda gid: int(np.count_nonzero(fg & (labeled_fg == gid))),
            )
            cleaned[labeled_fg != best_group] = 0

        pathology_mask = (cleaned == 3) | (cleaned == 4)
        if np.any(pathology_mask):
            anchor_region = binary_dilation((cleaned == 1) | (cleaned == 2), structure=struct_26)
            labeled_pat, num_pat = cc_label(pathology_mask, structure=struct_26)
            total_pat_voxels = int(np.count_nonzero(pathology_mask))
            for comp_id in range(1, num_pat + 1):
                comp = labeled_pat == comp_id
                voxels = int(np.count_nonzero(comp))
                touches_myo = bool(np.any(comp & anchor_region))
                if voxels < self.min_isolated_lesion_voxels and not touches_myo:
                    cleaned[comp] = 0
                elif voxels < 6 and touches_myo and total_pat_voxels < self.min_isolated_lesion_voxels:
                    # Reatribui micro-resíduo isolado para miocárdio saudável
                    cleaned[comp] = 2

        return cleaned

    def process_directory(self, pred_dir: Path, output_dir: Path, ref_image_dir: Optional[Path] = None) -> int:
        """Pós-processa um diretório de predições EMIDEC preservando `affine` e `pixdim`."""
        output_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for pred_path in sorted(pred_dir.iterdir()):
            if not NiftiVolumeIO.is_nifti_file(pred_path):
                continue
            case_id = NiftiVolumeIO.strip_suffix(pred_path.name)
            pred_arr, pred_nii = NiftiVolumeIO.load_volume(pred_path, is_mask=True)
            cleaned = self.apply(pred_arr)

            ref_nii = pred_nii
            if ref_image_dir is not None:
                cand = NiftiVolumeIO.find_nifti_by_stem(ref_image_dir, f"{case_id}_0000")
                if cand is None:
                    cand = NiftiVolumeIO.find_nifti_by_stem(ref_image_dir, case_id)
                if cand is not None:
                    ref_nii = nib.load(str(cand))

            NiftiVolumeIO.save_mask_like(
                cleaned,
                ref_nii.affine.copy(),
                ref_nii.header["pixdim"].copy(),
                output_dir / f"{case_id}.nii.gz",
                dtype=np.int16,
            )
            count += 1
        LOGGER.info("Pós-processamento EMIDEC 3D concluído para %d volumes em %s", count, output_dir)
        return count


@dataclass(frozen=True)
class EmidecPatientMetrics3D:
    """Métricas 3D consolidadas de um paciente EMIDEC na resolução física original."""

    patient_id: str
    is_pathological: bool
    has_mi: bool
    has_mvo: bool
    dice_lv: float
    dice_myo_total: float
    dice_myo_healthy: float
    dice_mi: float
    dice_mvo: float
    dice_pathology_combined: float
    board_dice_mi: float
    board_dice_mvo: float
    board_dice_pathology: float
    hd95_myo_total_mm: float
    hd95_mi_mm: float
    hd95_pathology_mm: float
    asd_myo_total_mm: float
    asd_mi_mm: float
    asd_pathology_mm: float
    gt_myo_volume_ml: float
    pred_myo_volume_ml: float
    avd_myo_ml: float
    gt_mi_volume_ml: float
    pred_mi_volume_ml: float
    avd_mi_ml: float
    avdr_mi_pct: float
    gt_mvo_volume_ml: float
    pred_mvo_volume_ml: float
    avd_mvo_ml: float
    avdr_mvo_pct: float
    gt_pathology_volume_ml: float
    pred_pathology_volume_ml: float
    avd_pathology_ml: float
    avdr_pathology_pct: float
    pathology_mass_rae: float
    healthy_fp_mi_voxels: int
    healthy_fp_mvo_voxels: int
    healthy_fp_pathology_voxels: int
    healthy_fp_pathology_ml: float


class EmidecMetrics3DEvaluator:
    """Avalia predições NIfTI no benchmark EMIDEC (5 classes: Bg, LV, Myo, MI, MVO)."""

    def __init__(self, gt_dir: Path, pred_dir: Path, output_dir: Path, cohort_name: str = "EMIDEC") -> None:
        self.gt_dir = gt_dir
        self.pred_dir = pred_dir
        self.output_dir = output_dir
        self.cohort_name = cohort_name

    @staticmethod
    def _index_nifti_files(directory: Path) -> Dict[str, Path]:
        return {
            NiftiVolumeIO.strip_suffix(p.name): p
            for p in sorted(directory.iterdir())
            if NiftiVolumeIO.is_nifti_file(p)
        }

    def evaluate_patient(self, patient_id: str, gt_path: Path, pred_path: Path) -> EmidecPatientMetrics3D:
        """Calcula métricas 3D EMIDEC para um único paciente."""
        gt_nii = nib.load(str(gt_path))
        pred_nii = nib.load(str(pred_path))
        gt = np.rint(np.squeeze(gt_nii.get_fdata())).astype(np.int16)
        pred = np.rint(np.squeeze(pred_nii.get_fdata())).astype(np.int16)
        if gt.shape != pred.shape:
            raise ValueError(f"Shapes divergentes em {patient_id}: GT={gt.shape} vs Pred={pred.shape}")

        zooms_raw = gt_nii.header.get_zooms()[:3]
        spacing_mm = (float(zooms_raw[0]), float(zooms_raw[1]), float(zooms_raw[2]))
        voxel_vol_ml = (spacing_mm[0] * spacing_mm[1] * spacing_mm[2]) / 1000.0

        gt_lv, pr_lv = (gt == 1), (pred == 1)
        gt_myo_h, pr_myo_h = (gt == 2), (pred == 2)
        gt_mi, pr_mi = (gt == 3), (pred == 3)
        gt_mvo, pr_mvo = (gt == 4), (pred == 4)
        gt_pat, pr_pat = (gt_mi | gt_mvo), (pr_mi | pr_mvo)
        gt_myo_tot, pr_myo_tot = (gt_myo_h | gt_pat), (pr_myo_h | pr_pat)

        has_mi = bool(np.any(gt_mi))
        has_mvo = bool(np.any(gt_mvo))
        is_pat = bool(np.any(gt_pat))

        dice_lv = BinarySurfaceMetrics.compute_dice(gt_lv, pr_lv)
        dice_myo_tot = BinarySurfaceMetrics.compute_dice(gt_myo_tot, pr_myo_tot)
        dice_myo_h = BinarySurfaceMetrics.compute_dice(gt_myo_h, pr_myo_h)
        dice_mi = BinarySurfaceMetrics.compute_dice(gt_mi, pr_mi)
        dice_mvo = BinarySurfaceMetrics.compute_dice(gt_mvo, pr_mvo)
        dice_pat = BinarySurfaceMetrics.compute_dice(gt_pat, pr_pat)

        board_mi = BinarySurfaceMetrics.compute_board_dice(gt_mi, pr_mi)
        board_mvo = BinarySurfaceMetrics.compute_board_dice(gt_mvo, pr_mvo)
        board_pat = BinarySurfaceMetrics.compute_board_dice(gt_pat, pr_pat)

        hd95_myo, _, asd_myo = BinarySurfaceMetrics.compute_surface_distances_mm(gt_myo_tot, pr_myo_tot, spacing_mm)
        hd95_mi, _, asd_mi = BinarySurfaceMetrics.compute_surface_distances_mm(gt_mi, pr_mi, spacing_mm)
        hd95_pat, _, asd_pat = BinarySurfaceMetrics.compute_surface_distances_mm(gt_pat, pr_pat, spacing_mm)

        gt_myo_ml = float(np.count_nonzero(gt_myo_tot)) * voxel_vol_ml
        pr_myo_ml = float(np.count_nonzero(pr_myo_tot)) * voxel_vol_ml
        avd_myo_ml = abs(pr_myo_ml - gt_myo_ml)

        gt_mi_ml = float(np.count_nonzero(gt_mi)) * voxel_vol_ml
        pr_mi_vx = int(np.count_nonzero(pr_mi))
        pr_mi_ml = float(pr_mi_vx) * voxel_vol_ml
        avd_mi_ml = abs(pr_mi_ml - gt_mi_ml)
        avdr_mi_pct = (avd_mi_ml / gt_myo_ml * 100.0) if gt_myo_ml > 0 else float("nan")

        gt_mvo_ml = float(np.count_nonzero(gt_mvo)) * voxel_vol_ml
        pr_mvo_vx = int(np.count_nonzero(pr_mvo))
        pr_mvo_ml = float(pr_mvo_vx) * voxel_vol_ml
        avd_mvo_ml = abs(pr_mvo_ml - gt_mvo_ml)
        avdr_mvo_pct = (avd_mvo_ml / gt_myo_ml * 100.0) if gt_myo_ml > 0 else float("nan")

        gt_pat_ml = float(np.count_nonzero(gt_pat)) * voxel_vol_ml
        pr_pat_vx = int(np.count_nonzero(pr_pat))
        pr_pat_ml = float(pr_pat_vx) * voxel_vol_ml
        avd_pat_ml = abs(pr_pat_ml - gt_pat_ml)
        avdr_pat_pct = (avd_pat_ml / gt_myo_ml * 100.0) if gt_myo_ml > 0 else float("nan")
        pat_rae = (avd_pat_ml / gt_pat_ml) if gt_pat_ml > 0 else float("nan")

        fp_mi_vx = 0 if is_pat else pr_mi_vx
        fp_mvo_vx = 0 if is_pat else pr_mvo_vx
        fp_pat_vx = 0 if is_pat else pr_pat_vx
        fp_pat_ml = 0.0 if is_pat else pr_pat_ml

        return EmidecPatientMetrics3D(
            patient_id=patient_id,
            is_pathological=is_pat,
            has_mi=has_mi,
            has_mvo=has_mvo,
            dice_lv=dice_lv,
            dice_myo_total=dice_myo_tot,
            dice_myo_healthy=dice_myo_h,
            dice_mi=dice_mi,
            dice_mvo=dice_mvo,
            dice_pathology_combined=dice_pat,
            board_dice_mi=board_mi,
            board_dice_mvo=board_mvo,
            board_dice_pathology=board_pat,
            hd95_myo_total_mm=hd95_myo,
            hd95_mi_mm=hd95_mi,
            hd95_pathology_mm=hd95_pat,
            asd_myo_total_mm=asd_myo,
            asd_mi_mm=asd_mi,
            asd_pathology_mm=asd_pat,
            gt_myo_volume_ml=gt_myo_ml,
            pred_myo_volume_ml=pr_myo_ml,
            avd_myo_ml=avd_myo_ml,
            gt_mi_volume_ml=gt_mi_ml,
            pred_mi_volume_ml=pr_mi_ml,
            avd_mi_ml=avd_mi_ml,
            avdr_mi_pct=avdr_mi_pct,
            gt_mvo_volume_ml=gt_mvo_ml,
            pred_mvo_volume_ml=pr_mvo_ml,
            avd_mvo_ml=avd_mvo_ml,
            avdr_mvo_pct=avdr_mvo_pct,
            gt_pathology_volume_ml=gt_pat_ml,
            pred_pathology_volume_ml=pr_pat_ml,
            avd_pathology_ml=avd_pat_ml,
            avdr_pathology_pct=avdr_pat_pct,
            pathology_mass_rae=pat_rae,
            healthy_fp_mi_voxels=fp_mi_vx,
            healthy_fp_mvo_voxels=fp_mvo_vx,
            healthy_fp_pathology_voxels=fp_pat_vx,
            healthy_fp_pathology_ml=fp_pat_ml,
        )

    @staticmethod
    def _summarize(values: Sequence[float]) -> Dict[str, Optional[float]]:
        valid = [v for v in values if not math.isnan(v)]
        if not valid:
            return {"n": 0, "mean": None, "std": None, "median": None, "min": None, "max": None}
        arr = np.asarray(valid, dtype=np.float64)
        return {
            "n": int(arr.size),
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 4),
            "median": round(float(np.median(arr)), 4),
            "min": round(float(np.min(arr)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    @staticmethod
    def _safe_pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
        a = np.asarray(xs, dtype=np.float64)
        b = np.asarray(ys, dtype=np.float64)
        if a.size < 2 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return None
        r_val, _ = pearsonr(a, b)
        return None if math.isnan(float(r_val)) else round(float(r_val), 4)

    @staticmethod
    def _export_csv(results: Sequence[EmidecPatientMetrics3D], csv_path: Path) -> None:
        fieldnames = list(asdict(results[0]).keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in results:
                raw = asdict(row)
                formatted = {
                    k: ("" if isinstance(v, float) and math.isnan(v) else (f"{v:.6f}" if isinstance(v, float) else v))
                    for k, v in raw.items()
                }
                writer.writerow(formatted)

    def _export_boxplot(self, results: Sequence[EmidecPatientMetrics3D], plot_path: Path) -> None:
        series_spec = [
            ("VE", [r.dice_lv for r in results if not math.isnan(r.dice_lv)]),
            ("Mio Total", [r.dice_myo_total for r in results if not math.isnan(r.dice_myo_total)]),
            ("Mio Saudável", [r.dice_myo_healthy for r in results if not math.isnan(r.dice_myo_healthy)]),
            ("Infarto MI\n(GT+)", [r.dice_mi for r in results if not math.isnan(r.dice_mi)]),
            ("MVO\n(GT+)", [r.dice_mvo for r in results if not math.isnan(r.dice_mvo)]),
            ("MI+MVO\n(GT+)", [r.dice_pathology_combined for r in results if not math.isnan(r.dice_pathology_combined)]),
        ]
        labels = [name for name, vals in series_spec if vals]
        data = [vals for _, vals in series_spec if vals]
        if not data:
            return
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.5)
        for idx, vals in enumerate(data, start=1):
            ax.scatter([idx] * len(vals), vals, color="#1f2937", s=24, zorder=3, alpha=0.85)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Coeficiente Dice 3D")
        ax.set_title(f"Avaliação 3D EMIDEC — {self.cohort_name} (N={len(results)})")
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        fig.tight_layout()
        fig.savefig(str(plot_path), dpi=150)
        plt.close(fig)

    def run(self) -> Dict[str, object]:
        """Executa avaliação EMIDEC completa e exporta CSV, resumo JSON e boxplot."""
        gt_map = self._index_nifti_files(self.gt_dir)
        pred_map = self._index_nifti_files(self.pred_dir)
        common_ids = sorted(set(gt_map).intersection(pred_map))
        if not common_ids:
            raise FileNotFoundError(f"Nenhum caso em comum entre GT ({self.gt_dir}) e Pred ({self.pred_dir}).")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        results = [self.evaluate_patient(cid, gt_map[cid], pred_map[cid]) for cid in common_ids]
        self._export_csv(results, self.output_dir / "metrics_per_patient.csv")

        metric_keys = [
            "dice_lv",
            "dice_myo_total",
            "dice_myo_healthy",
            "dice_mi",
            "dice_mvo",
            "dice_pathology_combined",
            "board_dice_mi",
            "board_dice_mvo",
            "board_dice_pathology",
            "hd95_myo_total_mm",
            "hd95_mi_mm",
            "hd95_pathology_mm",
            "asd_myo_total_mm",
            "asd_mi_mm",
            "asd_pathology_mm",
            "avd_myo_ml",
            "avd_mi_ml",
            "avdr_mi_pct",
            "avd_mvo_ml",
            "avdr_mvo_pct",
            "avd_pathology_ml",
            "avdr_pathology_pct",
            "pathology_mass_rae",
        ]

        healthy_rows = [r for r in results if not r.is_pathological]
        healthy_with_fp = sum(1 for r in healthy_rows if r.healthy_fp_pathology_voxels > 0)
        healthy_fp_rate_pct = (
            round(100.0 * healthy_with_fp / len(healthy_rows), 2) if healthy_rows else None
        )

        mi_vpcc = self._safe_pearson(
            [r.gt_mi_volume_ml * MYOCARDIAL_DENSITY_G_PER_ML for r in results],
            [r.pred_mi_volume_ml * MYOCARDIAL_DENSITY_G_PER_ML for r in results],
        )
        pat_vpcc = self._safe_pearson(
            [r.gt_pathology_volume_ml * MYOCARDIAL_DENSITY_G_PER_ML for r in results],
            [r.pred_pathology_volume_ml * MYOCARDIAL_DENSITY_G_PER_ML for r in results],
        )

        summary: Dict[str, object] = {
            "cohort": self.cohort_name,
            "num_patients": len(results),
            "num_pathological": sum(1 for r in results if r.is_pathological),
            "num_with_mi": sum(1 for r in results if r.has_mi),
            "num_with_mvo": sum(1 for r in results if r.has_mvo),
            "num_normal": len(healthy_rows),
            "emidec_aggregates": {
                "mi_mass_vpcc": mi_vpcc,
                "pathology_mass_vpcc": pat_vpcc,
                "healthy_cases_with_fp": healthy_with_fp,
                "healthy_fp_rate_pct": healthy_fp_rate_pct,
                "healthy_fp_mean_ml": (
                    round(float(np.mean([r.healthy_fp_pathology_ml for r in healthy_rows])), 4)
                    if healthy_rows
                    else None
                ),
                "healthy_fp_max_ml": (
                    round(float(np.max([r.healthy_fp_pathology_ml for r in healthy_rows])), 4)
                    if healthy_rows
                    else None
                ),
            },
            "metrics": {key: self._summarize([float(getattr(r, key)) for r in results]) for key in metric_keys},
            "healthy_false_positives": [
                {
                    "patient_id": r.patient_id,
                    "fp_mi_voxels": r.healthy_fp_mi_voxels,
                    "fp_mvo_voxels": r.healthy_fp_mvo_voxels,
                    "fp_pathology_voxels": r.healthy_fp_pathology_voxels,
                    "fp_pathology_ml": round(r.healthy_fp_pathology_ml, 4),
                }
                for r in healthy_rows
            ],
        }
        (self.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self._export_boxplot(results, self.output_dir / "dice_boxplot.png")
        LOGGER.info("Avaliação EMIDEC (%s) concluída para %d casos em %s", self.cohort_name, len(results), self.output_dir)
        return summary


class EmidecPanelVisualizer:
    """Gera painéis qualitativos `LGE | GT | Predição` específicos para EMIDEC (MI + MVO)."""

    def __init__(
        self,
        image_dir: Path,
        gt_dir: Path,
        pred_dir: Path,
        output_dir: Path,
        model_label: str = "CardioMix 2D",
    ) -> None:
        self.image_dir = image_dir
        self.gt_dir = gt_dir
        self.pred_dir = pred_dir
        self.output_dir = output_dir
        self.model_label = model_label

    @staticmethod
    def _strip_id(filename: str) -> str:
        stem = NiftiVolumeIO.strip_suffix(filename)
        return stem[:-5] if stem.endswith("_0000") else stem

    @staticmethod
    def _normalize_slice(slc: np.ndarray) -> np.ndarray:
        p1, p99 = np.percentile(slc, (1.0, 99.0))
        return np.clip((slc - p1) / (p99 - p1 + 1e-6), 0.0, 1.0)

    @staticmethod
    def _build_overlay(mask_2d: np.ndarray) -> np.ndarray:
        rgba = np.zeros((*mask_2d.shape, 4), dtype=np.float32)
        for cls_id, color in EMIDEC_PALETTE_RGBA.items():
            rgba[mask_2d == cls_id] = color
        return rgba

    @staticmethod
    def _select_slice(gt_vol: np.ndarray) -> int:
        pat_counts = [int(np.count_nonzero((gt_vol[:, :, z] == 3) | (gt_vol[:, :, z] == 4))) for z in range(gt_vol.shape[2])]
        if max(pat_counts) > 0:
            return int(np.argmax(pat_counts))
        myo_counts = [int(np.count_nonzero(gt_vol[:, :, z] == 2)) for z in range(gt_vol.shape[2])]
        if max(myo_counts) > 0:
            return int(np.argmax(myo_counts))
        return gt_vol.shape[2] // 2

    def render_overview(self, max_cases: int = 8) -> Optional[Path]:
        """Renderiza painel comparativo com até `max_cases` pacientes (priorizando casos com lesão)."""
        img_map = {self._strip_id(p.name): p for p in sorted(self.image_dir.iterdir()) if NiftiVolumeIO.is_nifti_file(p)}
        gt_map = {self._strip_id(p.name): p for p in sorted(self.gt_dir.iterdir()) if NiftiVolumeIO.is_nifti_file(p)}
        pr_map = {self._strip_id(p.name): p for p in sorted(self.pred_dir.iterdir()) if NiftiVolumeIO.is_nifti_file(p)}
        common_ids = sorted(set(img_map) & set(gt_map) & set(pr_map))
        if not common_ids:
            return None

        self.output_dir.mkdir(parents=True, exist_ok=True)
        selected = common_ids[:max_cases]
        fig, axes = plt.subplots(len(selected), 3, figsize=(10.5, 3.1 * len(selected)))
        if len(selected) == 1:
            axes = np.expand_dims(axes, axis=0)

        for row_idx, pid in enumerate(selected):
            img, _ = NiftiVolumeIO.load_volume(img_map[pid], is_mask=False)
            gt, _ = NiftiVolumeIO.load_volume(gt_map[pid], is_mask=True)
            pr, _ = NiftiVolumeIO.load_volume(pr_map[pid], is_mask=True)
            z = self._select_slice(gt)
            slc_img = self._normalize_slice(img[:, :, z])

            titles = [f"{pid} (z={z})", "Ground Truth", self.model_label]
            overlays = [None, self._build_overlay(gt[:, :, z]), self._build_overlay(pr[:, :, z])]
            for col_idx in range(3):
                ax = axes[row_idx, col_idx]
                ax.imshow(slc_img, cmap="gray")
                if overlays[col_idx] is not None:
                    ax.imshow(overlays[col_idx])
                ax.set_title(titles[col_idx], fontsize=9)
                ax.axis("off")

        patches = [mpatches.Patch(color=EMIDEC_PALETTE_RGBA[k][:3], label=EMIDEC_LABELS_PT[k]) for k in EMIDEC_PALETTE_RGBA]
        fig.legend(handles=patches, loc="lower center", ncol=len(patches), frameon=False, fontsize=9)
        fig.tight_layout(rect=[0.0, 0.03, 1.0, 1.0])
        out_path = self.output_dir / "overview_panel.png"
        fig.savefig(str(out_path), dpi=140)
        plt.close(fig)
        LOGGER.info("Painel visual EMIDEC salvo em %s", out_path)
        return out_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Define argumentos CLI em inglês."""
    parser = argparse.ArgumentParser(description="Avalia predições 3D no benchmark EMIDEC (MI + MVO).")
    parser.add_argument("--gt-dir", type=Path, required=True, help="Diretório com máscaras GT EMIDEC.")
    parser.add_argument("--pred-dir", type=Path, required=True, help="Diretório com máscaras preditas EMIDEC.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Diretório de saída.")
    parser.add_argument("--cohort-name", type=str, default="EMIDEC Test", help="Nome da coorte.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ponto de entrada CLI da avaliação EMIDEC."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    args = build_arg_parser().parse_args(argv)
    evaluator = EmidecMetrics3DEvaluator(
        gt_dir=args.gt_dir.resolve(),
        pred_dir=args.pred_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        cohort_name=args.cohort_name,
    )
    summary = evaluator.run()
    LOGGER.info("Resumo EMIDEC:\n%s", json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
