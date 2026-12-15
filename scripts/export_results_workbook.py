"""Gerador automatizado da planilha consolidada de resultados (`resultados_consolidados.xlsx`).

Lê automaticamente todos os artefatos `summary.json` e `metrics_per_patient.csv`
arquivados em `experiments/` e produz uma pasta de trabalho Excel multi-abas
pronta para análise local e importação direta no Google Sheets.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExperimentRegistryEntry:
    """Metadados de um experimento arquivado para consolidação tabular."""

    exp_id: str
    name: str
    architecture: str
    protocol: str
    cohort: str
    gpu_time: str
    status: str
    branch: str
    summary_relpath: Optional[str] = None
    per_patient_relpath: Optional[str] = None
    manual_metrics: Optional[Dict[str, Any]] = None


class ResultsWorkbookBuilder:
    """Constrói e estiliza a planilha mestre de resultados do projeto."""

    HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    SUBHEADER_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    BEST_FILL = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    WARN_FILL = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    ZEBRA_FILL = PatternFill(start_color="F9FAFC", end_color="F9FAFC", fill_type="solid")
    HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    BODY_FONT = Font(name="Calibri", size=10, color="1F2937")
    BOLD_FONT = Font(name="Calibri", size=10, bold=True, color="1F2937")
    THIN_BORDER = Border(
        left=Side(style="thin", color="D1D5DB"),
        right=Side(style="thin", color="D1D5DB"),
        top=Side(style="thin", color="D1D5DB"),
        bottom=Side(style="thin", color="D1D5DB"),
    )

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.experiments_dir = repo_root / "experiments"

    @staticmethod
    def build_registry() -> List[ExperimentRegistryEntry]:
        """Retorna o catálogo ordenado de todos os experimentos (Exp 02 -> Exp 08+)."""
        return [
            # --- CMR-MULTI LGE SAX (Teste Inédito N=7, SEED=42) ---
            ExperimentRegistryEntry(
                exp_id="Exp 02A",
                name="UKBB Inicial (Legado)",
                architecture="FCN TF1 (4c, sem escala, flip=True)",
                protocol="Fine-tuning CMR-MULTI (4000 iter)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="Legado",
                status="Concluído (v0.2)",
                branch="v0.2-cmr-multi-benchmark",
                manual_metrics={"dice_lv": 0.6227, "dice_myo_total": 0.4773, "dice_rv": 0.3835},
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 02B",
                name="UKBB Corrigido (Legado)",
                architecture="FCN TF1 (4c, 1.4mm, 192x192, flip=False)",
                protocol="Fine-tuning CMR-MULTI (4000 iter)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="Legado",
                status="Concluído (v0.2)",
                branch="v0.2-cmr-multi-benchmark",
                manual_metrics={"dice_lv": 0.8807, "dice_myo_total": 0.7741, "dice_rv": 0.7611},
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 03",
                name="U-Net ResNet34 Legado",
                architecture="SMP ResNet34 (5c, 200->224, 70 ep)",
                protocol="Treino CMR-MULTI (SEED=42)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="Legado",
                status="Concluído (v0.2)",
                branch="v0.2-cmr-multi-benchmark",
                manual_metrics={
                    "dice_lv": 0.8832,
                    "dice_myo_total": 0.7950,
                    "dice_myo_healthy": 0.7798,
                    "dice_scar": 0.5580,
                    "dice_rv": 0.7466,
                },
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 04",
                name="nnU-Net v2 2D (PlainConvUNet)",
                architecture="nnU-Net v2 2D PlainConvUNet (5c, 250 ep)",
                protocol="Dataset501 Fold 0 (SEED=42)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="~3.8h T4",
                status="Concluído",
                branch="exp/nnunet-2d-cmr-multi",
                summary_relpath="exp04_nnunet_v2_2d_cmr_multi/summary.json",
                per_patient_relpath="exp04_nnunet_v2_2d_cmr_multi/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 04A/04B (v1)",
                name="nnU-Net v2 2D ResEncM (4c / 5c)",
                architecture="nnUNetPlannerResEncM (250 ep, ~310 s/ep)",
                protocol="Dataset500/501 Fold 0 (SEED=42)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="Proj. ~21.5h (>12h)",
                status="Cancelado (ep. 113 / 106)",
                branch="exp/nnunet-2d-cmr-multi",
                manual_metrics={},
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 05A",
                name="U-Net ResNet34 (4c — Anatomia)",
                architecture="SMP ResNet34 4c (1.0mm, 256, multi-res, TTA)",
                protocol="Treino CMR-MULTI 120 ep (SEED=42)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="~8 min T4",
                status="Concluído",
                branch="exp/unet-resnet34-cmr-multi",
                summary_relpath="exp05a_unet_resnet34_4c_cmr_multi/cmr_multi_test/summary.json",
                per_patient_relpath="exp05a_unet_resnet34_4c_cmr_multi/cmr_multi_test/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 05B",
                name="U-Net ResNet34 (5c — Anatomia + Scar)",
                architecture="SMP ResNet34 5c (1.0mm, 256, multi-res, TTA)",
                protocol="Treino CMR-MULTI 120 ep (SEED=42)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="~8 min T4",
                status="Concluído",
                branch="exp/unet-resnet34-cmr-multi",
                summary_relpath="exp05b_unet_resnet34_5c_cmr_multi/cmr_multi_test/summary.json",
                per_patient_relpath="exp05b_unet_resnet34_5c_cmr_multi/cmr_multi_test/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 06",
                name="Cascata 2-Etapas (CMR + EMIDEC)",
                architecture="Exp 05A -> Especialista Scar ROI 0.75mm (135 vols)",
                protocol="CMR-MULTI (35) + EMIDEC (100), t=0.35",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="~20 min T4",
                status="Concluído",
                branch="exp/cascade-scar-cmr-emidec",
                summary_relpath="exp06_cascade_scar_cmr_emidec/cmr_multi_test/summary.json",
                per_patient_relpath="exp06_cascade_scar_cmr_emidec/cmr_multi_test/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 07B (Retenção)",
                name="U-Net ResNet34 Co-FT (HU 4x + CMR)",
                architecture="Warm-start Exp 05B, 45 ep, LR dif. 3e-5/1.5e-4",
                protocol="Retenção CMR-MULTI Test (Fold 0)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="~46 min (5-fold)",
                status="Concluído",
                branch="exp/hu-ufjf-domain-adaptation",
                summary_relpath="exp07_hu_ufjf_domain_adaptation/exp07b_co_finetune_hu_cmr/cmr_multi_retention/summary.json",
                per_patient_relpath="exp07_hu_ufjf_domain_adaptation/exp07b_co_finetune_hu_cmr/cmr_multi_retention/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 08A",
                name="xLSTM-UNet 2D (CardioMix Backbone)",
                architecture="nnU-Net v2 2D + UxLSTM Bottleneck (Dice+CE)",
                protocol="Dataset501 Fold 0 (SEED=42, 250 ep)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="~4.35h T4",
                status="Concluído",
                branch="exp/cardiomix-xlstm-nnunet",
                summary_relpath="exp08a_xlstm_unet_2d_cmr_multi/cmr_multi_test/summary.json",
                per_patient_relpath="exp08a_xlstm_unet_2d_cmr_multi/cmr_multi_test/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 08B",
                name="CardioMix 2D Completo (UxLSTM+Loss+Aug)",
                architecture="nnU-Net v2 2D UxLSTM + TopK+Boundary + MRI Aug",
                protocol="Dataset501 Fold 0 (SEED=42, 250 ep)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="~4.85h T4",
                status="Concluído",
                branch="exp/cardiomix-xlstm-nnunet",
                summary_relpath="exp08b_cardiomix_2d_cmr_multi/cmr_multi_test/summary.json",
                per_patient_relpath="exp08b_cardiomix_2d_cmr_multi/cmr_multi_test/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 08C",
                name="nnU-Net v2 3D Fullres (PlainConvUNet)",
                architecture="nnU-Net v2 3d_fullres (5c, 250 ep)",
                protocol="Dataset501 Fold 0 (SEED=42, 250 ep)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="~6.3h T4",
                status="Concluído",
                branch="exp/cardiomix-xlstm-nnunet",
                summary_relpath="exp08c_nnunet_3d_fullres_cmr_multi/cmr_multi_test/summary.json",
                per_patient_relpath="exp08c_nnunet_3d_fullres_cmr_multi/cmr_multi_test/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 08D",
                name="CardioMix 3D Fullres Completo (UxLSTM+Loss+Aug)",
                architecture="nnU-Net v2 3d_fullres UxLSTM + TopK+Boundary + MRI Aug",
                protocol="Dataset501 Fold 0 (SEED=42, 250 ep)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="~3.3h L4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp08d_cardiomix_3d_fullres/cmr_multi_test/summary.json",
                per_patient_relpath="exp08d_cardiomix_3d_fullres/cmr_multi_test/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 09",
                name="CardioMix 2D Scar-Weighted",
                architecture="UxLSTM + Weighted CE 3x + FocalTversky + TopK/Boundary + fg=0.50 + sem mirroring",
                protocol="Dataset501 Fold 0 (SEED=42, 250 ep)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="~4.9h T4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp09_cardiomix_scar_weighted_2d/cmr_multi_test/summary.json",
                per_patient_relpath="exp09_cardiomix_scar_weighted_2d/cmr_multi_test/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 09B",
                name="CardioMix 3D Fullres Scar-Weighted",
                architecture="nnU-Net v2 3d_fullres UxLSTM + Weighted CE 3x + FocalTversky + fg=0.50 + sem mirroring",
                protocol="Dataset501 Fold 0 (SEED=42, 250 ep)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="~3.4h L4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp09b_cardiomix_scar_weighted_3d/cmr_multi_test/summary.json",
                per_patient_relpath="exp09b_cardiomix_scar_weighted_3d/cmr_multi_test/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 12 (Retenção)",
                name="CardioMix 2D Scar-Weighted Co-FT (HU 4x+CMR, 5-Fold)",
                architecture="UxLSTM 2D Scar-Weighted (warm-start Exp 09, 60 ep x 5 folds, LR=1e-3)",
                protocol="Retenção CMR-MULTI (Ensemble 5-Fold, N=7)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="~2.0h A100",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp12_hu_co_finetune_cardiomix_sw_2d/cmr_multi_retention/summary.json",
                per_patient_relpath="exp12_hu_co_finetune_cardiomix_sw_2d/cmr_multi_retention/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 10A (ZS CMR)",
                name="CardioMix 2D EMIDEC-100 (Zero-Shot CMR)",
                architecture="CardioMix 2D treinado em EMIDEC (100 vols, sem VD)",
                protocol="Zero-Shot Cross-Dataset (MI|MVO -> Scar)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="~6.8h T4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp10a_emidec_all100_cardiomix_2d/cmr_multi_zeroshot/summary.json",
                per_patient_relpath="exp10a_emidec_all100_cardiomix_2d/cmr_multi_zeroshot/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 10B (ZS CMR)",
                name="CardioMix 2D EMIDEC-67Pat (Zero-Shot CMR)",
                architecture="CardioMix 2D treinado em EMIDEC (67 pat., sem VD)",
                protocol="Zero-Shot Cross-Dataset (MI|MVO -> Scar)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="~3.1h L4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp10b_emidec_patho67_cardiomix_2d/cmr_multi_zeroshot/summary.json",
                per_patient_relpath="exp10b_emidec_patho67_cardiomix_2d/cmr_multi_zeroshot/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 10C (ZS CMR)",
                name="CardioMix 3D SW EMIDEC-100 (Zero-Shot CMR)",
                architecture="CardioMix 3D Fullres Scar-Weighted EMIDEC (100 vols, sem VD)",
                protocol="Zero-Shot Cross-Dataset (MI|MVO -> Scar)",
                cohort="CMR-MULTI Test (N=7)",
                gpu_time="~4.4h L4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp10c_emidec_all100_cardiomix_3d/cmr_multi_zeroshot/summary.json",
                per_patient_relpath="exp10c_emidec_all100_cardiomix_3d/cmr_multi_zeroshot/metrics_per_patient.csv",
            ),
            # --- HU-UFJF Coorte Clínica Privada (N=10 rotulados) ---
            ExperimentRegistryEntry(
                exp_id="Exp 05A",
                name="U-Net ResNet34 4c (Zero-Shot)",
                architecture="SMP ResNet34 4c (CMR-MULTI only)",
                protocol="Zero-Shot Externo (N=10)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~8 min T4",
                status="Concluído",
                branch="exp/unet-resnet34-cmr-multi",
                summary_relpath="exp05a_unet_resnet34_4c_cmr_multi/hu_ufjf_external/summary.json",
                per_patient_relpath="exp05a_unet_resnet34_4c_cmr_multi/hu_ufjf_external/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 05B",
                name="U-Net ResNet34 5c (Zero-Shot)",
                architecture="SMP ResNet34 5c (CMR-MULTI only)",
                protocol="Zero-Shot Externo (N=10)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~8 min T4",
                status="Concluído",
                branch="exp/unet-resnet34-cmr-multi",
                summary_relpath="exp05b_unet_resnet34_5c_cmr_multi/hu_ufjf_external/summary.json",
                per_patient_relpath="exp05b_unet_resnet34_5c_cmr_multi/hu_ufjf_external/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 06",
                name="Cascata CMR+EMIDEC (Zero-Shot)",
                architecture="Exp 05A -> Scar 135 vols (CMR+EMIDEC)",
                protocol="Zero-Shot Externo (N=10)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~20 min T4",
                status="Concluído",
                branch="exp/cascade-scar-cmr-emidec",
                summary_relpath="exp06_cascade_scar_cmr_emidec/hu_ufjf_external/summary.json",
                per_patient_relpath="exp06_cascade_scar_cmr_emidec/hu_ufjf_external/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 07A",
                name="Fine-Tuning Puro HU-UFJF",
                architecture="Warm-start Exp 05B, 60 ep, LR dif.",
                protocol="CV 5-Fold OOF Estratificado (N=10)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~10.5 min T4",
                status="Concluído",
                branch="exp/hu-ufjf-domain-adaptation",
                summary_relpath="exp07_hu_ufjf_domain_adaptation/exp07a_finetune_hu_only/hu_ufjf_oof/summary.json",
                per_patient_relpath="exp07_hu_ufjf_domain_adaptation/exp07a_finetune_hu_only/hu_ufjf_oof/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 07B",
                name="Co-Fine-Tuning HU 4x + CMR",
                architecture="Warm-start Exp 05B, 45 ep, HU 4x + CMR 35",
                protocol="CV 5-Fold OOF Estratificado (N=10)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~35.4 min T4",
                status="Concluído",
                branch="exp/hu-ufjf-domain-adaptation",
                summary_relpath="exp07_hu_ufjf_domain_adaptation/exp07b_co_finetune_hu_cmr/hu_ufjf_oof/summary.json",
                per_patient_relpath="exp07_hu_ufjf_domain_adaptation/exp07b_co_finetune_hu_cmr/hu_ufjf_oof/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 08A",
                name="xLSTM-UNet 2D (Zero-Shot HU)",
                architecture="nnU-Net v2 2D + UxLSTM Bottleneck",
                protocol="Zero-Shot Externo (N=10)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~4.35h T4",
                status="Concluído",
                branch="exp/cardiomix-xlstm-nnunet",
                summary_relpath="exp08a_xlstm_unet_2d_cmr_multi/hu_ufjf_external/summary.json",
                per_patient_relpath="exp08a_xlstm_unet_2d_cmr_multi/hu_ufjf_external/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 08B",
                name="CardioMix 2D Completo (Zero-Shot HU)",
                architecture="nnU-Net v2 2D UxLSTM + TopK+Boundary + MRI Aug",
                protocol="Zero-Shot Externo (N=10)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~4.85h T4",
                status="Concluído",
                branch="exp/cardiomix-xlstm-nnunet",
                summary_relpath="exp08b_cardiomix_2d_cmr_multi/hu_ufjf_external/summary.json",
                per_patient_relpath="exp08b_cardiomix_2d_cmr_multi/hu_ufjf_external/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 08C",
                name="nnU-Net v2 3D Fullres (Zero-Shot HU)",
                architecture="nnU-Net v2 3d_fullres (5c, 250 ep)",
                protocol="Zero-Shot Externo (N=10)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~6.3h T4",
                status="Concluído",
                branch="exp/cardiomix-xlstm-nnunet",
                summary_relpath="exp08c_nnunet_3d_fullres_cmr_multi/hu_ufjf_external/summary.json",
                per_patient_relpath="exp08c_nnunet_3d_fullres_cmr_multi/hu_ufjf_external/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 08D",
                name="CardioMix 3D Fullres Completo (Zero-Shot HU)",
                architecture="nnU-Net v2 3d_fullres UxLSTM + TopK+Boundary + MRI Aug",
                protocol="Zero-Shot Externo (N=10)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~3.3h L4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp08d_cardiomix_3d_fullres/hu_ufjf_external/summary.json",
                per_patient_relpath="exp08d_cardiomix_3d_fullres/hu_ufjf_external/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 09",
                name="CardioMix 2D Scar-Weighted (Zero-Shot HU)",
                architecture="UxLSTM + Weighted CE 3x + FocalTversky + sem mirroring",
                protocol="Zero-Shot Externo (N=10)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~4.9h T4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp09_cardiomix_scar_weighted_2d/hu_ufjf_external/summary.json",
                per_patient_relpath="exp09_cardiomix_scar_weighted_2d/hu_ufjf_external/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 09B",
                name="CardioMix 3D Scar-Weighted (Zero-Shot HU)",
                architecture="3d_fullres UxLSTM + Weighted CE 3x + FocalTversky + sem mirroring",
                protocol="Zero-Shot Externo (N=10)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~3.4h L4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp09b_cardiomix_scar_weighted_3d/hu_ufjf_external/summary.json",
                per_patient_relpath="exp09b_cardiomix_scar_weighted_3d/hu_ufjf_external/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 10A",
                name="CardioMix 2D EMIDEC-100 (Zero-Shot HU)",
                architecture="CardioMix 2D treinado em EMIDEC (100 vols, sem VD)",
                protocol="Zero-Shot Externo (MI|MVO -> Scar)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~6.8h T4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp10a_emidec_all100_cardiomix_2d/hu_ufjf_zeroshot/summary.json",
                per_patient_relpath="exp10a_emidec_all100_cardiomix_2d/hu_ufjf_zeroshot/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 10B",
                name="CardioMix 2D EMIDEC-67Pat (Zero-Shot HU)",
                architecture="CardioMix 2D treinado em EMIDEC (67 pat., sem VD)",
                protocol="Zero-Shot Externo (MI|MVO -> Scar)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~3.1h L4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp10b_emidec_patho67_cardiomix_2d/hu_ufjf_zeroshot/summary.json",
                per_patient_relpath="exp10b_emidec_patho67_cardiomix_2d/hu_ufjf_zeroshot/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 10C",
                name="CardioMix 3D SW EMIDEC-100 (Zero-Shot HU)",
                architecture="CardioMix 3D Fullres Scar-Weighted EMIDEC (100 vols, sem VD)",
                protocol="Zero-Shot Externo (MI|MVO -> Scar)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~4.4h L4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp10c_emidec_all100_cardiomix_3d/hu_ufjf_zeroshot/summary.json",
                per_patient_relpath="exp10c_emidec_all100_cardiomix_3d/hu_ufjf_zeroshot/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 10D",
                name="CardioMix 2D EMIDEC-100 4c Unif. (Zero-Shot HU)",
                architecture="CardioMix 2D EMIDEC 4c (MI+MVO->3, 100 vols, sem VD)",
                protocol="Zero-Shot Externo (Lesao Unif. -> Scar)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~4.4h L4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp10d_emidec_all100_4c_cardiomix_2d/hu_ufjf_zeroshot/summary.json",
                per_patient_relpath="exp10d_emidec_all100_4c_cardiomix_2d/hu_ufjf_zeroshot/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 12",
                name="CardioMix 2D Scar-Weighted Co-FT (HU 4x + CMR)",
                architecture="UxLSTM 2D Scar-Weighted (warm-start Exp 09, 60 ep x 5 folds, LR=1e-3)",
                protocol="CV 5-Fold OOF Estrito (Dataset503, mesmos folds Exp 07)",
                cohort="HU-UFJF (N=10)",
                gpu_time="~2.0h A100",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp12_hu_co_finetune_cardiomix_sw_2d/hu_ufjf_oof/summary.json",
                per_patient_relpath="exp12_hu_co_finetune_cardiomix_sw_2d/hu_ufjf_oof/metrics_per_patient.csv",
            ),
            # --- EMIDEC Benchmark Nativo (Teste Inédito Fixo N=20: 13 Pat + 7 Norm) ---
            ExperimentRegistryEntry(
                exp_id="Exp 10A",
                name="CardioMix 2D — EMIDEC-100",
                architecture="nnU-Net v2 2D UxLSTM + TopK/Boundary + MRI Aug (250 ep)",
                protocol="Dataset502 Fold 0 (63 tr / 17 val, SEED=42)",
                cohort="EMIDEC Test (N=20)",
                gpu_time="~6.8h T4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp10a_emidec_all100_cardiomix_2d/emidec_test/summary.json",
                per_patient_relpath="exp10a_emidec_all100_cardiomix_2d/emidec_test/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 10B",
                name="CardioMix 2D — EMIDEC-67Pat",
                architecture="nnU-Net v2 2D UxLSTM + TopK/Boundary + MRI Aug (250 ep)",
                protocol="Dataset502 Fold 0 (43 tr / 11 val, sem normais)",
                cohort="EMIDEC Test (N=20)",
                gpu_time="~3.1h L4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp10b_emidec_patho67_cardiomix_2d/emidec_test/summary.json",
                per_patient_relpath="exp10b_emidec_patho67_cardiomix_2d/emidec_test/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 10C",
                name="CardioMix 3D Fullres Scar-Weighted — EMIDEC-100",
                architecture="nnU-Net v2 3d_fullres UxLSTM + Weighted CE 3x/3.5x + FocalTversky + sem mirroring",
                protocol="Dataset502 Fold 0 (63 tr / 17 val, patch 7x256x256)",
                cohort="EMIDEC Test (N=20)",
                gpu_time="~4.4h L4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp10c_emidec_all100_cardiomix_3d/emidec_test/summary.json",
                per_patient_relpath="exp10c_emidec_all100_cardiomix_3d/emidec_test/metrics_per_patient.csv",
            ),
            ExperimentRegistryEntry(
                exp_id="Exp 10D",
                name="CardioMix 2D — EMIDEC-100 (4c MI+MVO Unificado)",
                architecture="nnU-Net v2 2D UxLSTM + TopK/Boundary + MRI Aug (4c: MI+MVO->3, 250 ep)",
                protocol="Dataset502 Fold 0 (63 tr / 17 val, SEED=42, merge_pathology)",
                cohort="EMIDEC Test (N=20)",
                gpu_time="~4.4h L4",
                status="Concluído",
                branch="exp/scar-loss-and-emidec",
                summary_relpath="exp10d_emidec_all100_4c_cardiomix_2d/emidec_test/summary.json",
                per_patient_relpath="exp10d_emidec_all100_4c_cardiomix_2d/emidec_test/metrics_per_patient.csv",
            ),
        ]

    def _extract_summary_row(self, entry: ExperimentRegistryEntry) -> Dict[str, Any]:
        """Extrai linha padronizada de métricas a partir de `summary.json` ou valores manuais."""
        row: Dict[str, Any] = {
            "Experimento": entry.exp_id,
            "Modelo / Nome": entry.name,
            "Arquitetura / Configuração": entry.architecture,
            "Protocolo": entry.protocol,
            "Status": entry.status,
            "Tempo GPU": entry.gpu_time,
            "Dice VE": None,
            "Dice Mio Total": None,
            "Dice Mio Saudável": None,
            "Dice Fibrose": None,
            "Dice VD": None,
            "HD95 Mio (mm)": None,
            "ASD Mio (mm)": None,
            "Erro Vol. Fibrose (mL)": None,
            "vPCC Massa Fibrose": None,
            "RAE Massa Fibrose": None,
            "Score MICCAI 2026": None,
            "Branch": entry.branch,
        }

        if entry.summary_relpath:
            summary_path = self.experiments_dir / entry.summary_relpath
            if summary_path.is_file():
                data = json.loads(summary_path.read_text(encoding="utf-8"))
                metrics = data.get("metrics", {})
                miccai = data.get("cmr_multi_miccai2026", {})

                def _mean(key: str) -> Optional[float]:
                    val = metrics.get(key)
                    if isinstance(val, dict) and val.get("mean") is not None:
                        return round(float(val["mean"]), 4)
                    return None

                row["Status"] = "Concluído"
                row["Dice VE"] = _mean("dice_lv")
                row["Dice Mio Total"] = _mean("dice_myo_total")
                row["Dice Mio Saudável"] = _mean("dice_myo_healthy")
                row["Dice Fibrose"] = _mean("dice_scar")
                row["Dice VD"] = _mean("dice_rv")
                row["HD95 Mio (mm)"] = _mean("hd95_myo_total_mm")
                row["ASD Mio (mm)"] = _mean("asd_myo_total_mm")
                row["Erro Vol. Fibrose (mL)"] = _mean("scar_volume_abs_error_ml")

                vpcc = miccai.get("cmr_multi_scar_mass_vpcc")
                rae = miccai.get("cmr_multi_scar_mass_rae")
                score = miccai.get("cmr_multi_task2_score")
                if score is None:
                    score = miccai.get("anatomy_geometry_score")
                row["vPCC Massa Fibrose"] = round(float(vpcc), 4) if vpcc is not None else None
                row["RAE Massa Fibrose"] = round(float(rae), 4) if rae is not None else None
                row["Score MICCAI 2026"] = round(float(score), 4) if score is not None else None
                return row

        if entry.manual_metrics:
            m = entry.manual_metrics
            row["Dice VE"] = m.get("dice_lv")
            row["Dice Mio Total"] = m.get("dice_myo_total")
            row["Dice Mio Saudável"] = m.get("dice_myo_healthy")
            row["Dice Fibrose"] = m.get("dice_scar")
            row["Dice VD"] = m.get("dice_rv")

        return row

    def _collect_per_patient(self, cohort: str, registry: Sequence[ExperimentRegistryEntry]) -> pd.DataFrame:
        """Agrega métricas por paciente de todos os experimentos concluídos de uma coorte."""
        frames: List[pd.DataFrame] = []
        keep_cols = [
            "patient_id",
            "has_scar",
            "dice_lv",
            "dice_myo_total",
            "dice_myo_healthy",
            "dice_scar",
            "dice_rv",
            "hd95_myo_total_mm",
            "asd_myo_total_mm",
            "gt_scar_volume_ml",
            "pred_scar_volume_ml",
            "scar_volume_abs_error_ml",
            "scar_mass_rae",
        ]
        for entry in registry:
            if entry.cohort != cohort or not entry.per_patient_relpath:
                continue
            csv_path = self.experiments_dir / entry.per_patient_relpath
            if not csv_path.is_file():
                continue
            df = pd.read_csv(csv_path)
            present = [c for c in keep_cols if c in df.columns]
            sub = df[present].copy()
            sub.insert(0, "Modelo", entry.name)
            sub.insert(0, "Experimento", entry.exp_id)
            frames.append(sub)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    @classmethod
    def _write_styled_sheet(
        cls,
        wb: Workbook,
        title: str,
        df: pd.DataFrame,
        highlight_max_cols: Sequence[str] = (),
        highlight_min_cols: Sequence[str] = (),
    ) -> None:
        """Escreve um DataFrame em aba formatada com cabeçalho congelado, filtros e destaques."""
        ws = wb.create_sheet(title=title)
        headers = list(df.columns)
        ws.append(headers)

        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = cls.HEADER_FILL
            cell.font = cls.HEADER_FONT
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = cls.THIN_BORDER
        ws.row_dimensions[1].height = 28

        # Determina melhores valores por coluna numérica
        best_values: Dict[str, float] = {}
        for col_name in highlight_max_cols:
            if col_name in df.columns:
                series = pd.to_numeric(df[col_name], errors="coerce").dropna()
                if not series.empty:
                    best_values[col_name] = float(series.max())
        for col_name in highlight_min_cols:
            if col_name in df.columns:
                series = pd.to_numeric(df[col_name], errors="coerce").dropna()
                if not series.empty:
                    best_values[col_name] = float(series.min())

        for row_idx, (_, rec) in enumerate(df.iterrows(), start=2):
            row_values = [None if pd.isna(v) else v for v in rec.tolist()]
            ws.append(row_values)
            is_zebra = row_idx % 2 == 1
            status_val = str(rec.get("Status", ""))

            for col_idx, col_name in enumerate(headers, start=1):
                cell = ws.cell(row=row_idx, column=col_idx)
                cell.font = cls.BODY_FONT
                cell.border = cls.THIN_BORDER
                val = cell.value

                if isinstance(val, float):
                    cell.number_format = "0.0000" if abs(val) <= 2.0 else "0.00"
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                elif col_idx <= 4 or col_name == "Branch":
                    cell.alignment = Alignment(horizontal="left", vertical="center")
                else:
                    cell.alignment = Alignment(horizontal="center", vertical="center")

                if "Planejado" in status_val or "Cancelado" in status_val:
                    cell.fill = cls.WARN_FILL
                elif is_zebra:
                    cell.fill = cls.ZEBRA_FILL

                if col_name in best_values and isinstance(val, (int, float)):
                    if abs(float(val) - best_values[col_name]) < 1e-6:
                        cell.fill = cls.BEST_FILL
                        cell.font = cls.BOLD_FONT

        ws.freeze_panes = "C2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{max(len(df) + 1, 2)}"

        for col_idx, col_name in enumerate(headers, start=1):
            col_letter = get_column_letter(col_idx)
            max_len = max(
                [len(str(col_name))]
                + [len(f"{v:.4f}" if isinstance(v, float) else str(v or "")) for v in df[col_name].tolist()]
            )
            ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 42)

    def _extract_emidec_row(self, entry: ExperimentRegistryEntry) -> Dict[str, Any]:
        """Extrai linha padronizada do benchmark nativo EMIDEC (`N=20`)."""
        row: Dict[str, Any] = {
            "Experimento": entry.exp_id,
            "Modelo / Nome": entry.name,
            "Arquitetura / Configuração": entry.architecture,
            "Protocolo": entry.protocol,
            "Status": entry.status,
            "Tempo GPU": entry.gpu_time,
            "Dice VE": None,
            "Dice Mio Total": None,
            "Dice Mio Saudável": None,
            "Dice MI (N=13)": None,
            "Dice MVO (N=7)": None,
            "Dice MI+MVO (N=13)": None,
            "Board Patologia (N=20)": None,
            "HD95 Mio (mm)": None,
            "ASD Mio (mm)": None,
            "AVDR Patol. (%)": None,
            "vPCC Patol.": None,
            "RAE Patol.": None,
            "FP Normais (%)": None,
            "FP Normais Média (mL)": None,
            "Branch": entry.branch,
        }
        if not entry.summary_relpath:
            return row
        summary_path = self.experiments_dir / entry.summary_relpath
        if not summary_path.is_file():
            return row
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = data.get("metrics", {})
        agg = data.get("emidec_aggregates", {})

        def _mean(key: str) -> Optional[float]:
            val = metrics.get(key)
            if isinstance(val, dict) and val.get("mean") is not None:
                return round(float(val["mean"]), 4)
            return None

        row["Dice VE"] = _mean("dice_lv")
        row["Dice Mio Total"] = _mean("dice_myo_total")
        row["Dice Mio Saudável"] = _mean("dice_myo_healthy")
        row["Dice MI (N=13)"] = _mean("dice_mi")
        row["Dice MVO (N=7)"] = _mean("dice_mvo")
        row["Dice MI+MVO (N=13)"] = _mean("dice_pathology_combined")
        row["Board Patologia (N=20)"] = _mean("board_dice_pathology")
        row["HD95 Mio (mm)"] = _mean("hd95_myo_total_mm")
        row["ASD Mio (mm)"] = _mean("asd_myo_total_mm")
        row["AVDR Patol. (%)"] = _mean("avdr_pathology_pct")
        row["vPCC Patol."] = round(float(agg["pathology_mass_vpcc"]), 4) if agg.get("pathology_mass_vpcc") is not None else None
        row["RAE Patol."] = _mean("pathology_mass_rae")
        row["FP Normais (%)"] = round(float(agg["healthy_fp_rate_pct"]), 2) if agg.get("healthy_fp_rate_pct") is not None else None
        row["FP Normais Média (mL)"] = round(float(agg["healthy_fp_mean_ml"]), 4) if agg.get("healthy_fp_mean_ml") is not None else None
        return row

    def build_workbook(self, output_path: Path) -> Path:
        """Gera a pasta de trabalho completa em `output_path`."""
        registry = self.build_registry()
        cmr_rows = [self._extract_summary_row(e) for e in registry if e.cohort == "CMR-MULTI Test (N=7)"]
        hu_rows = [self._extract_summary_row(e) for e in registry if e.cohort == "HU-UFJF (N=10)"]
        emidec_rows = [self._extract_emidec_row(e) for e in registry if e.cohort == "EMIDEC Test (N=20)"]

        df_cmr = pd.DataFrame(cmr_rows)
        df_hu = pd.DataFrame(hu_rows)
        df_emidec = pd.DataFrame(emidec_rows)
        df_cmr_pat = self._collect_per_patient("CMR-MULTI Test (N=7)", registry)
        df_hu_pat = self._collect_per_patient("HU-UFJF (N=10)", registry)

        df_ref = pd.DataFrame(
            [
                {
                    "Referência": "CardioMix — Baseline (Tabela 1)",
                    "Conjunto": "CMR-MULTI Val (Multi-Vista)",
                    "Overall": 0.5690,
                    "Task 1 (Cine)": 0.6075,
                    "Task 2 (LGE)": 0.5305,
                    "LGE DSC": 0.5695,
                    "LGE Mass PCC": 0.3208,
                    "LGE Mass RAE": 0.7913,
                    "Observação": "Baseline reportado pelos autores (Qayyum et al., MICCAI 2026).",
                },
                {
                    "Referência": "CardioMix — xLSTM-UNet (Tabela 1)",
                    "Conjunto": "CMR-MULTI Val (Multi-Vista)",
                    "Overall": 0.8353,
                    "Task 1 (Cine)": 0.6820,
                    "Task 2 (LGE)": 0.9886,
                    "LGE DSC": 0.9869,
                    "LGE Mass PCC": 0.9999,
                    "LGE Mass RAE": 0.0152,
                    "Observação": "Atenção: LGE DSC/PCC provavelmente inclui miocárdio/fundo ou saturação de val.",
                },
                {
                    "Referência": "CardioMix — Loss + Aug (Tabela 1)",
                    "Conjunto": "CMR-MULTI Val (Multi-Vista)",
                    "Overall": 0.8782,
                    "Task 1 (Cine)": 0.7671,
                    "Task 2 (LGE)": 0.9893,
                    "LGE DSC": 0.9862,
                    "LGE Mass PCC": 0.99999,
                    "LGE Mass RAE": 0.0073,
                    "Observação": "2º lugar geral. Números LGE idênticos em 6 casas vs. Aug-only; replicar sob SEED=42.",
                },
            ]
        )

        wb = Workbook()
        wb.remove(wb.active)

        max_cols = ("Dice VE", "Dice Mio Total", "Dice Mio Saudável", "Dice Fibrose", "Dice VD", "vPCC Massa Fibrose", "Score MICCAI 2026")
        min_cols = ("HD95 Mio (mm)", "ASD Mio (mm)", "Erro Vol. Fibrose (mL)", "RAE Massa Fibrose")

        self._write_styled_sheet(wb, "01_CMR_MULTI_Resumo", df_cmr, max_cols, min_cols)
        self._write_styled_sheet(wb, "02_HU_UFJF_Resumo", df_hu, max_cols, min_cols)
        if not df_cmr_pat.empty:
            self._write_styled_sheet(
                wb,
                "03_CMR_Por_Paciente",
                df_cmr_pat,
                highlight_max_cols=("dice_lv", "dice_myo_total", "dice_scar", "dice_rv"),
                highlight_min_cols=("hd95_myo_total_mm", "asd_myo_total_mm", "scar_volume_abs_error_ml"),
            )
        if not df_hu_pat.empty:
            self._write_styled_sheet(
                wb,
                "04_HU_Por_Paciente",
                df_hu_pat,
                highlight_max_cols=("dice_lv", "dice_myo_total", "dice_scar", "dice_rv"),
                highlight_min_cols=("hd95_myo_total_mm", "asd_myo_total_mm", "scar_volume_abs_error_ml"),
            )
        self._write_styled_sheet(wb, "05_Ref_CardioMix_MICCAI26", df_ref)
        if not df_emidec.empty:
            self._write_styled_sheet(
                wb,
                "06_EMIDEC_Benchmark",
                df_emidec,
                highlight_max_cols=(
                    "Dice VE",
                    "Dice Mio Total",
                    "Dice Mio Saudável",
                    "Dice MI (N=13)",
                    "Dice MVO (N=7)",
                    "Dice MI+MVO (N=13)",
                    "Board Patologia (N=20)",
                    "vPCC Patol.",
                ),
                highlight_min_cols=(
                    "HD95 Mio (mm)",
                    "ASD Mio (mm)",
                    "AVDR Patol. (%)",
                    "RAE Patol.",
                    "FP Normais (%)",
                    "FP Normais Média (mL)",
                ),
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(str(output_path))
        LOGGER.info("Planilha consolidada gerada com sucesso em %s", output_path)
        return output_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ponto de entrada CLI do exportador de resultados para Excel / Google Sheets."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    parser = argparse.ArgumentParser(description="Gera planilha Excel consolidada de todos os experimentos.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/resultados_consolidados.xlsx"),
        help="Caminho de saída da planilha `.xlsx`.",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    out_path = args.output if args.output.is_absolute() else (repo_root / args.output)
    ResultsWorkbookBuilder(repo_root=repo_root).build_workbook(out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
