"""Trainers customizados da nnU-Net v2 para CardioMix (Exp 08) e Loss Ponderada de Fibrose (Exp 09).

Registra dinamicamente cada trainer em seu próprio arquivo `.py` dentro de
`nnunetv2/training/nnUNetTrainer/variants/cardiomix/` (com nome de módulo idêntico
ao nome da classe), garantindo descoberta nativa em qualquer versão da `nnU-Net v2`:
  - `nnUNetTrainerUxLSTMBot_250epochs`: Exp 08A (xLSTM-UNet puro, Dice + CE, 250 ep).
  - `nnUNetTrainerCardioMixBot_250epochs`: Exp 08B / Exp 10 (CardioMix completo:
    UxLSTM + Perda Híbrida `Dice + CE + 0.5 TopK + 0.3 Boundary` + MRI Physics Aug).
  - `nnUNetTrainerCardioMixScarWeighted_250epochs`: Exp 09 (CardioMix 2D com perda
    ponderada para fibrose: Weighted CE + Dice + 0.5 FocalTversky pró-recall +
    0.5 TopK ponderada + 0.3 Boundary ponderada + 50% foreground oversampling +
    mirroring desativado para preservar quiralidade VE/VD).
  - Variantes `*_5epochs`: smoke tests rápidos.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple, Union

from torch import nn

LOGGER = logging.getLogger(__name__)


def build_uxlstm_bot_from_nnunet(*args, **kwargs) -> nn.Module:
    """Constrói a arquitetura base via `get_network_from_plans` e injeta o bottleneck UxLSTM.

    Aceita tanto a assinatura explícita de 6 argumentos (`architecture_class_name`,
    `arch_init_kwargs`, `arch_init_kwargs_req_import`, `num_input_channels`,
    `num_output_channels`, `enable_deep_supervision`) quanto assinaturas legadas
    baseadas em `plans_manager`/`configuration_manager`.
    """
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from src.nnunet_extensions.vision_lstm_bottleneck import UXlstmBotUNetWrapper

    if args and isinstance(args[0], str):
        architecture_class_name = args[0]
        arch_init_kwargs = args[1]
        arch_init_kwargs_req_import = args[2]
        num_input_channels = args[3]
        num_output_channels = args[4]
        enable_deep_supervision = args[5] if len(args) > 5 else kwargs.get("enable_deep_supervision", True)
    elif "architecture_class_name" in kwargs:
        architecture_class_name = kwargs["architecture_class_name"]
        arch_init_kwargs = kwargs["arch_init_kwargs"]
        arch_init_kwargs_req_import = kwargs["arch_init_kwargs_req_import"]
        num_input_channels = kwargs["num_input_channels"]
        num_output_channels = kwargs["num_output_channels"]
        enable_deep_supervision = kwargs.get("enable_deep_supervision", True)
    else:
        # Fallback caso chamado com (plans_manager, configuration_manager, in_ch, out_ch, ds)
        cfg_mgr = args[1] if len(args) > 1 else kwargs["configuration_manager"]
        architecture_class_name = cfg_mgr.network_arch_class_name
        arch_init_kwargs = cfg_mgr.network_arch_init_kwargs
        arch_init_kwargs_req_import = cfg_mgr.network_arch_init_kwargs_req_import
        num_input_channels = args[2] if len(args) > 2 else kwargs["num_input_channels"]
        num_output_channels = args[3] if len(args) > 3 else kwargs["num_output_channels"]
        enable_deep_supervision = args[4] if len(args) > 4 else kwargs.get("enable_deep_supervision", True)

    base_net = get_network_from_plans(
        architecture_class_name,
        arch_init_kwargs,
        arch_init_kwargs_req_import,
        num_input_channels,
        num_output_channels,
        allow_init=True,
        deep_supervision=enable_deep_supervision,
    )
    return UXlstmBotUNetWrapper(base_net, expansion=2)


class CardioMixTrainerInstaller:
    """Instala wrappers de trainers no diretório de variantes da `nnU-Net v2`."""

    BASE_MODULE_SOURCE = '''"""Base dos trainers CardioMix / UxLSTM para nnU-Net v2."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np
import torch
from torch import nn

from nnunetv2.training.loss.compound_losses import DC_and_BCE_loss, DC_and_CE_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

_REPO_ROOT = Path(r"{repo_root}")
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.nnunet_extensions.cardiomix_augmentations import CardioMixMRIAugmentor
from src.nnunet_extensions.cardiomix_losses import CardioMixDeepSupervisionLoss
from src.nnunet_extensions.trainer_installer import build_uxlstm_bot_from_nnunet


class _BaseUxLSTMBotTrainer(nnUNetTrainer):
    """Base com bottleneck bidirecional UxLSTM e assinatura exata exigida pela nnU-Net v2."""

    target_num_epochs: int = 250
    target_initial_lr: float = 1e-2

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self.num_epochs = int(self.target_num_epochs)
        self.initial_lr = float(self.target_initial_lr)

    @staticmethod
    def build_network_architecture(*args, **kwargs) -> nn.Module:
        return build_uxlstm_bot_from_nnunet(*args, **kwargs)


class _BaseCardioMixBotTrainer(_BaseUxLSTMBotTrainer):
    """Base CardioMix completa: UxLSTM + Hybrid Loss (TopK + Boundary) + MRI Physics Aug."""

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self.mri_physics_augmentor = CardioMixMRIAugmentor()

    def _build_loss(self):
        if self.label_manager.has_regions:
            base_loss = DC_and_BCE_loss(
                {{}},
                {{
                    "batch_dice": self.configuration_manager.batch_dice,
                    "do_bg": True,
                    "smooth": 1e-5,
                    "ddp": self.is_ddp,
                }},
                use_ignore_label=self.label_manager.ignore_label is not None,
                dice_class=MemoryEfficientSoftDiceLoss,
            )
        else:
            base_loss = DC_and_CE_loss(
                {{
                    "batch_dice": self.configuration_manager.batch_dice,
                    "smooth": 1e-5,
                    "do_bg": False,
                    "ddp": self.is_ddp,
                }},
                {{}},
                weight_ce=1,
                weight_dice=1,
                ignore_label=self.label_manager.ignore_label,
                dice_class=MemoryEfficientSoftDiceLoss,
            )

        weights = None
        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            w = np.array([1.0 / (2.0 ** i) for i in range(len(deep_supervision_scales))])
            if self.is_ddp and not self._do_i_compile():
                w[-1] = 1e-6
            else:
                w[-1] = 0.0
            w = w / w.sum()
            weights = w.tolist()

        return CardioMixDeepSupervisionLoss(
            base_loss=base_loss,
            weights=weights,
            lambda_topk=0.5,
            lambda_boundary=0.3,
            topk_percent=10.0,
            ignore_label=self.label_manager.ignore_label,
        )

    def train_step(self, batch: dict) -> dict:
        self.mri_physics_augmentor.train()
        data_dev = batch["data"].to(self.device, non_blocking=True)
        augmented_batch = dict(batch)
        augmented_batch["data"] = self.mri_physics_augmentor(data_dev)
        return super().train_step(augmented_batch)


class _BaseCardioMixScarWeightedTrainer(_BaseCardioMixBotTrainer):
    """Exp 09: CardioMix com ponderação explícita de fibrose, FocalTversky e sem mirroring.

    Combina o backbone `UxLSTM` e o *augmentation* físico de RM do Exp 08B com:
      - `Weighted CE` (peso 3.0x em Fibrose/MI e 3.5x em MVO quando presente);
      - `FocalTverskyLoss` assimétrica (`alpha=0.25, beta=0.75, gamma=1.33`, pró-recall);
      - `TopK-CE` e `BoundaryLoss` com ponderação extra sobre fibrose na escala máxima;
      - `oversample_foreground_percent = 0.50` (maior exposição a fatias com lesão);
      - `mirror_axes = ()` no treino e inferência (preserva quiralidade cardíaca VE/VD).
    """

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self.oversample_foreground_percent = 0.50

    def _resolve_scar_class_weights(self) -> Tuple[List[float], List[float]]:
        """Define pesos `(ce_weights, fg_weights)` conforme o esquema de rótulos do dataset."""
        labels_dict = self.dataset_json.get("labels", {{}})
        num_classes = len(labels_dict) if labels_dict else int(self.label_manager.num_segmentation_heads)
        label_keys_lower = {{str(k).lower(): int(v) for k, v in labels_dict.items() if isinstance(v, int)}}

        ce_weights = [1.0] * num_classes
        for name, idx in label_keys_lower.items():
            if not (0 <= idx < num_classes):
                continue
            if "myo" in name:
                ce_weights[idx] = 1.2
            elif "scar" in name or "infarct" in name or name == "mi":
                ce_weights[idx] = 3.0
            elif "mvo" in name:
                ce_weights[idx] = 3.5

        fg_weights = [1.0] * max(1, num_classes - 1)
        for name, idx in label_keys_lower.items():
            fg_idx = idx - 1
            if not (0 <= fg_idx < len(fg_weights)):
                continue
            if "myo" in name:
                fg_weights[fg_idx] = 1.2
            elif "scar" in name or "infarct" in name or name == "mi" or "mvo" in name:
                fg_weights[fg_idx] = 2.5

        return ce_weights, fg_weights

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        """Desativa espelhamento no treino e inferência para respeitar anatomia VE/VD.

        A `nnU-Net v2` exige `mirror_axes = None` (nunca tupla vazia `()`), pois
        `_internal_maybe_mirror_and_predict` testa `if mirror_axes is not None:`
        antes de executar `max(mirror_axes)`.
        """
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, _ = (
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        )
        mirror_axes = None
        self.inference_allowed_mirroring_axes = None
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

    def _build_loss(self):
        ce_weights, fg_weights = self._resolve_scar_class_weights()
        ce_weight_tensor = torch.tensor(ce_weights, dtype=torch.float32, device=self.device)

        if self.label_manager.has_regions:
            base_loss = DC_and_BCE_loss(
                {{}},
                {{
                    "batch_dice": self.configuration_manager.batch_dice,
                    "do_bg": True,
                    "smooth": 1e-5,
                    "ddp": self.is_ddp,
                }},
                use_ignore_label=self.label_manager.ignore_label is not None,
                dice_class=MemoryEfficientSoftDiceLoss,
            )
        else:
            base_loss = DC_and_CE_loss(
                {{
                    "batch_dice": self.configuration_manager.batch_dice,
                    "smooth": 1e-5,
                    "do_bg": False,
                    "ddp": self.is_ddp,
                }},
                {{"weight": ce_weight_tensor}},
                weight_ce=1,
                weight_dice=1,
                ignore_label=self.label_manager.ignore_label,
                dice_class=MemoryEfficientSoftDiceLoss,
            )

        weights = None
        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            w = np.array([1.0 / (2.0 ** i) for i in range(len(deep_supervision_scales))])
            if self.is_ddp and not self._do_i_compile():
                w[-1] = 1e-6
            else:
                w[-1] = 0.0
            w = w / w.sum()
            weights = w.tolist()

        return CardioMixDeepSupervisionLoss(
            base_loss=base_loss,
            weights=weights,
            lambda_topk=0.5,
            lambda_boundary=0.3,
            lambda_focal_tversky=0.5,
            topk_percent=10.0,
            tversky_alpha=0.25,
            tversky_beta=0.75,
            tversky_gamma=1.33,
            batch_dice=self.configuration_manager.batch_dice,
            class_weights=ce_weights,
            fg_class_weights=fg_weights,
            ignore_label=self.label_manager.ignore_label,
        )
'''

    TRAINER_SPECS: Dict[str, Tuple[str, int, float]] = {
        "nnUNetTrainerUxLSTMBot_250epochs": ("_BaseUxLSTMBotTrainer", 250, 1e-2),
        "nnUNetTrainerCardioMixBot_250epochs": ("_BaseCardioMixBotTrainer", 250, 1e-2),
        "nnUNetTrainerCardioMixScarWeighted_250epochs": ("_BaseCardioMixScarWeightedTrainer", 250, 1e-2),
        "nnUNetTrainerCardioMixScarWeighted_60epochs_FT": ("_BaseCardioMixScarWeightedTrainer", 60, 1e-3),
        "nnUNetTrainerUxLSTMBot_5epochs": ("_BaseUxLSTMBotTrainer", 5, 1e-2),
        "nnUNetTrainerCardioMixBot_5epochs": ("_BaseCardioMixBotTrainer", 5, 1e-2),
        "nnUNetTrainerCardioMixScarWeighted_5epochs": ("_BaseCardioMixScarWeightedTrainer", 5, 1e-2),
    }

    @classmethod
    def install(cls, repo_root: Path) -> Path:
        """Instala os módulos de trainers dentro do pacote `nnunetv2` ativo no ambiente."""
        import nnunetv2

        nnunet_pkg_dir = Path(nnunetv2.__file__).resolve().parent
        variants_dir = nnunet_pkg_dir / "training" / "nnUNetTrainer" / "variants" / "cardiomix"
        variants_dir.mkdir(parents=True, exist_ok=True)
        (variants_dir / "__init__.py").write_text("", encoding="utf-8")

        base_file = variants_dir / "_cardiomix_base.py"
        base_file.write_text(cls.BASE_MODULE_SOURCE.format(repo_root=str(repo_root.resolve())), encoding="utf-8")

        for trainer_name, (base_cls, epochs, init_lr) in cls.TRAINER_SPECS.items():
            wrapper_src = (
                f'"""Wrapper registrável para {trainer_name}."""\n'
                f"from nnunetv2.training.nnUNetTrainer.variants.cardiomix._cardiomix_base import {base_cls}\n\n\n"
                f"class {trainer_name}({base_cls}):\n"
                f"    target_num_epochs: int = {epochs}\n"
                f"    target_initial_lr: float = {init_lr}\n"
            )
            (variants_dir / f"{trainer_name}.py").write_text(wrapper_src, encoding="utf-8")

        LOGGER.info("Trainers CardioMix/UxLSTM instalados em %s (%d classes)", variants_dir, len(cls.TRAINER_SPECS))
        return variants_dir
