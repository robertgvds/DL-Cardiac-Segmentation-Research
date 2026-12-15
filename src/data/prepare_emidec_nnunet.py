"""Conversor EMIDEC para `Dataset502_EMIDEC_LGE` da nnU-Net v2 com ablação 100 vs. 67 casos.

Responsabilidades encapsuladas (SRP):
  - `EmidecCohortMode`: seleciona entre treino com todos os 100 exames (`all_100`:
    67 patológicos + 33 normais) ou apenas os 67 patológicos (`pathological_only`).
  - `EmidecSplitGenerator`: gera de forma 100% determinística (`SEED=42`) um
    conjunto de teste inédito fixo (`N=20`: 13 patológicos + 7 normais) e 5 folds
    estratificados de treino/validação, garantindo que **Exp 10A (`all_100`) e
    Exp 10B (`pathological_only`) compartilhem exatamente o mesmo teste inédito
    (`N=20`) e exatamente os mesmos 43 patológicos de treino e 11 patológicos de
    validação no Fold 0**.
  - `EmidecNnUNetConverter`: exporta `Dataset502_EMIDEC_LGE` preservando `affine`,
    `pixdim` e os 5 rótulos nativos do EMIDEC (`0=Bg, 1=LV, 2=Myo, 3=MI_Scar, 4=MVO`),
    sem nunca misturar o rótulo `4` (MVO) com o rótulo `4` (VD) do CMR-MULTI.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np

from src.data.cardiac_dataset import EmidecCohortLoader, NiftiVolumeIO, VolumeRecord

LOGGER = logging.getLogger(__name__)


class EmidecCohortMode(str, Enum):
    """Modos de seleção do conjunto de treino para a ablação EMIDEC (Exp 10)."""

    ALL_100 = "all_100"
    PATHOLOGICAL_ONLY = "pathological_only"


@dataclass(frozen=True)
class EmidecDatasetConfig:
    """Especificação imutável do `Dataset502_EMIDEC_LGE` (5 classes nativas ou 4 classes unificadas)."""

    dataset_id: int = 502
    dataset_name: str = "Dataset502_EMIDEC_LGE"
    file_ending: str = ".nii.gz"
    seed: int = 42
    test_fraction: float = 0.20
    num_folds: int = 5
    merge_pathology: bool = False

    @property
    def labels(self) -> Dict[str, int]:
        """Mapa canônico de rótulos EMIDEC (`4` = MVO quando separado; `3` = MI+MVO quando unificado)."""
        if self.merge_pathology:
            return {
                "background": 0,
                "LV": 1,
                "Myo": 2,
                "Pathology_Scar": 3,
            }
        return {
            "background": 0,
            "LV": 1,
            "Myo": 2,
            "MI_Scar": 3,
            "MVO": 4,
        }

    @property
    def channel_names(self) -> Dict[str, str]:
        """Canal único de entrada LGE-CMR."""
        return {"0": "LGE_MRI"}


class EmidecSplitGenerator:
    """Gera split estratificado fixo (teste `N=20` + 5 folds) sem data leakage."""

    def __init__(self, seed: int = 42, test_fraction: float = 0.20, num_folds: int = 5) -> None:
        self.seed = int(seed)
        self.test_fraction = float(test_fraction)
        self.num_folds = int(num_folds)

    def build_splits(
        self,
        pathology_map: Dict[str, bool],
        cohort_mode: EmidecCohortMode,
        dry_run: bool = False,
    ) -> Tuple[List[str], List[str], List[Dict[str, List[str]]]]:
        """Retorna `(train_pool_ids, test_ids, nnunet_splits)` estratificados por patologia.

        A partição é calculada primeiro sobre **todos** os pacientes disponíveis com
        `seed` fixo; no modo `pathological_only`, apenas os casos normais são removidos
        do pool de treino e de cada fold, mantendo idênticos o conjunto de teste e os
        casos patológicos de treino/validação.
        """
        all_ids = sorted(pathology_map.keys())
        if dry_run:
            if len(all_ids) < 2:
                raise ValueError("Dry-run requer pelo menos 2 casos.")
            test_ids = [all_ids[-1]]
            train_pool = all_ids[:-1]
            if cohort_mode is EmidecCohortMode.PATHOLOGICAL_ONLY:
                patho_pool = [cid for cid in train_pool if pathology_map[cid]]
                train_pool = patho_pool if len(patho_pool) >= 2 else train_pool
            val_ids = [train_pool[-1]]
            tr_ids = train_pool[:-1] if len(train_pool) > 1 else train_pool
            return train_pool, test_ids, [{"train": tr_ids, "val": val_ids}]

        patho_ids = sorted(cid for cid, is_pat in pathology_map.items() if is_pat)
        normal_ids = sorted(cid for cid, is_pat in pathology_map.items() if not is_pat)

        rng = np.random.default_rng(self.seed)
        patho_perm = list(rng.permutation(patho_ids))
        normal_perm = list(rng.permutation(normal_ids))

        n_test_pat = max(1, int(round(len(patho_perm) * self.test_fraction)))
        n_test_norm = max(1, int(round(len(normal_perm) * self.test_fraction))) if normal_perm else 0

        test_pat = sorted(patho_perm[:n_test_pat])
        test_norm = sorted(normal_perm[:n_test_norm])
        test_ids = sorted(test_pat + test_norm)

        pool_pat = patho_perm[n_test_pat:]
        pool_norm = normal_perm[n_test_norm:]

        # Distribui patológicos e normais em K folds estratificados antes de qualquer filtro
        pat_buckets: List[List[str]] = [[] for _ in range(self.num_folds)]
        for idx, cid in enumerate(pool_pat):
            pat_buckets[idx % self.num_folds].append(cid)

        norm_buckets: List[List[str]] = [[] for _ in range(self.num_folds)]
        for idx, cid in enumerate(pool_norm):
            norm_buckets[idx % self.num_folds].append(cid)

        if cohort_mode is EmidecCohortMode.ALL_100:
            train_pool_ids = sorted(pool_pat + pool_norm)
            fold_buckets = [sorted(pat_buckets[i] + norm_buckets[i]) for i in range(self.num_folds)]
        else:
            train_pool_ids = sorted(pool_pat)
            fold_buckets = [sorted(pat_buckets[i]) for i in range(self.num_folds)]

        nnunet_splits: List[Dict[str, List[str]]] = []
        pool_set = set(train_pool_ids)
        for fold_idx in range(self.num_folds):
            val_ids = fold_buckets[fold_idx]
            val_set = set(val_ids)
            tr_ids = sorted(pool_set - val_set)
            nnunet_splits.append({"train": tr_ids, "val": val_ids})

        return train_pool_ids, test_ids, nnunet_splits


class EmidecNnUNetConverter:
    """Converte `emidec-lge-sax` para `nnUNet_raw/Dataset502_EMIDEC_LGE`."""

    def __init__(
        self,
        input_dir: Path,
        nnunet_raw_dir: Path,
        cohort_mode: EmidecCohortMode = EmidecCohortMode.ALL_100,
        config: Optional[EmidecDatasetConfig] = None,
    ) -> None:
        self.input_dir = input_dir
        self.nnunet_raw_dir = nnunet_raw_dir
        self.cohort_mode = cohort_mode
        self.config = config or EmidecDatasetConfig()
        self.dataset_dir = self.nnunet_raw_dir / self.config.dataset_name

    @staticmethod
    def _validate_emidec_mask(raw_mask: np.ndarray, patient_id: str) -> np.ndarray:
        """Valida rótulos nativos EMIDEC (`0..4`: Fundo, VE, Mio, Infarto, MVO)."""
        mask = np.rint(raw_mask).astype(np.int16)
        unique_vals = set(int(v) for v in np.unique(mask))
        if not unique_vals.issubset({0, 1, 2, 3, 4}):
            raise ValueError(f"Rótulos inválidos no caso EMIDEC {patient_id}: {sorted(unique_vals)}")
        return mask

    @staticmethod
    def _harmonize_affine_with_zooms(nii: nib.Nifti1Image) -> Tuple[np.ndarray, Tuple[float, float, float]]:
        """Alinha normas das colunas da matriz `affine` aos `zooms` reais do cabeçalho EMIDEC.

        Vários volumes brutos do EMIDEC armazenam `affine = I_4` (norma `1.0 mm`) enquanto
        o espaçamento real (`~1.4 x 1.4 x 10.0 mm`) reside apenas em `header.get_zooms()`.
        Ao reescalar as colunas direcionais de `affine` para os `zooms` reais, `qform`,
        `sform` e `pixdim` ficam 100% consistentes entre imagem e máscara no `SimpleITKIO`.
        """
        zooms = tuple(float(z) for z in nii.header.get_zooms()[:3])
        clean_affine = np.array(nii.affine, dtype=np.float64, copy=True)
        for axis in range(3):
            col = clean_affine[:3, axis]
            norm = float(np.linalg.norm(col))
            target_zoom = zooms[axis] if zooms[axis] > 1e-6 else 1.0
            if norm > 1e-8:
                clean_affine[:3, axis] = col * (target_zoom / norm)
            else:
                clean_affine[:3, axis] = 0.0
                clean_affine[axis, axis] = target_zoom
        return clean_affine, zooms

    @classmethod
    def _save_clean_image(cls, src_path: Path, dst_path: Path) -> nib.Nifti1Image:
        """Exporta volume `float32` com `affine`, `qform`, `sform` e `zooms` consistentes."""
        arr, nii = NiftiVolumeIO.load_volume(src_path, is_mask=False)
        clean_affine, zooms = cls._harmonize_affine_with_zooms(nii)
        out_nii = nib.Nifti1Image(arr.astype(np.float32), clean_affine)
        out_nii.set_data_dtype(np.float32)
        out_nii.set_qform(clean_affine, code=1)
        out_nii.set_sform(clean_affine, code=1)
        out_nii.header.set_zooms(zooms)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(out_nii, str(dst_path))
        return out_nii

    def _discover_pathology_flags(
        self,
        records: Sequence[VolumeRecord],
    ) -> Tuple[Dict[str, bool], Dict[str, bool]]:
        """Retorna mapas `(has_pathology_map, has_mvo_map)` por paciente."""
        has_pathology: Dict[str, bool] = {}
        has_mvo: Dict[str, bool] = {}
        for rec in records:
            assert rec.mask_path is not None
            mask_arr, _ = NiftiVolumeIO.load_volume(rec.mask_path, is_mask=True)
            mask = self._validate_emidec_mask(mask_arr, rec.patient_id)
            has_pathology[rec.patient_id] = bool(np.any((mask == 3) | (mask == 4)))
            has_mvo[rec.patient_id] = bool(np.any(mask == 4))
        return has_pathology, has_mvo

    def build_raw_dataset(self, dry_run: bool = False) -> Dict[str, object]:
        """Exporta `imagesTr`, `labelsTr`, `imagesTs`, `labelsTs`, `dataset.json` e manifesto."""
        loader = EmidecCohortLoader(self.input_dir)
        records = loader.discover_train_records()
        if not dry_run and len(records) != 100:
            raise ValueError(f"Esperados 100 volumes EMIDEC em train/, encontrados {len(records)}.")

        records_by_id = {rec.patient_id: rec for rec in records}
        has_pathology, has_mvo = self._discover_pathology_flags(records)

        splitter = EmidecSplitGenerator(
            seed=self.config.seed,
            test_fraction=self.config.test_fraction,
            num_folds=self.config.num_folds,
        )
        train_pool_ids, test_ids, nnunet_splits = splitter.build_splits(
            pathology_map=has_pathology,
            cohort_mode=self.cohort_mode,
            dry_run=dry_run,
        )

        images_tr = self.dataset_dir / "imagesTr"
        labels_tr = self.dataset_dir / "labelsTr"
        images_ts = self.dataset_dir / "imagesTs"
        labels_ts = self.dataset_dir / "labelsTs"
        for folder in (images_tr, labels_tr, images_ts, labels_ts):
            folder.mkdir(parents=True, exist_ok=True)

        for cid in train_pool_ids:
            rec = records_by_id[cid]
            assert rec.mask_path is not None
            img_nii = self._save_clean_image(rec.image_path, images_tr / f"{cid}_0000.nii.gz")
            raw_mask, _ = NiftiVolumeIO.load_volume(rec.mask_path, is_mask=True)
            mask = self._validate_emidec_mask(raw_mask, cid)
            if self.config.merge_pathology:
                mask = np.where(mask == 4, 3, mask).astype(np.int16)
            NiftiVolumeIO.save_mask_like(
                mask,
                img_nii.affine.copy(),
                img_nii.header["pixdim"].copy(),
                labels_tr / f"{cid}.nii.gz",
                dtype=np.uint8,
            )

        for cid in test_ids:
            rec = records_by_id[cid]
            assert rec.mask_path is not None
            img_nii = self._save_clean_image(rec.image_path, images_ts / f"{cid}_0000.nii.gz")
            raw_mask, _ = NiftiVolumeIO.load_volume(rec.mask_path, is_mask=True)
            mask = self._validate_emidec_mask(raw_mask, cid)
            NiftiVolumeIO.save_mask_like(
                mask,
                img_nii.affine.copy(),
                img_nii.header["pixdim"].copy(),
                labels_ts / f"{cid}.nii.gz",
                dtype=np.int16,
            )

        dataset_json = {
            "channel_names": self.config.channel_names,
            "labels": self.config.labels,
            "numTraining": len(train_pool_ids),
            "file_ending": self.config.file_ending,
            "overwrite_image_reader_writer": "SimpleITKIO",
        }
        (self.dataset_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=2), encoding="utf-8")

        manifest = {
            "dataset_id": self.config.dataset_id,
            "dataset_name": self.config.dataset_name,
            "cohort_mode": self.cohort_mode.value,
            "merge_pathology": self.config.merge_pathology,
            "seed": self.config.seed,
            "dry_run": dry_run,
            "num_total_discovered": len(records),
            "num_train_pool": len(train_pool_ids),
            "num_train_pool_pathological": sum(1 for cid in train_pool_ids if has_pathology[cid]),
            "num_train_pool_normal": sum(1 for cid in train_pool_ids if not has_pathology[cid]),
            "num_test_fixed": len(test_ids),
            "num_test_pathological": sum(1 for cid in test_ids if has_pathology[cid]),
            "num_test_normal": sum(1 for cid in test_ids if not has_pathology[cid]),
            "num_test_mvo": sum(1 for cid in test_ids if has_mvo[cid]),
            "train_pool_ids": train_pool_ids,
            "test_ids": test_ids,
            "nnunet_splits": nnunet_splits,
            "pathology_map": has_pathology,
            "mvo_map": has_mvo,
        }
        (self.dataset_dir / "emidec_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        fold0 = nnunet_splits[0]
        LOGGER.info(
            "Dataset %s (%s) pronto em %s | Pool=%d (%d pat, %d norm) | Fold0: %d tr / %d val | Teste fixo=%d (%d pat, %d norm)",
            self.config.dataset_name,
            self.cohort_mode.value,
            self.dataset_dir,
            len(train_pool_ids),
            manifest["num_train_pool_pathological"],
            manifest["num_train_pool_normal"],
            len(fold0["train"]),
            len(fold0["val"]),
            len(test_ids),
            manifest["num_test_pathological"],
            manifest["num_test_normal"],
        )
        return manifest

    def inject_splits(self, nnunet_preprocessed_dir: Path) -> Path:
        """Injeta `splits_final.json` determinístico em `nnUNet_preprocessed/Dataset502_EMIDEC_LGE/`."""
        manifest_path = self.dataset_dir / "emidec_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifesto EMIDEC ausente em {manifest_path}.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        out_path = nnunet_preprocessed_dir / self.config.dataset_name / "splits_final.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest["nnunet_splits"], indent=2), encoding="utf-8")
        LOGGER.info("Splits EMIDEC (%s) injetados em %s", self.cohort_mode.value, out_path)
        return out_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Define argumentos CLI em inglês."""
    parser = argparse.ArgumentParser(
        description="Converte EMIDEC para Dataset502_EMIDEC_LGE (nnU-Net v2) suportando ablação 100 vs. 67 casos."
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Diretório raiz `emidec-lge-sax`.")
    parser.add_argument("--nnunet-raw", type=Path, required=True, help="Diretório `nnUNet_raw` de destino.")
    parser.add_argument(
        "--cohort-mode",
        type=str,
        choices=[m.value for m in EmidecCohortMode],
        default=EmidecCohortMode.ALL_100.value,
        help="`all_100` (67 pat + 33 norm) ou `pathological_only` (somente patológicos no treino).",
    )
    parser.add_argument(
        "--merge-pathology",
        action="store_true",
        help="Unifica MI (3) + MVO (4) em um único rótulo `Pathology_Scar` (3) no treino (4 classes).",
    )
    parser.add_argument("--nnunet-preprocessed", type=Path, default=None, help="Diretório `nnUNet_preprocessed` para splits.")
    parser.add_argument("--inject-splits-only", action="store_true", help="Apenas injeta `splits_final.json` já calculado.")
    parser.add_argument("--dry-run", action="store_true", help="Validação rápida com subconjunto mínimo.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ponto de entrada CLI do conversor EMIDEC."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    args = build_arg_parser().parse_args(argv)
    converter = EmidecNnUNetConverter(
        input_dir=args.input_dir.resolve(),
        nnunet_raw_dir=args.nnunet_raw.resolve(),
        cohort_mode=EmidecCohortMode(args.cohort_mode),
        config=EmidecDatasetConfig(merge_pathology=bool(args.merge_pathology)),
    )
    if not args.inject_splits_only:
        converter.build_raw_dataset(dry_run=args.dry_run)
    if args.nnunet_preprocessed is not None:
        converter.inject_splits(args.nnunet_preprocessed.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
