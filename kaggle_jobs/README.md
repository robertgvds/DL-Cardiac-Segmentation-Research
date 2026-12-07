# Kaggle GPU Jobs (`kaggle_jobs/`)

Runners finos executados na GPU do Kaggle via CLI (`kaggle kernels push`). Toda a lógica científica permanece versionada em `src/`.

| Pasta / Slug | Experimento | Branch Alvo | Datasets Montados (Private) | Descrição |
| :--- | :--- | :--- | :--- | :--- |
| `dlcs_nnunet_2d` (`robertgvds/dlcs-nnunet-2d`) | **Exp 04 (base)** | `exp/nnunet-2d-cmr-multi` | `cmr-multi-lge-sax` | nnU-Net v2 2D `PlainConvUNet` (5 classes, benchmark concluído: `Task 2 = 0.7682`) |
| `dlcs_nnunet_2d_4c` (`robertgvds/dlcs-nnunet-2d-4c`) | **Exp 04A** | `exp/nnunet-2d-cmr-multi` | `cmr-multi-lge-sax`, `hu-ufjf-lge-sax` | nnU-Net v2 2D `ResEncM` (4c: VE, MioTotal, VD) + HU-UFJF + pacote de pesos *(ajustar épocas/planner na T4)* |
| `dlcs_nnunet_2d_5c` (`robertgvds/dlcs-nnunet-2d-5c`) | **Exp 04B** | `exp/nnunet-2d-cmr-multi` | `cmr-multi-lge-sax`, `hu-ufjf-lge-sax` | nnU-Net v2 2D `ResEncM` (5c: VE, MioSaudável, Scar, VD) + HU-UFJF + pacote de pesos *(ajustar épocas/planner na T4)* |
| `dlcs_unet_resnet34_4c` (`robertgvds/dlcs-unet-resnet34-4c`) | **Exp 05A** | `exp/unet-resnet34-cmr-multi` | `cmr-multi-lge-sax`, `hu-ufjf-lge-sax` | U-Net ResNet34 (4c: VE, MioTotal [Mio+Scar], VD) + teste externo HU-UFJF *(concluído)* |
| `dlcs_unet_resnet34_5c` (`robertgvds/dlcs-unet-resnet34-5c`) | **Exp 05B** | `exp/unet-resnet34-cmr-multi` | `cmr-multi-lge-sax`, `hu-ufjf-lge-sax` | U-Net ResNet34 (5c: VE, MioSaudável, Scar, VD) + teste externo HU-UFJF *(concluído)* |
| `dlcs_cascade_scar_emidec` (`robertgvds/dlcs-cascade-scar-emidec`) | **Exp 06** | `exp/cascade-scar-cmr-emidec` | `cmr-multi-lge-sax`, `emidec-lge-sax`, `hu-ufjf-lge-sax` + kernel `dlcs-unet-resnet34-4c` | Cascata 2 etapas (Anatomia Exp 05A → Especialista Fibrose 135 vols CMR+EMIDEC) + HU-UFJF *(concluído)* |
| `dlcs_hu_domain_adaptation` (`robertgvds/dlcs-hu-domain-adaptation`) | **Exp 07** | `exp/hu-ufjf-domain-adaptation` | `cmr-multi-lge-sax`, `hu-ufjf-lge-sax` + kernel `dlcs-unet-resnet34-5c` | Adaptação de domínio HU-UFJF em CV 5-fold (Fine-Tuning Puro vs. Co-Fine-Tuning HU+CMR) *(concluído)* |
| `dlcs_xlstm_unet_2d` (`robertgvds/dlcs-xlstm-unet-2d`) | **Exp 08A** | `exp/cardiomix-xlstm-nnunet` | `cmr-multi-lge-sax`, `hu-ufjf-lge-sax` | Replicação CardioMix (Etapa 1): `nnU-Net v2 2D + UxLSTM` bidirecional (`Dice + CE`, 250 ep) + HU-UFJF Zero-Shot |
| `dlcs_cardiomix_2d` (`robertgvds/dlcs-cardiomix-2d`) | **Exp 08B** | `exp/cardiomix-xlstm-nnunet` | `cmr-multi-lge-sax`, `hu-ufjf-lge-sax` | Replicação CardioMix Completa (2D): `UxLSTM + Hybrid Loss (TopK + Boundary) + MRI Physics Aug` (250 ep) + HU-UFJF Zero-Shot |
| `dlcs_nnunet_3d_fullres` (`robertgvds/dlcs-nnunet-3d-fullres`) | **Exp 08C** | `exp/cardiomix-xlstm-nnunet` | `cmr-multi-lge-sax`, `hu-ufjf-lge-sax` | Análise `nnU-Net v2 3D Fullres` (`PlainConvUNet`, 250 ep) no CMR-MULTI + HU-UFJF Zero-Shot + probabilidades `.npz` |
