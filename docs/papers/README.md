# Notas de Revisão Bibliográfica (LGE-CMR)

Esta pasta armazena **resumos estruturados em Markdown (`.md`)** dos artigos da revisão de literatura (2018–2026) no Git, além da subpasta local `pdfs/` (ignorada pelo `.gitignore` via `*.pdf`) para acesso rápido aos arquivos completos no workspace.

## Resumos Estruturados no Repositório (`docs/papers/*.md`)

| Arquivo | Referência | Tema Principal |
| :--- | :--- | :--- |
| [`2024_Hoh_Impact_LGE_Resolution_UNet_ResNet34_Scar_Segmentation.md`](./2024_Hoh_Impact_LGE_Resolution_UNet_ResNet34_Scar_Segmentation.md) | Hoh et al., *J. Cardiovasc. Magn. Reson.* / *Eur. Heart J. Digital Health* (2024) | Impacto da resolução LGE na segmentação de fibrose com U-Net ResNet34 |
| [`2024_Isensee_nnUNet_Revisited_LGE_CMR_2024_2026.md`](./2024_Isensee_nnUNet_Revisited_LGE_CMR_2024_2026.md) | Isensee et al., *MICCAI* (2024) + revisão LGE-CMR (2024–2026) | `nnU-Net v2` revisitado, baselines rigorosos (`ResEnc`) e estado da arte recente |
| [`2026_Qayyum_CardioMix_xLSTM_UNet_MICCAI2026.md`](./2026_Qayyum_CardioMix_xLSTM_UNet_MICCAI2026.md) | Qayyum, Mazher & Niederer, *MICCAI CMR-MULTI Challenge* (2026) | **CardioMix** (`xLSTM-UNet` + Hybrid Loss + MRI Physics Aug) — **1º lugar final** no CMR-MULTI 2026 |

## Biblioteca Local Organizada (`docs/papers/pdfs/` — fora do Git)

| Arquivo | Referência | Tema Principal |
| :--- | :--- | :--- |
| `2021_Mamalakis_MA_SOCRATIS_Automatic_LV_Scar_Segmentation.pdf` | Mamalakis et al., *Comput. Med. Imaging Graph.* (2021) | Pipeline multi-atlas + segmentação de VE e fibrose em LGE-CMR (MA-SOCRATIS) |
| `2023_Mamalakis_SOCRATIS_AI_Framework_LV_Scar_LGE_MRI.pdf` | Mamalakis et al., *Artif. Intell. Med.* 143 (2023) | Framework híbrido (DL-SOCRATIS, MA-SOCRATIS, O-SOCRATIS) e perda SS-DCE em OOD |
| `2023_MYOSAIQ_Challenge_Myocardial_Scar_Segmentation_LGE.pdf` | MYOSAIQ Challenge | Benchmark multicêntrico de segmentação de miocárdio e cicatriz em LGE-CMR |
| `2024_Hoh_Impact_LGE_Resolution_UNet_ResNet34_Scar_Segmentation.pdf` | Hoh et al. (2024) | Impacto da resolução em LGE-CMR na segmentação de cicatriz com U-Net ResNet34 |
| `2024_Isensee_nnUNet_Revisited_MICCAI2024.pdf` | Isensee et al., *MICCAI* (2024) | *nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation* |
| `2026_Faesy_TCC_UFJF_Posicionamento_Eletrodos_Gemeos_Digitais_Cardiacos.pdf` | Faesy, TCC Eng. Computacional — UFJF (2026) | Gêmeos digitais cardíacos (MonoAlg3D), registro Elastix/Transformix e pseudo-ECG |
| `2026_Qayyum_CardioMix_xLSTM_UNet_MICCAI2026.pdf` | Qayyum, Mazher & Niederer, *MICCAI CMR-MULTI Challenge* (2026) | **CardioMix:** *A Unified Framework for Multi-Sequence and Multi-View Cardiac MRI Segmentation* (`xLSTM-UNet` + Hybrid Loss + MRI Aug) |
