# Exp 08D — CardioMix 3D Fullres Completo (`Dataset501_CMRMULTI_LGE`)

## 1. Configuração e Protocolo
Completa a matriz fatorial **2D vs. 3D** × **nnU-Net Pura vs. CardioMix Completo** sobre exatamente o mesmo split (`Dataset501_CMRMULTI_LGE`, Fold 0, `SEED=42`, `35 treino / 5 val / 7 teste inédito`):
- **Arquitetura:** `nnU-Net v2 3d_fullres` + bottleneck bidirecional `UxLSTM` 3D (com estabilidade FP32 no `mLSTM` sob AMP) + Perda Híbrida (`Dice + CE + 0.5 TopK + 0.3 Boundary`) + *MRI Physics Augmentation* (`nnUNetTrainerCardioMixBot_250epochs`, 250 épocas).
- **Execução Google Colab CLI (NVIDIA L4 24 GB):** ~**3h 20m** (`48.0 s/época`, `3.71 / 23.0 GB` VRAM, ~10.47 CU).

---

## 2. Comparação Fatorial — CMR-MULTI LGE SAX (`N=7`, `SEED=42`)

| Métrica 3D (Resolução Nativa) | **Exp 08C (`nnU-Net 3D Puro`)** | **Exp 08D (`CardioMix 3D Completo`)** | **Exp 08B (`CardioMix 2D Completo`)** | Ganho `08D vs 08C` |
| :--- | :---: | :---: | :---: | :---: |
| **Dice VE (`N=7`)** | 0.8980 ± 0.0284 | **0.9007 ± 0.0345** | **0.9035 ± 0.0172** | `+0.27 pp` |
| **Dice Miocárdio Total (`N=7`)** | 0.8021 ± 0.0306 | **0.8034 ± 0.0228** | **0.8176 ± 0.0294** | `+0.13 pp` |
| **HD95 / ASD Mio (`mm`)** | `5.36` / `0.958` | **`4.96` / `0.939`** | **`4.69` / `0.897`** | `-0.40` / `-0.019 mm` |
| **Dice Mio Saudável (`N=7`)** | 0.7736 ± 0.0545 | **0.7801 ± 0.0458** | **0.8065 ± 0.0244** | `+0.65 pp` |
| **Dice Fibrose (`N=5`)** | 0.5136 ± 0.0934 | **0.5426 ± 0.0584** *(t=0.15 → `0.5560`)* | **0.5832 ± 0.1007** *(med `0.6336`)* | **`+2.90 pp`** |
| **HD95 / ASD Fibrose (`mm`)** | `13.32` / `3.58` | **`12.23` / `3.01`** | **`11.94` / `2.69`** | **`-1.09` / `-0.57 mm`** |
| **Dice VD (`N=7`)** | **0.7777 ± 0.0729** | 0.7763 ± 0.0649 | 0.7625 ± 0.0618 | `-0.14 pp` *(+1.38 vs 08B)* |
| **vPCC Massa Fibrose** | 0.5488 | **0.6833** | **0.9653** | **`+0.1345`** |
| **RAE Massa Fibrose** | 0.4029 (`40.3%`) | **0.2851 (`28.5%`)** | **0.2562 (`25.6%`)** | **`-11.78 pp` erro!** |
| **Task 2 Score MICCAI 2026** | 0.7071 | **0.7420** | **0.7948** | **`+3.49 pp`** |

---

## 3. Generalização *Zero-Shot* Externa (`HU-UFJF`, `N=10`)

| Métrica (`HU-UFJF`, `N=10`) | **Exp 08C (`nnU-Net 3D`)** | **Exp 08D (`CardioMix 3D`)** | **Exp 08B (`CardioMix 2D`)** |
| :--- | :---: | :---: | :---: |
| **Dice VE / Mio / VD** | `0.7189` / `0.5895` / `0.6736` | `0.6993` / **`0.5994`** / `0.6727` | **`0.8331` / `0.6779` / `0.6908`** |
| **Dice Fibrose (`N=10`)** | 0.0540 *(máx 0.2098)* | **0.0675** *(máx 0.2027)* | **0.1187** *(máx 0.3677)* |
| **Board Dice / Task 2** | `0.5086` / **`0.3719`** | **`0.5157`** / `0.3707` | **`0.5801` / `0.4632`** |

---

## 4. Conclusões Científicas
1. **O pacote *CardioMix* (`UxLSTM` + Perda Híbrida + *MRI Physics Aug*) também melhora o 3D:** Contra o `nnU-Net 3D` puro (`Exp 08C`), o `Exp 08D` ganhou **`+2.90 pp` em Fibrose (`0.5136 → 0.5426`)**, reduziu o erro relativo de massa (`RAE: 40.3% → 28.5%`), subiu `vPCC` (`0.549 → 0.683`) e elevou o **Task 2 Score em `+3.49 pp` (`0.7071 → 0.7420`)**.
2. **Por que o 2D continua superior ao 3D em LGE anisotrópico (`8–10 mm` em Z):** Mesmo com o pacote *CardioMix* completo, o **2D (`Exp 08B`: Scar `0.5832`, Task 2 `0.7948`; e `Exp 09`: Scar `0.6109`, `vPCC = 0.9864`)** supera o 3D em CMR-MULTI e generaliza muito melhor em *zero-shot* para o HU-UFJF (`Mio 0.678` vs. `0.599`). Isso encerra de forma rigorosa a comparação solicitada na reunião de orientação.
