# Exp 09B — CardioMix 3D Fullres Scar-Weighted (`Dataset501_CMRMULTI_LGE`)

## 1. Configuração e Protocolo
Fecha a matriz fatorial completa **2D vs. 3D × Perda Padrão vs. Scar-Weighted** sobre exatamente o mesmo split (`Dataset501_CMRMULTI_LGE`, Fold 0, `SEED=42`, `35 treino / 5 val / 7 teste inédito`):
- **Arquitetura:** `nnU-Net v2 3d_fullres` + bottleneck `UxLSTM` 3D (estabilizado em FP32 sob AMP) + `Weighted CE 3×` + `FocalTversky` (`2.5×`) + `TopK/Boundary` ponderados + `oversample_foreground=0.50` + `mirror_axes=None` + *MRI Physics Augmentation* (`nnUNetTrainerCardioMixScarWeighted_250epochs`, 250 épocas).
- **Execução Google Colab CLI (NVIDIA L4 24 GB):** ~**3h 25m** (`48.8 s/época`, `3.42 / 23.0 GB` VRAM, ~9.87 CU).

---

## 2. Matriz Fatorial 2×2 — CMR-MULTI LGE SAX (`N=7`, `SEED=42`)

| Métrica 3D (Resolução Nativa) | **Exp 08B (`2D Padrão`)** | **Exp 09 (`2D Scar-Weighted`)** | **Exp 08D (`3D Padrão`)** | **Exp 09B (`3D Scar-Weighted`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Dice VE (`N=7`)** | **0.9035** | 0.9014 | 0.9007 | 0.8922 *(máx `0.9515`)* |
| **Dice Miocárdio Total (`N=7`)** | 0.8176 | **0.8178** *(ASD `0.82 mm`)* | 0.8034 | 0.7938 *(HD95 `4.70 mm`)* |
| **Dice Fibrose (`N=5`)** | 0.5832 *(med `0.6336`)* | **0.6109** *(med **0.6561**)* | 0.5426 | 0.5077 *(t=0.15 → `0.5170`)* |
| **Dice VD (`N=7`)** | 0.7625 | **0.7828** | 0.7763 | **0.7828** *(empate recorde! ASD `2.01 mm`)* |
| **vPCC / RAE Massa Fibrose** | `0.9653` / `25.6%` | **`0.9864` / `14.2%`** | `0.6833` / `28.5%` | `0.6167` / `36.4%` |
| **Task 2 Score MICCAI 2026** | **0.7948** | 0.7907 | 0.7420 | 0.6950 |
| **FP em Normais (`005` / `008`)** | `0.00` / `0.10 mL` | `0.05` / `0.17 mL` | `0.14` / `0.00 mL` | `0.56` / `0.48 mL` |
| **HU-UFJF *Zero-Shot* (`Mio` / `Scar`)** | `0.6779` / `0.1187` | **`0.6802` / `0.1523`** | `0.5994` / `0.0675` | `0.4929` / `0.0528` |

---

## 3. Diagnóstico Científico
1. **Overfitting 3D sob `N=35` volumes + remoção de *mirroring*:** Enquanto no **2D (`Exp 09`)** os 35 volumes fornecem ~400 fatias independentes e a perda *Scar-Weighted* sem *mirroring* levou a fibrose ao recorde absoluto (`0.6109`, `vPCC = 0.9864`, `RAE = 14.2%`), no **3D (`Exp 09B`)** a remoção do *mirroring* somada à ponderação agressiva reduziu a regularização geométrica em 35 volumes (`train_loss = -0.835` vs. `val_loss = +1.70`), aumentando falsos positivos em saudáveis (`0.56 / 0.48 mL`) e degradando o *zero-shot* no HU-UFJF.
2. **Ponto positivo isolado:** Igualou o recorde absoluto de **VD (`0.7828`)** com o menor **`ASD VD` do projeto (`2.01 mm`)** e obteve `RAE = 5.64%` em `LGE_SAX_026`.
3. **Veredito definitivo da matriz 2×2:** **`CardioMix 2D Scar-Weighted (Exp 09)`** é indiscutivelmente a arquitetura campeã em LGE-CMR anisotrópico (`8–10 mm`).
