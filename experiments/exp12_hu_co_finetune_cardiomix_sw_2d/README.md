# Exp 12 — CardioMix 2D Scar-Weighted em Co-Fine-Tuning 5-Fold OOF na Coorte Clínica HU-UFJF

## 1. Objetivo Científico
Avaliar o modelo campeão do projeto (**Exp 09 — `CardioMix 2D Scar-Weighted`**) em **adaptação de domínio por Co-Fine-Tuning 5-Fold OOF** na coorte clínica privada de miocardite do **HU-UFJF (`N=10` pacientes rotulados)**, utilizando exatamente os **mesmos 5 folds estratificados do Exp 07A/07B** (`hu_5fold_splits.json`, zero *data leakage*), e medir simultaneamente a **retenção de desempenho (ausência de *catastrophic forgetting*)** no teste inédito do **CMR-MULTI (`N=7`)**.

- **Plataforma:** Google Colab Pro (NVIDIA A100 40 GB, ~2h00m totais para os 5 folds + avaliação OOF/retenção, `~20.1 s/época`, `~22.4 CU`).
- **Dataset:** `Dataset503_HU_CMR_CoFT_5c` (`35 CMR-MULTI treino + 8 HU-UFJF × 4× oversampling = 67 casos treino / 2 HU-UFJF validação OOF` por fold).
- **Transferência de Planos & Warm-Start:** `nnUNetv2_move_plans_between_datasets -s 501 -t 503` garantindo compatibilidade 100% com `-pretrained_weights exp09_checkpoint_best.pth`.
- **Trainer:** `nnUNetTrainerCardioMixScarWeighted_60epochs_FT` (`UxLSTM-Bot` + `Weighted CE 3×` + `FocalTversky` + `TopK/Boundary` + `MRIAugmentor`, `initial_lr=1e-3`, `oversample_foreground=0.50`, `mirror_axes=None`, 60 épocas × 5 folds).

---

## 2. Resultados na Coorte Clínica HU-UFJF (`N=10` — CV 5-Fold OOF Estrito)

| Métrica (`N=10` HU-UFJF) | Exp 09 (*Zero-Shot* CardioMix SW) | Exp 07B (U-Net ResNet34 Co-FT OOF) | **Exp 12 (CardioMix 2D SW Co-FT OOF)** | Δ (12 vs 07B) |
| :--- | :---: | :---: | :---: | :---: |
| **Dice VE** | 0.8195 ± 0.0872 | **0.8979 ± 0.0714** | 0.8943 ± 0.0888 *(med **0.9179**, máx **0.9691**)* | -0.36 pp |
| **Dice Miocárdio Total** | 0.6802 ± 0.0579 | 0.7449 ± 0.0557 | **0.7501 ± 0.0592** *(med 0.7564, máx 0.8273)* | **+0.52 pp** |
| **Dice Mio Saudável** | 0.6408 ± 0.0732 | 0.7160 ± 0.0524 | **0.7193 ± 0.0649** | **+0.33 pp** |
| **Dice Fibrose (`N=10`)** | 0.1523 ± 0.1424 *(máx 0.4028)* | 0.1685 ± 0.1364 *(máx 0.3846, 2 zeros)* | **0.1869 ± 0.1436** *(med 0.1499, **máx 0.5042**, **0 zeros!**)* | **+1.84 pp** |
| **Dice VD** | 0.6813 ± 0.1072 | 0.7917 ± 0.0951 | **0.8011 ± 0.0826** *(med **0.8441**, máx **0.8666**)* | **+0.94 pp** |
| **Board Mean Dice (4 classes)** | 0.5833 | 0.6350 | **0.6504** | **+1.54 pp** |
| **HD95 Miocárdio (mm)** | 11.77 ± 3.62 | **6.64 ± 2.13** | 6.98 ± 2.10 | +0.34 mm |
| **ASD Miocárdio (mm)** | 2.77 ± 0.56 | **1.59 ± 0.50** | 1.62 ± 0.60 *(< 1 pixel nativo!)* | +0.03 mm |
| **vPCC / RAE Massa Fibrose** | +0.050 / 2.63 | **+0.555 / 0.49** | +0.420 / 0.79 | — |
| **Task 2 Score MICCAI 2026** | 0.4503 | **0.6347** | 0.6022 | -3.25 pp |

---

## 3. Retenção no CMR-MULTI (`N=7` Teste Inédito — Ensemble 5-Fold)

| Métrica (`N=7` CMR-MULTI) | Exp 09 (Original, Fold 0) | Exp 07B (Retenção U-Net Co-FT) | **Exp 12 (Retenção 5-Fold CardioMix Co-FT)** | Δ (12 vs 07B) |
| :--- | :---: | :---: | :---: | :---: |
| **Dice VE** | **0.9014** | 0.8861 | **0.8979 ± 0.0151** | **+1.18 pp** |
| **Dice Miocárdio Total** | **0.8178** | 0.7973 | **0.8144 ± 0.0299** | **+1.71 pp** |
| **Dice Fibrose (`N=5`)** | **0.6109** *(máx 0.7014)* | 0.5267 | **0.6038 ± 0.1223** *(med 0.6455, **máx 0.7237!**)* | **+7.71 pp** |
| **Dice VD** | **0.7828** | 0.7617 | **0.7731 ± 0.0433** | **+1.14 pp** |
| **vPCC Massa Fibrose** | **0.9864** | 0.7341 | **0.9729** | **+0.2388** |
| **RAE Massa Fibrose** | **0.1417 (14.2%)** | 0.3052 (30.5%) | **0.2469 (24.7%)** | **-5.83 pp** |
| **Task 2 Score MICCAI 2026** | **0.7907** | 0.7150 | **0.7732** | **+5.82 pp** |

---

## 4. Conclusões Científicas
1. **Novos recordes absolutos na coorte clínica HU-UFJF:** O **Exp 12** estabeleceu os melhores resultados do projeto em **Fibrose (`0.1869`, máx `0.5042` em `patient_7`, zero casos zerados)**, **Ventrículo Direito (`0.8011`, pela primeira vez acima de `0.80`!)**, **Miocárdio Total (`0.7501`)**, **Miocárdio Saudável (`0.7193`)** e **Board Mean Dice (`0.6504`)**.
2. **Retenção praticamente intacta no CMR-MULTI (zero *catastrophic forgetting*):** Enquanto a U-Net ResNet34 (`Exp 07B`) caiu para `Scar = 0.5267` (`vPCC = 0.734`), o **Exp 12** manteve **`Scar = 0.6038`** (`+7.71 pp` sobre `07B`, batendo inclusive **`0.7237`** em um paciente individual!) e **`vPCC = 0.9729`** (`Task 2 = 0.7732`).
3. **Privacidade clínica (LGPD):** Nenhuma imagem de fatia de RM do HU-UFJF foi arquivada no repositório Git — apenas métricas agregadas (`.json`, `.csv`), boxplots estatísticos e curvas de perda (`progress_fold_*.png`).
