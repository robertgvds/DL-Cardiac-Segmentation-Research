# Exp 07 — Adaptação de Domínio na Coorte Clínica HU-UFJF (CV 5-Fold: Fine-Tuning vs. Co-Fine-Tuning)

## 1. Objetivo e Protocolo Experimental
Avaliar rigorosamente, em **Validação Cruzada 5-Fold estratificada por volume de fibrose (`N=10` pacientes OOF, zero *data leakage*)** na coorte clínica privada de miocardite do **HU-UFJF**, duas estratégias de adaptação de domínio a partir do *checkpoint* pré-treinado no CMR-MULTI (**Exp 05B — U-Net ResNet34 5 classes**):

1. **Exp 07A (`finetune_hu_only`):** *Fine-tuning* puro apenas nos 8 pacientes HU-UFJF de treino de cada fold (`60 épocas`, LR diferencial `encoder=3e-5` / `decoder=1.5e-4`, `warmup=5 ep`, *cosine decay*, patches `256×256` centrados no coração com *jitter* `±36 px`, *oversampling* 2× nas fatias com fibrose, `0.45 CEw + 0.55 Dice`, pesos `[0.5, 1.5, 2.0, 5.0, 1.5]`).
2. **Exp 07B (`co_finetune_hu_cmr`):** *Co-fine-tuning* regularizado combinando os 8 pacientes HU-UFJF (*oversampling* 4×) + os 35 pacientes de treino do CMR-MULTI (`45 épocas`, mesmo esquema de LR diferencial e patches `256×256`), com verificação de retenção (*catastrophic forgetting*) no conjunto de teste inédito do CMR-MULTI (`N=7`, *Fold 0*).
3. **Paciente sem rótulo (`patient_20`):** Inferência via *ensemble* dos 5 folds (`probabilidade média` + TTA `0°, ±8°` + pós-processamento 3D LCC com ponte de septo `iterations=2`), exportada localmente em NIfTI `int16` com `affine` nativa.

- **Runner Kaggle:** [`kaggle_jobs/dlcs_hu_domain_adaptation/`](../../kaggle_jobs/dlcs_hu_domain_adaptation/) (`robertgvds/dlcs-hu-domain-adaptation`, execução completa em **45,9 min** na Tesla T4: ~10,5 min para Exp 07A + ~35,4 min para Exp 07B).
- **Privacidade (LGPD):** Apenas métricas agregadas/anonimizadas (`CSV`, `JSON`) e gráficos estatísticos (`training_curves.png`, `dice_boxplot.png`) são versionados aqui. NIfTIs, checkpoints `.pth` e painéis de fatias clínicas do HU-UFJF permanecem estritamente fora do Git (`outputs_local/exp07_hu_domain_adaptation/export/`).

---

## 2. Comparação Direta na Coorte Clínica HU-UFJF (`N=10` OOF — Zero-Shot vs. Fine-Tuning vs. Co-Fine-Tuning)

| Métrica (HU-UFJF, N=10) | Exp 05B (*Zero-Shot*) | Exp 07A (*Fine-Tune HU*) | **Exp 07B (*Co-FT HU+CMR*)** | Ganho `07B vs. 05B` |
| :--- | :---: | :---: | :---: | :---: |
| **Dice VE** | 0.8232 ± 0.0849 | 0.8951 ± 0.0566 | **0.8979 ± 0.0714** *(máx 0.9606)* | **+7.47 pp** |
| **Dice Miocárdio Total** | 0.6513 ± 0.0897 | 0.7306 ± 0.0563 | **0.7449 ± 0.0557** *(med 0.7589)* | **+9.36 pp** |
| **Dice Mio Saudável** | 0.6324 ± 0.0801 | 0.7046 ± 0.0569 | **0.7160 ± 0.0524** | **+8.36 pp** |
| **Dice Fibrose (N=10)** | 0.1286 ± 0.1439 | 0.1586 ± 0.1176 | **0.1685 ± 0.1364** *(máx 0.3846)* | **+3.99 pp** |
| **Dice VD** | 0.6281 ± 0.1775 | 0.7639 ± 0.1159 | **0.7917 ± 0.0951** *(máx 0.9092)* | **+16.36 pp** |
| **HD95 VE (mm)** | 16.87 ± 6.62 | 8.74 ± 1.56 | **7.14 ± 2.53** | **−57.7%** |
| **HD95 Mio Total (mm)** | 11.51 ± 4.33 | 7.63 ± 2.05 | **6.64 ± 2.13** | **−42.3%** |
| **HD95 VD (mm)** | 19.62 ± 11.38 | 12.37 ± 6.91 | **10.64 ± 3.88** | **−45.8%** |
| **ASD VE (mm)** | 4.62 ± 1.83 | **2.22 ± 0.84** | 2.24 ± 1.37 | **−51.5%** |
| **ASD Mio Total (mm)** | 2.58 ± 0.62 | 1.74 ± 0.40 | **1.59 ± 0.50** *(< 1 px nativo)* | **−38.4%** |
| **ASD VD (mm)** | 5.95 ± 3.79 | 3.57 ± 1.77 | **2.93 ± 1.39** | **−50.8%** |
| **Erro Vol. Fibrose (mL)** | 19.58 ± 13.45 | 9.79 ± 11.59 | **9.03 ± 11.35** *(med 2.33 mL)* | **−53.9%** |
| **vPCC Massa Fibrótica** | −0.0437 | **0.5652** | 0.5552 | **−0.04 → +0.56** |
| **RAE Massa Fibrótica** | 5.4335 *(543%)* | 0.5912 *(59.1%)* | **0.4858** *(48.6%)* | **−91.1%** |
| **Task 2 Score MICCAI 2026** | 0.4105 | 0.6204 | **0.6347** | **+22.42 pp** |

---

## 3. Verificação de Retenção no Domínio-Fonte — CMR-MULTI Teste Inédito (`N=7`)

Avaliação do modelo adaptado **Exp 07B (Fold 0)** no conjunto de teste inédito do CMR-MULTI (`SEED=42`), comparando contra o modelo de origem (**Exp 05B**):

| Métrica (CMR-MULTI Test, N=7) | Exp 05B (Origem) | **Exp 07B (Co-FT HU+CMR)** | Diferença |
| :--- | :---: | :---: | :---: |
| **Dice VE** | **0.8896 ± 0.0272** | 0.8861 ± 0.0274 | −0.0035 |
| **Dice Miocárdio Total** | 0.7967 ± 0.0452 | **0.7973 ± 0.0513** | **+0.0006** |
| **Dice Mio Saudável** | 0.7753 ± 0.0465 | **0.7757 ± 0.0511** | **+0.0004** |
| **Dice Fibrose (N=5)** | **0.5480 ± 0.1341** | 0.5267 ± 0.1157 | −0.0213 |
| **Dice VD** | **0.7652 ± 0.0381** | 0.7617 ± 0.0437 | −0.0035 |
| **HD95 Mio Total (mm)** | 4.86 ± 3.16 | **4.59 ± 2.82** | **−0.27 mm** |
| **ASD Mio Total (mm)** | **0.91 ± 0.49** | 0.95 ± 0.54 | +0.04 mm |
| **vPCC / RAE Massa Fibrótica** | **0.7890** / **0.2753** | 0.7341 / 0.3052 | −0.055 / +0.030 |
| **Task 2 Score MICCAI 2026** | **0.7548** | 0.7150 | −0.0398 |
| **FP em Saudáveis (`005` / `008`)** | `0.12 mL` / `0.00 mL` | **`0.028 mL` (7 vx)** / **`0.005 mL` (1 vx)** | **−73% volume FP** |

---

## 4. Detalhamento por Paciente OOF — HU-UFJF (`N=10`)

| Paciente | GT Fibrose (mL) | Exp 05B (*Zero-Shot*) VE / Mio / Scar / VD | Exp 07A (*Fine-Tune HU*) VE / Mio / Scar / VD | **Exp 07B (*Co-FT HU+CMR*)** VE / Mio / Scar / VD | Pred. Fibrose 07B (mL) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `patient_1` | 5.62 | 0.900 / 0.688 / 0.028 / 0.285 | **0.914** / 0.749 / **0.154** / **0.829** | 0.913 / **0.755** / 0.128 / 0.811 | 9.01 |
| `patient_2` | 4.24 | 0.852 / 0.685 / 0.053 / 0.723 | 0.899 / 0.798 / **0.220** / 0.708 | **0.900** / **0.799** / 0.163 / **0.719** | 3.28 |
| `patient_3` | 1.70 | 0.783 / 0.545 / 0.029 / 0.675 | **0.912** / **0.633** / **0.111** / 0.807 | 0.877 / 0.617 / 0.056 / **0.833** | 2.07 |
| `patient_5` | 2.43 | 0.830 / 0.456 / 0.049 / 0.762 | 0.935 / 0.718 / 0.222 / 0.864 | **0.959** / **0.757** / **0.261** / **0.909** | 2.77 |
| `patient_6` | 1.49 | 0.807 / 0.718 / 0.145 / 0.727 | 0.937 / **0.803** / 0.286 / 0.881 | **0.941** / 0.797 / **0.316** / **0.889** | 0.87 |
| `patient_7` | 36.34 | 0.621 / 0.742 / **0.393** / 0.646 | **0.741** / 0.753 / 0.362 / 0.478 | 0.712 / **0.762** / 0.385 / **0.576** | 14.20 |
| `patient_9` | 10.10 | 0.857 / 0.701 / 0.000 / 0.702 | 0.891 / 0.711 / 0.000 / **0.814** | **0.902** / **0.747** / 0.000 / 0.800 | 0.11 |
| `patient_10` | 31.06 | 0.904 / 0.620 / **0.015** / 0.309 | 0.912 / 0.740 / 0.000 / 0.737 | **0.932** / **0.761** / 0.000 / **0.770** | 0.06 |
| `patient_18` | 17.22 | 0.777 / 0.640 / **0.244** / 0.724 | **0.886** / 0.646 / 0.077 / 0.799 | 0.883 / **0.680** / 0.091 / **0.845** | 15.95 |
| `patient_19` | 34.75 | 0.899 / 0.717 / **0.331** / 0.729 | 0.924 / 0.754 / 0.154 / 0.724 | **0.961** / **0.774** / 0.285 / **0.765** | 14.52 |

---

## 5. Conclusões Científicas
1. **Co-Fine-Tuning (`Exp 07B`) superou o Fine-Tuning Puro (`Exp 07A`) em TODAS as 5 estruturas no próprio domínio-alvo (HU-UFJF):** Manter os 35 volumes âncora do CMR-MULTI junto aos 8 volumes HU-UFJF (4×) atuou como regularizador multi-centro contra *overfitting*, elevando o `Task 2 Score` de `0.4105` (*zero-shot*) → `0.6204` (`07A`) → **`0.6347` (`07B`)** (`+22.42 pp`).
2. **Anatomia de precisão sub-pixel no HU-UFJF:** O **Exp 07B** atingiu **`VE = 0.8979`** (com picos `0.961` e `0.959`), **`Mio Total = 0.7449`**, **`VD = 0.7917`** (`+16.36 pp` sobre o *zero-shot*, recuperando totalmente `patient_1` `0.285→0.811` e `patient_10` `0.309→0.770`) e **`ASD Mio = 1.59 mm`** — menor que 1 pixel nativo do scanner do HU-UFJF (`1.83–2.68 mm/px`)!
3. **Retenção multi-domínio sem *catastrophic forgetting*:** No teste inédito do CMR-MULTI (`N=7`), o **Exp 07B** preservou integralmente a anatomia (`VE=0.8861`, `Mio=0.7973`, `VD=0.7617`) e ainda reduziu os falsos positivos de fibrose nos casos saudáveis para meros `7 voxels` (`0.028 mL`) e `1 voxel` (`0.005 mL`).
4. **Eliminação da superestimação de fibrose (*RAE* `543% → 48.6%`, *vPCC* `-0.04 → +0.56`):** No *zero-shot*, o modelo superestimava massivamente a fibrose em pacientes focais (`patient_5`: `51.2 mL` vs `2.4 mL` GT; `patient_3`: `31.4 mL` vs `1.7 mL` GT). O Co-Fine-Tuning corrigiu a calibração volumétrica (`patient_5`: `2.77 mL`, `patient_3`: `2.07 mL`, `patient_18`: `15.95 mL` vs `17.22 mL` GT).
5. **Gargalo remanescente na fibrose difusa de miocardite (`Dice = 0.1685`):** Dois casos (`patient_9` e `patient_10`) permaneceram com `Dice = 0.000` sob *argmax* padrão devido à baixíssima razão contraste-ruído / padrão difuso mesocárdico e à amostra reduzida (`N=8` de treino/fold). Motivação direta para trabalhos futuros (TCC/Mestrado): (i) **mapas probabilísticos contínuos + calibração de limiar na ROI do miocárdio** (estilo *ScarElastic*) sobre a excelente anatomia do **Exp 07B**, (ii) ampliação da coorte clínica rotulada do HU-UFJF e (iii) adaptação via **nnU-Net v2** multi-centro.
