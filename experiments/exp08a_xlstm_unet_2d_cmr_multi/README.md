# Exp 08A — `xLSTM-UNet 2D` Puro (`UxLSTM` Bidirecional + `Dice + CE`)

## 1. Configuração e Protocolo
Etapa intermediária de ablação do **CardioMix (MICCAI 2026)** (espelhando a coluna `xLSTM-UNet` da Tabela 1 do artigo) no `Dataset501_CMRMULTI_LGE` (`2d`, Fold 0, `SEED=42`, `250 épocas`, `ExperimentPlanner` padrão):
- **Arquitetura:** `PlainConvUNet` planejada pela `nnU-Net v2` + **bottleneck bidirecional `UxLSTM`** (`Forward + Reverse mLSTM`, `dim=512`, `float32` AMP-safe).
- **Perda & Augmentation:** **padrão `nnU-Net v2`** (`Dice + CE` sem `TopK`/`Boundary` e sem *augmentation* físico extra de RM) — isolando exatamente o impacto arquitetural do `UxLSTM` sobre o **Exp 04** (`PlainConvUNet`) e abaixo do **Exp 08B** (`CardioMix 2D Completo`).
- **Execução Kaggle:** `robertgvds/xlstm-unet-2d` (**4h 21m** na Tesla T4).

---

## 2. Ablação Completa no CMR-MULTI Teste Inédito (`N=7`, `SEED=42`)

| Métrica | Exp 04 (`nnU-Net 2D`) | **Exp 08A (`xLSTM-UNet 2D` Puro)** | Exp 08B (`CardioMix 2D Completo`) |
| :--- | :---: | :---: | :---: |
| **Dice VE** | 0.9008 | 0.8992 ± 0.0224 | **0.9035 ± 0.0172** |
| **Dice Miocárdio Total** | 0.8085 | 0.8114 ± 0.0329 | **0.8176 ± 0.0294** |
| **Dice Mio Saudável** | 0.7959 | 0.7975 ± 0.0302 | **0.8065 ± 0.0244** |
| **Dice Fibrose (`N=5`, argmax)** | **0.5846** | 0.5668 ± 0.1044 *(máx `0.580` em `014`!)* | 0.5832 *(med **0.6336**; **`0.6082`** c/ `t=0.15`)* |
| **Dice VD** | 0.7673 | **0.7789 ± 0.0610** *(novo recorde geral de VD!)* | 0.7625 |
| **vPCC Massa Fibrótica** | 0.9585 | 0.9237 | **0.9653** |
| **RAE Massa Fibrótica** | 0.2482 | **0.2441** *(med **17.5%**)* | 0.2562 |
| **FP em Saudáveis (`005` / `008`)** | `0.82` / `0.02 mL` | `0.81` / `0.06 mL` | **`0.00 mL`** / `0.10 mL` |
| **Task 2 Score MICCAI 2026** | 0.7682 | 0.7632 | **0.7948** |

---

## 3. Generalização Externa *Zero-Shot* — HU-UFJF (`N=10`)

| Modelo (*Zero-Shot*) | Dice VE | Dice Mio Total | Dice Fibrose | Dice VD | vPCC Scar | RAE Scar | Task 2 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 05B (`U-Net ResNet34 5c`) | 0.8232 | 0.6513 | 0.1286 | 0.6281 | −0.044 | 543% | 0.4105 |
| Exp 08C (`nnU-Net 3D Fullres`) | 0.7189 | 0.5895 | 0.0540 | 0.6736 | −0.475 | 1626% | 0.3719 |
| Exp 08B (`CardioMix 2D Completo`) | 0.8331 | **0.6779** | 0.1187 | **0.6908** | +0.012 | 144% | 0.4632 |
| **Exp 08A (`xLSTM-UNet 2D` Puro)** | **0.8456** | 0.6463 | **0.1449** *(máx **0.391**)* | 0.6211 | **+0.1976** | **136%** | **0.4829** *(recorde zero-shot!)* |

## 4. Principais Conclusões da Ablação (`04 → 08A → 08B`)
1. **No CMR-MULTI, o salto principal (`0.7632 → 0.7948`, `+3.16 pp`) veio da Perda Híbrida + Augmentation Físico (`08A → 08B`)**: o `UxLSTM` sozinho (`08A`) já trouxe o melhor **VD de todo o projeto (`0.7789`)**, o melhor `LGE_SAX_014` (`0.580`) e o menor `RAE` (`0.2441`), mas foi a adição de `TopK + Boundary + MRI Physics Aug` (`08B`) que elevou `VE/Mio/Scar/vPCC` e zerou os falsos positivos em `LGE_SAX_005`.
2. **No *Zero-Shot* HU-UFJF, descoberta complementar:** o `Exp 08A` bateu o recorde *zero-shot* de **VE (`0.8456`)**, **Fibrose (`0.1449`, com `patient_6=0.376`, `patient_7=0.391`, `patient_19=0.295`)** e **`Task 2 Score = 0.4829`**, enquanto o `Exp 08B` dominou em **Miocárdio (`0.678`) e VD (`0.691`)**, mas ficou mais conservador na fibrose difusa (`0.119`). Confirma que introduzir **ponderação explícita da loss para fibrose (Exp 09)** no `CardioMix 2D` é o próximo passo ideal!
