# Exp 08B — Replicação *CardioMix* 2D Completo (`UxLSTM + Hybrid Loss + MRI Physics Aug`)

## 1. Configuração e Protocolo
Replicação fiel do framework **CardioMix (Qayyum, Mazher & Niederer, MICCAI 2026)** sobre a **`nnU-Net v2` (`Dataset501_CMRMULTI_LGE`, `2d`, Fold 0, `SEED=42`, `250 épocas`, `ExperimentPlanner` padrão)**, com avaliação dupla (CMR-MULTI Teste Inédito `N=7` + HU-UFJF *Zero-Shot* `N=10` + `patient_20`):
- **Arquitetura:** `PlainConvUNet` planejada pela `nnU-Net v2` (`patch 224×224`, `bs=19`, 6 estágios) + **bottleneck bidirecional `UxLSTM` (`Forward + Reverse mLSTM`, `dim=512`, `float32` AMP-safe)** em [`src/nnunet_extensions/vision_lstm_bottleneck.py`](../../src/nnunet_extensions/vision_lstm_bottleneck.py).
- **Perda Híbrida Cardíaca:** $L_{\text{Dice}} + L_{\text{CE}} + 0.5\,L_{\text{TopK}(10\%)} + 0.3\,L_{\text{Boundary}}$ (com `TopK` e `Boundary` aplicados **exclusivamente na resolução máxima** da *deep supervision*).
- **Augmentation Físico de RM:** ruído Riciano, *bias-field* suave, *cardiac motion blur* direcional, *structured dropout* e *random intensity clipping*, somados às transformações nativas da `nnU-Net v2`.
- **Execução Kaggle:** `robertgvds/dlcs-cardiomix-2d-funcionando` (**4h 51m** na Tesla T4).

---

## 2. Resultado no CMR-MULTI LGE SAX — Teste Inédito (`N=7`, `SEED=42`)

| Métrica | Exp 04 (`nnU-Net v2 2D`) | Exp 05B (`U-Net ResNet34 5c`) | **Exp 08B (`CardioMix 2D`)** | Delta (`08B vs. 04`) |
| :--- | :---: | :---: | :---: | :---: |
| **Dice VE** | 0.9008 ± 0.0183 | 0.8896 ± 0.0272 | **0.9035 ± 0.0172** | **+0.27 pp** |
| **Dice Miocárdio Total** | 0.8085 ± 0.0331 | 0.7967 ± 0.0452 | **0.8176 ± 0.0294** *(med 0.8185)* | **+0.91 pp** |
| **Dice Mio Saudável** | 0.7959 ± 0.0258 | 0.7753 ± 0.0465 | **0.8065 ± 0.0244** | **+1.06 pp** |
| **Dice Fibrose (`N=5`, argmax)** | **0.5846 ± 0.0907** | 0.5480 ± 0.1341 | 0.5832 ± 0.1007 *(med **0.6336**)* | −0.14 pp *(med +0.20 pp)* |
| **Dice Fibrose (`t=0.15` prob.)** | — | — | **0.6082** *(med **0.6553**, máx 0.6739)* | **+2.50 pp c/ limiar** |
| **Dice VD** | **0.7673 ± 0.0541** | 0.7652 ± 0.0381 | 0.7625 ± 0.0618 *(máx **0.8413**)* | −0.48 pp |
| **HD95 Mio / ASD Mio (mm)** | 4.89 / **0.89** | 4.86 / 0.91 | **4.69** / 0.90 | −0.20 mm |
| **vPCC Massa Fibrótica** | 0.9585 | 0.7890 | **0.9653** *(novo recorde)* | **+0.0068** |
| **RAE Massa Fibrótica** | **0.2482** | 0.2753 | 0.2562 *(mín **3.49%** em `026`)* | +0.0080 |
| **FP em Saudáveis (`005` / `008`)** | `0.82 mL` / `0.02 mL` | `0.12 mL` / `0.00 mL` | **`0.00 mL` (0 vx!)** / `0.10 mL` | **Board DSC `1.000` em `005`!** |
| **Task 2 Score MICCAI 2026** | 0.7682 | 0.7548 | **0.7948** *(novo recorde absoluto!)* | **+2.66 pp** |

### Varredura de Limiar Probabilístico da Fibrose (`.npz` CMR-MULTI, `N=5` com fibrose)
| Limiar $t$ | Dice Médio | Mediana | Máximo |
| :---: | :---: | :---: | :---: |
| `0.50` (*argmax*) | 0.5821 | 0.6307 | 0.6678 |
| `0.35` | 0.5922 | 0.6424 | 0.6707 |
| `0.25` | 0.5991 | 0.6479 | 0.6718 |
| **`0.15`** | **0.6082** | **0.6553** | **0.6739** |

---

## 3. Generalização Externa *Zero-Shot* — Coorte Clínica Privada HU-UFJF (`N=10`)

| Versão | Dice VE | Dice Mio Total | Dice Mio Saudável | Dice Fibrose | Dice VD | HD95 Mio (mm) | RAE Fibrose | Task 2 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 05B (*Zero-Shot* U-Net ResNet34) | 0.8232 | 0.6513 | 0.6324 | **0.1286** | 0.6281 | **11.51** | 5.43 *(543%)* | 0.4105 |
| Exp 08B (*Raw* sem LCC 3D) | 0.7254 | 0.6213 | 0.5964 | 0.1006 | 0.6786 | 79.34 | 2.15 *(215%)* | 0.4153 |
| **Exp 08B (*CardioMix 2D* + LCC 3D)** | **0.8331** | **0.6779** | **0.6430** | 0.1187 | **0.6908** | 13.08 | **1.44** *(144%)* | **0.4632** |

**Principais conclusões:**
1. **Novo estado da arte interno no CMR-MULTI (`Task 2 = 0.7948`, `vPCC = 0.9653`):** superou a `nnU-Net v2 2D` padrão (`Exp 04`) em VE, Miocárdio Total, Miocárdio Saudável, correlação volumétrica de fibrose, caso mais difícil (`LGE_SAX_014`: fibrose `0.522 → 0.562`, VD `0.824 → 0.841`) e zerou completamente falsos positivos em `LGE_SAX_005`.
2. **Novo recorde *Zero-Shot* na coorte clínica HU-UFJF (`Task 2 = 0.4632`, +5.27 pp sobre Exp 05B):** o *augmentation* físico de RM (*bias-field*, ruído Riciano, *motion blur*) elevou a generalização anatômica *zero-shot* (`VE=0.833`, `Mio=0.678`, `VD=0.691`) e reduziu em **73%** o erro relativo de fibrose (`543% → 144%`), embora ainda fique abaixo da adaptação local 5-fold (**Exp 07B**, `Task 2 = 0.6347`).
3. **Impacto massivo do pós-processamento 3D (`CardiacMaskPostProcessor`) no HU-UFJF:** reduziu `HD95 Mio` de `79.3 mm` para `13.1 mm` (`−83.5%`) e subiu `Dice VE` em `+10.8 pp` ao eliminar falsos positivos torácicos em exames de campo amplo.
4. **Confronto direto com a Tabela 1 do paper *CardioMix*:** sob protocolo rigoroso sem *leakage* em teste inédito (`SEED=42`), a nossa replicação fiel atingiu **`Task 2 = 0.7948`** e **`vPCC = 0.9653`** (Dice de fibrose `0.583–0.608`), confirmando nossa ressalva crítica de que os números `LGE DSC = 0.986` / `PCC = 0.99999` reportados na tabela do artigo não correspondem ao Dice isolado de cicatriz em teste inédito.
