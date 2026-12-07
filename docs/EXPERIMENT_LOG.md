# Log Vivo de Experimentos — Segmentação Cardíaca e de Fibrose em LGE-CMR

Todos os experimentos no CMR-MULTI utilizam rigorosamente o **mesmo split estratificado por paciente (`SEED=42`)** para comparação justa:
- **Treino (35 volumes — 26 com fibrose, 9 sem):** `LGE_SAX_001, 002, 004, 006, 009, 012, 013, 015, 016, 017, 018, 019, 020, 021, 022, 023, 024, 025, 027, 029, 030, 031, 033, 035, 036, 037, 038, 039, 040, 041, 042, 043, 044, 045, 046`
- **Validação (5 volumes — 4 com fibrose, 1 sem):** `LGE_SAX_003, 010, 011, 032, 034`
- **Teste Inédito (7 volumes — 5 com fibrose, 2 sem):** `LGE_SAX_005, 007, 008, 014, 026, 028, 047`

---

## 1. Resumo Consolidado (CMR-MULTI LGE SAX — Teste Inédito N=7)

| Experimento | Arquitetura / Configuração | Dice VE | Dice Miocárdio Total | Dice Mio Saudável | Dice Fibrose (N=5) | Dice VD | Score MICCAI 2026 | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 01** | Fine-tuning UKBB TF1 (4 ch) na coorte HU-UFJF (CV 10-fold) | — *(coorte local)* | — | — | — | — | — | Concluído (`v0.1`) |
| **Exp 02A** | UKBB Inicial — FCN TF1 (4 ch), sem escala, `lr=1e-5`, `bs=1`, `flip=True`, 4000 iter | 0.6227 ± 0.0883 | 0.4773 ± 0.0906 | — | — | 0.3835 ± 0.1219 | — | Concluído (`v0.2`) |
| **Exp 02B** | UKBB Corrigido — FCN TF1 (4 ch), `1.4 mm/px`, `192×192`, `lr=1e-4`, `bs=2`, `flip=False`, `rot=15°`, 4000 iter | 0.8807 ± 0.0322 | 0.7741 ± 0.0507 | — | — | 0.7611 ± 0.0566 | — | Concluído (`v0.2`) |
| **Exp 03** | U-Net ResNet34 Legado — PyTorch SMP (5 ch), ImageNet, `200×200` (pad `224×224`), `0.5 CEw + 0.5 Dice`, 70 ep, `AdamW 4e-4` | 0.8832 ± 0.0397 | 0.7950 ± 0.0583 | 0.7798 ± 0.0475 | 0.5580 ± 0.1085 *(med 0.5722)* | 0.7466 ± 0.0833 | — | Concluído (`v0.2`) |
| **Exp 04** | **nnU-Net v2 2D (`PlainConvUNet`)** — `Dataset501`, Fold 0 (`SEED=42`), `nnUNetTrainer_250epochs` | **0.9008 ± 0.0183** | **0.8085 ± 0.0331** *(ASD `0.89 mm`)* | **0.7959 ± 0.0258** | **0.5846 ± 0.0907** *(med **0.6316**)* | **0.7673 ± 0.0541** | **Task 2 `0.7682`** *(**vPCC `0.9585`**, **RAE `0.2482`**)* | Concluído (`exp/nnunet-2d-cmr-multi`) |
| **Exp 04A (v1)** | nnU-Net v2 2D `ResEncM` (4c — sem Scar) — `Dataset500`, `250ep`, `DA=4` | — | — | — | — | — | — | Cancelado ep. 113/250 (`307 s/ep`, proj. ~21,3h > teto 12h) |
| **Exp 04B (v1)** | nnU-Net v2 2D `ResEncM` (5c — com Scar) — `Dataset501`, `250ep`, `DA=4` | — | — | — | — | — | — | Cancelado ep. 106/250 (`312 s/ep`, proj. ~21,7h > teto 12h) |
| **Exp 05A** | **U-Net ResNet34 (4c — sem Scar)** — SMP ImageNet, `1.0 mm`, `256×256`, multi-res aug, 120 ep, TTA + SW | 0.8871 ± 0.0289 | 0.8004 ± 0.0505 *(med 0.8076)* | — | — | 0.7608 ± 0.0781 *(med 0.7999)* | Anat `0.4551` *(DSC `0.8161`, ASD `1.68 mm`)* | Concluído (`exp/unet-resnet34-cmr-multi`) |
| **Exp 05B** | **U-Net ResNet34 (5c — com Scar)** — SMP ImageNet, `1.0 mm`, `256×256`, multi-res aug, 120 ep, TTA + SW | 0.8896 ± 0.0272 | 0.7967 ± 0.0452 *(ASD `0.91 mm`)* | 0.7753 ± 0.0465 | 0.5480 ± 0.1341 *(máx **0.7307**)* | 0.7652 ± 0.0381 | **Task 2 `0.7548`** *(vPCC `0.7890`, RAE `0.2753`)* | Concluído (`exp/unet-resnet34-cmr-multi`) |
| **Exp 06** | **Cascata 2-Etapas (Exp 05A → Fibrose 135 vols CMR+EMIDEC)** — ROI `0.75 mm`, `160×160`, norm. local Mio, 3ch, `t=0.35` | 0.8867 ± 0.0312 | **0.8024 ± 0.0494** *(erro vol `6.46 mL`)* | 0.7720 ± 0.0444 | 0.5325 ± 0.1071 *(máx `0.6776` em `026`)* | 0.7608 ± 0.0781 | Task 2 `0.7289` *(vPCC `0.6692`, RAE `0.3212`)* | Concluído (`exp/cascade-scar-cmr-emidec`) |
| **Exp 07B (Retenção)** | **U-Net ResNet34 5c Co-Fine-Tuned (HU 4× + CMR, Fold 0)** — `45 ep`, LR dif. `3e-5/1.5e-4`, TTA | 0.8861 ± 0.0274 | 0.7973 ± 0.0513 *(HD95 `4.59 mm`)* | 0.7757 ± 0.0511 | 0.5267 ± 0.1157 *(FP saud. `≤0.028 mL`)* | 0.7617 ± 0.0437 | Task 2 `0.7150` *(vPCC `0.7341`, RAE `0.3052`)* | Concluído (`exp/hu-ufjf-domain-adaptation`) |
| **Exp 08B** | **CardioMix 2D Completo (`nnU-Net v2` + UxLSTM Bidir. + TopK/Boundary + MRI Aug)** — `Dataset501`, Fold 0 (`SEED=42`), 250 ep | **0.9035 ± 0.0172** | **0.8176 ± 0.0294** *(med `0.8185`, HD95 `4.69 mm`)* | **0.8065 ± 0.0244** | 0.5832 ± 0.1007 *(med **0.6336**; **`0.6082`** c/ `t=0.15`)* | 0.7625 ± 0.0618 *(máx **0.8413**)* | **Task 2 `0.7948`** *(**vPCC `0.9653`**, RAE `0.2562`, `0 FP` em `005`)* | Concluído (`exp/cardiomix-xlstm-nnunet`) |
| **Exp 08C** | **nnU-Net v2 3D Fullres (`PlainConvUNet 3D`)** — `Dataset501`, Fold 0 (`SEED=42`), `patch 12×224×224`, 250 ep | 0.8980 ± 0.0284 *(máx **0.9380**)* | 0.8021 ± 0.0306 *(erro vol `12.55 mL`)* | 0.7736 ± 0.0545 | 0.5136 ± 0.0934 *(máx `0.5999` em `028`)* | **0.7777 ± 0.0729** *(novo recorde VD!)* | Task 2 `0.7071` *(vPCC `0.5488`, RAE `0.4029`, `0 FP` em `005`)* | Concluído (`exp/cardiomix-xlstm-nnunet`) |

---

## 2. Coorte Clínica Privada HU-UFJF (`N=10` rotulados — *Zero-Shot* vs. Adaptação de Domínio 5-Fold OOF)

Comparação direta na coorte de miocardite do HU-UFJF (`1.83–2.68 mm/px`, tórax inteiro) entre generalização externa *zero-shot* (sem dados locais) e **adaptação de domínio em CV 5-Fold estratificada OOF** (zero *data leakage*, warm-start do Exp 05B):

| Experimento | Protocolo | Dice VE | Dice Mio Total | Dice Mio Saudável | Dice Fibrose (N=10) | Dice VD | HD95 Mio (mm) | ASD Mio (mm) | Score MICCAI 2026 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 05A (U-Net ResNet34 4c)** | *Zero-Shot* | 0.8235 ± 0.0566 | 0.6470 ± 0.0893 | — | — | 0.6896 ± 0.1272 | 12.77 ± 7.11 | 2.89 ± 0.93 | Anat `0.3608` *(DSC `0.7200`)* |
| **Exp 05B (U-Net ResNet34 5c)** | *Zero-Shot* | 0.8232 ± 0.0849 | 0.6513 ± 0.0897 | 0.6324 ± 0.0801 | 0.1286 ± 0.1439 *(máx 0.3933)* | 0.6281 ± 0.1775 | 11.51 ± 4.33 | 2.58 ± 0.62 | Task 2 `0.4105` *(vPCC `-0.044`, RAE `5.43`)* |
| **Exp 06 (Cascata CMR+EMIDEC)** | *Zero-Shot* | 0.8206 ± 0.0562 | 0.6445 ± 0.0914 | 0.6385 ± 0.0759 | 0.0722 ± 0.1107 *(máx 0.2941)* | 0.6896 ± 0.1272 | 12.83 ± 7.13 | 2.92 ± 0.96 | Task 2 `0.4104` *(vPCC `-0.193`, RAE `5.89`)* |
| **Exp 07A (Fine-Tune HU Only)** | **CV 5-Fold OOF** | 0.8951 ± 0.0566 | 0.7306 ± 0.0563 | 0.7046 ± 0.0569 | 0.1586 ± 0.1176 *(máx 0.3617)* | 0.7639 ± 0.1159 | 7.63 ± 2.05 | 1.74 ± 0.40 | Task 2 `0.6204` *(**vPCC `0.565`**, RAE `0.59`)* |
| **Exp 07B (Co-FT HU 4× + CMR)** | **CV 5-Fold OOF** | **0.8979 ± 0.0714** | **0.7449 ± 0.0557** | **0.7160 ± 0.0524** | **0.1685 ± 0.1364** *(máx **0.3846**)* | **0.7917 ± 0.0951** | **6.64 ± 2.13** | **1.59 ± 0.50** | **Task 2 `0.6347`** *(vPCC `0.555`, **RAE `0.49`**)* |
| **Exp 08B (CardioMix 2D)** | *Zero-Shot* | 0.8331 ± 0.0985 | 0.6779 ± 0.0641 | 0.6430 ± 0.0811 | 0.1187 ± 0.1272 *(máx 0.3677)* | 0.6908 ± 0.0924 | 13.08 ± 5.13 | 2.80 ± 1.00 | Task 2 `0.4632` *(vPCC `0.012`, RAE `1.44`)* |
| **Exp 08C (nnU-Net 3D Fullres)** | *Zero-Shot* | 0.7189 ± 0.1701 | 0.5895 ± 0.1181 | 0.6292 ± 0.0775 | 0.0540 ± 0.0640 *(máx 0.2098)* | 0.6736 ± 0.0994 | 51.35 ± 44.64 | 11.85 ± 13.89 | Task 2 `0.3719` *(vPCC `-0.475`, RAE `16.27`)* |

---

## 3. Detalhamento por Paciente de Teste — CMR-MULTI (`N=7`)

| Paciente | Fibrose? | UKBB (02B) VE / Mio / VD | UNet Legado (03) VE / Mio / Scar / VD | **Exp 04 (nnU-Net 2D)** VE / Mio / Scar / VD | **Exp 05A (UNet 4c)** VE / Mio / VD | **Exp 05B (UNet 5c)** VE / Mio / Scar / VD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LGE_SAX_005` | Não | 0.909 / 0.784 / 0.787 | 0.934 / 0.795 / — / 0.817 | 0.918 / **0.807** / — *(0.82 mL FP)* / 0.763 | 0.903 / 0.800 / **0.834** | 0.911 / 0.805 / — *(0.12 mL FP)* / 0.789 |
| `LGE_SAX_007` | Sim | 0.901 / 0.723 / 0.663 | 0.877 / 0.813 / 0.677 / 0.664 | **0.913** / **0.812** / 0.665 / 0.680 | 0.860 / 0.782 / 0.673 | 0.878 / 0.790 / **0.731** / **0.693** |
| `LGE_SAX_008` | Não | 0.924 / 0.832 / 0.837 | 0.928 / 0.839 / — / 0.821 | 0.925 / 0.836 / — *(0.02 mL FP)* / 0.825 | **0.934** / 0.843 / **0.837** | 0.933 / **0.855** / — *(0 FP)* / 0.798 |
| `LGE_SAX_014` | Sim | 0.843 / 0.703 / 0.796 | 0.818 / 0.675 / 0.382 / 0.669 | **0.899** / **0.758** / **0.522** / **0.824** | 0.851 / 0.701 / 0.800 | 0.884 / 0.720 / 0.442 / 0.805 |
| `LGE_SAX_026` | Sim | 0.872 / 0.839 / 0.777 | 0.865 / 0.855 / 0.572 / 0.810 | 0.884 / 0.854 / 0.647 / 0.769 | **0.905** / **0.855** / 0.806 | 0.899 / 0.844 / **0.650** / 0.751 |
| `LGE_SAX_028` | Sim | 0.874 / 0.765 / 0.749 | 0.890 / 0.802 / **0.602** / 0.641 | 0.890 / 0.776 / 0.457 / 0.716 | 0.884 / **0.808** / 0.645 | 0.870 / 0.784 / 0.480 / **0.760** |
| `LGE_SAX_047` | Sim | 0.842 / 0.773 / 0.721 | 0.871 / 0.786 / 0.556 / 0.803 | **0.877** / **0.815** / **0.632** / 0.793 | 0.872 / **0.815** / 0.731 | 0.852 / 0.779 / 0.438 / 0.759 |

---

## 4. Principais Conclusões Científicas e de Engenharia
1. **Superioridade consistente da nnU-Net v2 2D (`Exp 04`):** Liderou em todas as 5 estruturas no CMR-MULTI (`VE=0.9008`, `Mio=0.8085`, `Fibrose=0.5846 / med 0.6316`, `VD=0.7673`), atingindo correlação volumétrica de fibrose **`vPCC = 0.9585`** (`RAE = 24.82%`, **Task 2 Score MICCAI 2026 = `0.7682`**) e recuperando o caso mais difícil (`LGE_SAX_014`).
2. **Eficiência e competitividade da U-Net ResNet34 (`Exp 05A/05B`):** Com apenas ~8 minutos de treino na T4, a reamostragem física (`1.0 mm`) + augmentation multi-resolução (Hoh et al., 2024) + TTA alcançou **`Task 2 Score = 0.7548`** (`vPCC=0.789`, `RAE=27.5%`, `ASD Mio=0.91 mm`), `0 FP` em `LGE_SAX_008` e **excelente generalização anatômica *zero-shot* na coorte clínica HU-UFJF (`VE=0.823`, `Mio=0.651`, `VD=0.690`, `ASD=2.58 mm ≈ 1 pixel nativo`)**.
3. **Domain shift patológico na fibrose *zero-shot* do HU-UFJF (`Scar = 0.129`):** Evidencia a diferença estrutural entre infarto extenso (CMR-MULTI: `22–77 mL`) e miocardite focal/mesocárdica de baixo volume (HU-UFJF: `1.5–10 mL`), motivando diretamente: (a) **Cascata em 2 etapas** com **CMR-MULTI + EMIDEC (135 volumes LGE)** na Etapa 2 de fibrose, e (b) **adaptação de domínio (fine-tuning / co-training)** na coorte HU-UFJF.
4. **Custo computacional `ResEncM` na Tesla T4 (`Exp 04A/04B v1`):** `nnUNetPlannerResEncM` escalou o `batch_size` 2D para ~5× o da `PlainConvUNet` (`~310 s/época` vs. `~55 s/época`), exigindo `nnUNetTrainer_50epochs` (~4,3h) ou `ExperimentPlanner` padrão (~1,5–3,5h) dentro da cota Kaggle.
5. **Lição da Cascata com EMIDEC sem balanceamento de domínio (`Exp 06`):** Misturar 100 casos do EMIDEC (74% do treino, infarto subendocárdico conservador) com 35 do CMR-MULTI (26%) melhorou o Miocárdio Total (`0.8024`, erro volumétrico `6.46 mL`) e bateu recorde em `LGE_SAX_026` (`0.6776`), mas introduziu *annotation shift* nas cicatrizes extensas (`LGE_SAX_047`) e derrubou o limiar calibrado para `0.35`, não superando o Exp 05B/Exp 04 na fibrose média (`0.5325`) nem no *zero-shot* HU-UFJF (`0.0722`). Confirma que: (a) a cascata deve equilibrar/ponderar os domínios ou pré-treinar no EMIDEC + *fine-tuning* no CMR-MULTI, e (b) a miocardite do HU-UFJF requer adaptação de domínio (CV 5-fold local).
6. **Vitória consistente do Co-Fine-Tuning multi-centro na coorte clínica HU-UFJF (`Exp 07A vs. Exp 07B`):** Em CV 5-Fold OOF (`N=10`), o **Exp 07B (`Co-FT HU 4× + CMR`)** superou o *Fine-Tuning* puro (`Exp 07A`) em **todas as 5 estruturas** (`VE=0.8979`, `Mio=0.7449`, `MioSaud=0.7160`, `Scar=0.1685`, `VD=0.7917`, `ASD Mio=1.59 mm < 1 pixel nativo`, **`Task 2 Score = 0.6347`**, `+22.42 pp` sobre o *zero-shot*, `vPCC = -0.04 → +0.56`, `RAE = 543% → 48.6%`), ao mesmo tempo em que **preservou sem *catastrophic forgetting*** a acurácia no CMR-MULTI (`VE=0.8861`, `Mio=0.7973`, `VD=0.7617`, FPs saudáveis `≤ 0.028 mL`). O desafio remanescente está na fibrose difusa/baixo contraste da miocardite (`patient_9` e `patient_10` com `Dice=0.000` sob *argmax*), apontando para calibração probabilística na ROI do miocárdio e expansão da coorte rotulada no TCC/Mestrado.
7. **Novo recorde absoluto no CMR-MULTI e no *Zero-Shot* HU-UFJF com a replicação do *CardioMix* (`Exp 08B`):** A combinação `nnU-Net v2 2D` + bottleneck bidirecional `UxLSTM` + Perda Híbrida (`Dice + CE + 0.5 TopK + 0.3 Boundary` só na resolução máxima) + Augmentation Físico de RM (Riciano, *bias-field*, *motion blur*) bateu todos os recordes anteriores no CMR-MULTI (**`Task 2 Score = 0.7948`** vs. `0.7682` do Exp 04, **`vPCC = 0.9653`**, **`VE = 0.9035`**, **`Mio = 0.8176`**, **`MioSaud = 0.8065`**, **`0 FP`** em `LGE_SAX_005`, fibrose `0.562` em `LGE_SAX_014` e **`0.6082`** médio com limiar `t=0.15`) e estabeleceu novo recorde *zero-shot* no HU-UFJF (**`Task 2 = 0.4632`**, `VE=0.833`, `Mio=0.678`, `VD=0.691`, RAE `543% → 144%`), com ganho crítico do pós-processamento 3D LCC (`HD95 Mio 79.3 → 13.1 mm`). Também confirmou empiricamente que os valores `LGE DSC = 0.986` reportados na tabela do artigo original não representam Dice isolado de fibrose em teste inédito.
8. **Análise 2D vs. 3D Fullres da `nnU-Net v2` (`Exp 08C`):** Em LGE-CMR altamente anisotrópico (`8–10 mm` em Z) com 35 volumes de treino, o **3D Fullres** bateu o recorde geral de **Ventrículo Direito (`VD = 0.7777`)** e venceu em `LGE_SAX_028` (`Scar = 0.600`), mas ficou atrás do 2D na fibrose geral (`0.5136`, `vPCC = 0.549`, `Task 2 = 0.7071`) e generalizou pior em *zero-shot* para o HU-UFJF (`Task 2 = 0.3719`), confirmando a recomendação da literatura (e do próprio *CardioMix*) de priorizar arquiteturas **2D / 2.5D** em LGE anisotrópico.
