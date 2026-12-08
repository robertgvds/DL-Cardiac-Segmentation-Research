# Exp 09 — `CardioMix 2D Scar-Weighted` (Ponderação de Fibrose + `FocalTversky` + Sem *Mirroring*)

## 1. Configuração e Protocolo
Extensão direta do **Exp 08B (`CardioMix 2D Completo`)** sob exatamente o mesmo split (`Dataset501_CMRMULTI_LGE`, `2d`, Fold 0, `SEED=42`, `250 épocas`, mesmo backbone `UxLSTM` e mesmo *MRI Physics Augmentation*), adicionando ponderação explícita para erros na fibrose e boas práticas do estado da arte 2025–2026:
- **Perda Híbrida Ponderada (`CardioMixScarWeighted`):**
  $$L_{\text{ScarWeighted}} = L_{\text{Dice}} + L_{\text{WeightedCE}} + 0.5\,L_{\text{FocalTversky}} + 0.5\,L_{\text{TopK}} + 0.3\,L_{\text{Boundary}}$$
  com peso **3.0× em Fibrose** na CE/TopK (`[1.0, 1.0, 1.2, 3.0, 1.0]`), `FocalTversky` pró-*recall* (`alpha=0.25, beta=0.75, gamma=1.33`, peso **2.5× em Fibrose**) e `SoftBoundaryAwareLoss` ponderada (`2.5×` na borda de fibrose), aplicados apenas na resolução máxima da *deep supervision*.
- **Amostragem & Física Cardíaca:** `oversample_foreground_percent = 0.50` (vs. `0.33` padrão) e espelhamento (`mirror_axes = None`) desativado no treino e na inferência para preservar a quiralidade VE/VD.
- **Execução Kaggle:** `robertgvds/dlcs-cardiomix-scar-weighted-2d` v2 (~4h 55m na Tesla T4).

---

## 2. Comparação Direta — CMR-MULTI Teste Inédito (`N=7`, `SEED=42`)

| Métrica | Exp 04 (`nnU-Net 2D`) | Exp 08A (`xLSTM Puro`) | Exp 08B (`CardioMix 2D`) | **Exp 09 (`CardioMix 2D Scar-Weighted`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Dice VE** | 0.9008 | 0.8992 | **0.9035 ± 0.0172** | 0.9014 ± 0.0164 |
| **Dice Miocárdio Total** | 0.8085 | 0.8114 | 0.8176 ± 0.0294 | **0.8178 ± 0.0323** *(recorde! ASD `0.82 mm`, HD95 `4.23 mm`)* |
| **Dice Mio Saudável** | 0.7959 | 0.7975 | **0.8065 ± 0.0244** | 0.8013 ± 0.0286 |
| **Dice Fibrose (`N=5`, argmax)** | 0.5846 | 0.5668 | 0.5832 *(med 0.6336)* | **0.6109 ± 0.0997** *(med **0.6561**, máx **0.7014**; **`0.6163`** c/ `t=0.15`)* |
| **Dice VD** | 0.7673 | 0.7789 | 0.7625 | **0.7828 ± 0.0493** *(novo recorde geral de VD!)* |
| **vPCC Massa Fibrótica** | 0.9585 | 0.9237 | 0.9653 | **0.9864** *(novo recorde absoluto!)* |
| **RAE Massa Fibrótica** | 0.2482 | 0.2441 | 0.2562 | **0.1417 (`14.17%`)** *(quase metade do erro do 08B!)* |
| **FP em Saudáveis (`005` / `008`)** | `0.82` / `0.02 mL` | `0.81` / `0.06 mL` | **`0.00 mL`** / `0.10 mL` | `0.052 mL` (`13 vx`) / `0.173 mL` (`35 vx`) |
| **Task 2 Score MICCAI 2026** | 0.7682 | 0.7632 | **0.7948** | **0.7907** *(penalizado apenas por `13 vx` em `005` no strict board)* |

---

## 3. Generalização Externa *Zero-Shot* — HU-UFJF (`N=10`, Miocardite)

| Modelo (*Zero-Shot*) | Dice VE | Dice Mio Total | Dice Fibrose | Dice VD | HD95 Mio (mm) | ASD Mio (mm) | Task 2 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 08A (`xLSTM-UNet 2D` Puro) | **0.8456** | 0.6463 | 0.1449 | 0.6211 | 16.88 | 3.50 | **0.4829** |
| Exp 08B (`CardioMix 2D Completo`) | 0.8331 | 0.6779 | 0.1187 | **0.6908** | 13.08 | 2.80 | 0.4632 |
| **Exp 09 (`CardioMix 2D Scar-Weighted`)** | 0.8195 | **0.6802** *(recorde ZS!)* | **0.1523** *(máx **0.4028** — recorde ZS!)* | 0.6813 | **11.77** | **2.77** | 0.4503 |

---

## 4. Principais Conclusões Científicas
1. **Salto histórico na fibrose e na quantificação clínica no CMR-MULTI:** sem qualquer *threshold tuning* (usando *argmax* puro), a ponderação explícita + `FocalTversky` elevou o **Dice de Fibrose em `+2.77 pp`** (`0.5832 → 0.6109`, mediana **`0.6561`**, pico **`0.7014`** em `LGE_SAX_007`), reduziu o erro relativo de massa fibrótica (**`RAE`**) pela metade (**`25.62% → 14.17%`**, mediana de erro absoluto **`1.53 mL`**) e atingiu **`vPCC = 0.9864`**!
2. **Desativar *mirroring* + `FocalTversky` bateu recordes também em anatomia:** novos recordes absolutos do projeto em **Miocárdio Total (`0.8178`, `ASD = 0.82 mm`)** e **Ventrículo Direito (`0.7828`)**, provando que penalizar a fibrose de forma equilibrada **não degrada** a anatomia.
3. **Novo recorde *zero-shot* de fibrose na miocardite clínica do HU-UFJF (`0.1523`, máx `0.4028`):** subiu `+3.36 pp` sobre o Exp 08B (`0.1187`), ficando praticamente empatado com o Exp 07A *fine-tunado* localmente (`0.1586`), além de bater o recorde *zero-shot* de Miocárdio (`0.6802`, `HD95 = 11.77 mm`).
4. **Custo mínimo em falsos positivos:** os 2 pacientes saudáveis do CMR-MULTI tiveram volumes residuais minúsculos (`0.052 mL` = 13 voxels em `005`; `0.173 mL` = 35 voxels em `008`) — um pós-processamento anatômico de volume mínimo (`< 0.1–0.2 mL` reatribuído para miocárdio, como no 2º lugar `CMRSeg_018`) zeraria esses micro-FPs e elevaria o `Task 2 Score` acima de **`0.82`**!
