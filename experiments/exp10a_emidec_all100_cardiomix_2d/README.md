# Exp 10A — EMIDEC Todos os 100 Casos (`CardioMix 2D`, `Dataset502_EMIDEC_LGE`)

## 1. Configuração e Protocolo
Benchmark exclusivo na coorte **EMIDEC (`robertgvds/emidec-lge-sax`, 100 volumes = 67 patológicos + 33 normais)** usando exatamente o mesmo modelo vencedor do Exp 08B (`CardioMix 2D`: `UxLSTM` bidirecional + `Dice + CE + 0.5 TopK + 0.3 Boundary` + *MRI Physics Augmentation*, 250 épocas) para comparação controlada contra **Exp 10B** (`pathological_only`) e a literatura 2025–2026:
- **Esquema nativo EMIDEC (5 classes, SEM VD):** `0=Background`, `1=LV`, `2=Myo`, `3=MI_Scar`, `4=MVO`.
- **Split estratificado fixo (`SEED=42`, sem *leakage*):**
  - **Treino + Validação (Fold 0):** `63 treino` (`43 pat + 20 norm`) / `17 validação` (`11 pat + 6 norm`) — pool de `80` casos.
  - **Teste Inédito Fixo (`N=20`):** `13 patológicos` (`13 com MI`, `7 com MVO`) + `7 normais` — **idêntico ao Exp 10B**.
- **Execução Kaggle:** `robertgvds/dlcs-emidec-all100-cardiomix-2d` (~6h 50m na Tesla T4).

---

## 2. Resultados no Teste Inédito EMIDEC (`N=20`: 13 Patológicos + 7 Normais)

| Métrica 3D (Resolução Nativa) | Média ± DP | Mediana | Mín / Máx |
| :--- | :---: | :---: | :---: |
| **Dice VE (`N=20`)** | **0.9343 ± 0.0230** | 0.9383 | 0.8793 / 0.9679 |
| **Dice Miocárdio Total `2\|3\|4` (`N=20`)** | **0.8459 ± 0.0469** | 0.8595 | 0.7479 / 0.9114 |
| **Dice Mio Saudável (`N=20`)** | 0.8318 ± 0.0519 | 0.8505 | 0.7327 / 0.9114 |
| **Dice Infarto MI (`N=13` GT+)** | **0.5384 ± 0.1244** | **0.5847** | 0.3266 / 0.6872 |
| **Dice MVO (`N=7` GT+)** | 0.2778 ± 0.2733 | 0.2400 | 0.0000 / 0.6387 |
| **Dice Patologia Combinada `MI+MVO` (`N=13` GT+)** | **0.5504 ± 0.1313** *(**0.5623** c/ `t=0.15`)* | **0.6044** *(**0.6188** c/ `t=0.15`)* | 0.3247 / 0.6947 |
| **HD95 / ASD Miocárdio Total (mm)** | **2.50 ± 0.91 mm** / **0.63 ± 0.30 mm** | 2.06 / 0.54 mm | — |
| **HD95 / ASD Patologia (mm)** | 14.86 ± 9.05 mm / 3.07 ± 1.79 mm | 13.35 / 2.55 mm | — |
| **AVD / AVDR Patologia (`N=20`)** | **4.44 ± 5.14 mL** / **3.44 ± 3.53%** | **2.31 mL** / **2.37%** | 0.0 / 16.53 mL |
| **vPCC / RAE Massa Patológica** | **vPCC = 0.9096** / **RAE = 0.2960** | RAE med **0.2415** | mín 1.49% |
| **Falsos Positivos em Normais (`N=7`)** | **5/7 casos (71.4%)**, média **0.32 mL** (`0 MVO FP!`) | — | 0.00 / 0.72 mL (`10–34 vx`) |

---

## 3. Transferência *Zero-Shot* EMIDEC → CMR-MULTI & HU-UFJF (`MI|MVO → Scar`)

| Coorte Externa (*Zero-Shot*) | Dice VE | Dice Mio Total | Dice Fibrose | vPCC Scar | RAE Scar |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **HU-UFJF (`N=10`, tórax inteiro — Miocardite)** | **0.7890** | **0.6017** | 0.0567 | +0.1305 | 284% |
| **CMR-MULTI Test (`N=7`, pré-recortado `200×200`)** | 0.4838 | 0.1245 | 0.0359 | +0.2260 | 83% |

---

## 4. Principais Conclusões Científicas
1. **Supera o baseline `2D nnU-Net` da literatura no EMIDEC:** *Schwab et al. (Medical Image Analysis 2025)* reportaram `50.85%` de MI Dice para `2D nnU-Net` no EMIDEC vs. `72.95%` (`3D nnU-Net`) e `76.03%` (`EcorC 2D→3D`). Nosso `CardioMix 2D` (1 único fold) atingiu **`53.84%` MI / `55.04%` MI+MVO** (mediana **`60.4%`**, `vPCC = 0.91`, `AVDR = 3.44%`), superando a `2D nnU-Net` em +3–4 pp.
2. **Confirma exatamente o gargalo 2D apontado por *Schwab et al. (2025)*:** sem contexto 3D no eixo Z, a rede 2D gera micro falsos positivos em **5/7 pacientes normais** (`0.32 mL` médios, `10–34` voxels), mostrando que em EMIDEC (100 volumes, infarto focal contíguo em Z) o próximo salto estrutural vem de **3D (`CardioMix 3D`) ou cascata `2D→3D`** (estilo *EcorC*).
3. **Domain Shift e Transferência Negativa de Patologia:** o modelo treinado só em infarto isquêmico (EMIDEC) transferiu razoavelmente a **anatomia** para o HU-UFJF (`VE=0.789, Mio=0.602`, ambos tórax inteiro), mas falhou na fibrose difusa da miocardite (`0.057`) e sofreu severo *domain shift* de FOV no CMR-MULTI pré-recortado (`VE=0.484, Mio=0.125`).
