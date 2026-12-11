# Exp 10C — EMIDEC 100 Casos (`CardioMix 3D Fullres Scar-Weighted`, `Dataset502_EMIDEC_LGE`)

## 1. Configuração e Protocolo
Terceira etapa da série controlada no **EMIDEC (`Dataset502_EMIDEC_LGE`, `SEED=42`)**, avaliando o impacto da combinação **arquitetura 3D Fullres (`patch 7×256×256`) + perda ponderada para fibrose (`nnUNetTrainerCardioMixScarWeighted_250epochs`)** sobre exatamente o mesmo pool de 100 casos (`63 treino / 17 val` no Fold 0) e exatamente o **mesmo conjunto de teste inédito fixo (`N=20`: 13 patológicos + 7 normais)** usado nos Exps 10A e 10B:
- **Arquitetura:** `nnU-Net v2 3d_fullres` + bottleneck `UxLSTM` 3D (`7×4×4 = 112` tokens) + `Weighted CE` (`3.0×` MI, `3.5×` MVO) + `FocalTversky` (`alpha=0.25, beta=0.75, gamma=1.33`, `2.5×`) + `TopK/Boundary` ponderados + `oversample_foreground=0.50` + `mirror_axes=None` + *MRI Physics Augmentation* (250 épocas).
- **Execução Google Colab CLI (NVIDIA L4 24 GB):** ~**4h 26m** (`61.3 s/época`, `3.75 / 23.0 GB` VRAM, ~12.4 CU).

---

## 2. Comparação Controlada — EMIDEC Teste Inédito (`N=20`: 13 Patológicos + 7 Normais)

| Métrica 3D (Resolução Nativa) | **Exp 10A (`2D`, 100 casos)** | **Exp 10B (`2D`, 67 patol.)** | **Exp 10C (`3D Scar-Weighted`, 100 casos)** | Diferença (`10C vs 10A`) |
| :--- | :---: | :---: | :---: | :---: |
| **Dice VE (`N=20`)** | 0.9343 ± 0.0230 | 0.9326 ± 0.0193 | **0.9378 ± 0.0177** *(recorde!)* | **`+0.35 pp`** |
| **Dice Miocárdio Total (`N=20`)** | 0.8459 ± 0.0469 | 0.8383 ± 0.0416 | **0.8509 ± 0.0385** *(recorde!)* | **`+0.50 pp`** |
| **HD95 / ASD Miocárdio (`mm`)** | `2.50` / `0.630` | `2.58` / `0.640` | **`2.43` / `0.588`** *(recorde!)* | **`-0.07` / `-0.042 mm`** |
| **Dice Mio Saudável (`N=20`)** | **0.8318 ± 0.0519** | 0.8213 ± 0.0482 | 0.8295 ± 0.0520 | `-0.23 pp` |
| **Dice Infarto MI (`N=13` GT+)** | 0.5384 *(med **0.5847**)* | **0.5395** *(med 0.5834)* | 0.5161 *(med `0.5381`, máx **`0.7585`**)* | `-2.23 pp` |
| **Dice MVO (`N=7` GT+)** | 0.2778 *(med 0.2400)* | **0.3452** *(med **0.5128**)* | 0.1586 *(máx `0.5047`; `0` em `<0.75 mL`)* | `-11.92 pp` |
| **Dice Patologia `MI+MVO` (`N=13`)** | 0.5504 *(med **0.6044**)* | **0.5507** *(med 0.5908)* | 0.5265 *(med `0.5391`; `0.5433` c/ `t=0.15`)* | `-2.39 pp` |
| **vPCC / RAE Massa Patológica** | `0.9096` / `0.2960` | **`0.9187`** / **`0.2921`** | `0.8342` / `0.3954` | `-0.075` / `+9.9 pp` |
| **AVD / AVDR Patologia (`N=20`)** | `4.44 mL` / `3.44%` | **`4.18 mL`** / **`3.33%`** | `5.74 mL` / `4.35%` | `+1.30 mL` / `+0.91 pp` |
| **Board Dice Patologia (`N=20`)** | 0.4578 | 0.3579 | **0.6922** *(raw `0.5922` — recorde!)* | **`+23.44 pp`!** |
| **Board Dice MVO (`N=20`)** | 0.6472 | **0.7208** | 0.6555 | `+0.83 pp` |
| **FP em Normais (`N=7`) — Pós-proc.** | 5/7 (`71.4%`), `0.32 mL` | 7/7 (`100%`), `1.05 mL` | **0/7 (`0.0%`), `0.000 mL`** *(100% especif.!)* | **`-100%` FP!** |
| **FP em Normais (`N=7`) — Raw** | — | — | **2/7 (`28.6%`), `0.027 mL`** (`4 vx` e `5 vx`) | **12× menor que 10A!** |

---

## 3. Transferência *Zero-Shot* Externa (`Exp 10A` vs. `Exp 10C`)

| Coorte Externa (*Zero-Shot*, sem VD) | **Exp 10A (`2D`)** | **Exp 10C (`3D Scar-Weighted`)** | Ganho (`10C - 10A`) |
| :--- | :---: | :---: | :---: |
| **HU-UFJF (`N=10`) — VE / Mio / Fibrose** | `0.7890` / `0.6017` / `0.0567` | **`0.8190` / `0.6404` / `0.0730`** *(máx `0.3059`)* | **`+3.00` / `+3.87` / `+1.63 pp`** |
| **CMR-MULTI (`N=7`) — VE / Mio / Fibrose** | `0.4840` / `0.1251` / `0.0363` | **`0.4885` / `0.2889` / `0.0515`** | **`+0.45` / `+16.38` / `+1.52 pp`** |

---

## 4. Conclusões Científicas
1. **Especificidade clínica perfeita e anatomia recorde no 3D:** O contexto volumétrico 3D (`7×256×256`) derrubou os falsos positivos em corações normais de `0.32 mL` (5/7 no 2D) para **`0.027 mL` no raw (2/7 com apenas 4–5 voxels)** e **`0.000 mL` (0/7 = 100% especificidade)** após o pós-processamento mínimo, elevando o **Board Dice Patologia (`N=20`) de `0.4578` para `0.6922` (`+23.44 pp`)** e batendo recordes de **VE (`0.9378`)**, **Miocárdio (`0.8509`, `HD95 = 2.43 mm`, `ASD = 0.588 mm`)** e generalização *zero-shot* em HU-UFJF e CMR-MULTI.
2. **Trade-off clássico de anisotropia Z (`8–10 mm`) em lesões pequenas:** Apesar da perda *Scar-Weighted*, as convoluções 3D sobre fatias espessas de `10 mm` suavizaram lesões focais que existem em apenas 1–2 fatias (especialmente os 4 MVOs `< 0.75 mL`: `P053, P081, P092, P100`, derrubando MVO de `0.278` para `0.159` e MI de `0.538` para `0.516`, ainda que batendo o recorde individual `0.7585` em `P038`).
3. **Complementaridade direta 2D + 3D:** **2D (`Exp 10A`)** oferece maior sensibilidade em focos finos de 1 fatia (`MI+MVO = 0.550`, `MVO = 0.278`, `vPCC = 0.910`), enquanto **3D (`Exp 10C`)** oferece coerência anatômica superior (`VE = 0.938`, `Mio = 0.851`) e especificidade perfeita em saudáveis (`0/7 FP`, `Board Pat = 0.692`). A fusão (**Ensemble 2D + 3D**) é a rota natural para unir ambos os ganhos no TCC.
