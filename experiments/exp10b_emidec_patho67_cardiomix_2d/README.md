# Exp 10B — EMIDEC Somente 67 Patológicos (`CardioMix 2D`, `Dataset502_EMIDEC_LGE`)

## 1. Configuração e Protocolo
Segunda metade da ablação controlada **`100 casos` (`Exp 10A`) vs. `67 patológicos` (`Exp 10B`)** usando exatamente o mesmo modelo (`CardioMix 2D`: `UxLSTM` + `Dice + CE + 0.5 TopK + 0.3 Boundary` + *MRI Physics Aug*, 250 épocas) e exatamente o **mesmo teste inédito fixo (`N=20`: 13 patológicos + 7 normais)** e os **mesmos 43 patológicos de treino e 11 patológicos de validação no Fold 0**:
- **Diferença única vs. Exp 10A:** exclusão dos casos normais do pool de treino/validação (`43 treino / 11 val` vs. `63 treino / 17 val` no 10A).
- **Execução Google Colab CLI (NVIDIA L4 24 GB):** ~**3h 08m** (`42.4 s/época`, ~8.9 CU).

---

## 2. Comparação Controlada Direta — EMIDEC Teste Inédito (`N=20`: 13 Patológicos + 7 Normais)

| Métrica 3D (Resolução Nativa) | **Exp 10A (`100 casos`)** | **Exp 10B (`67 patológicos`)** | Diferença (`10B - 10A`) |
| :--- | :---: | :---: | :---: |
| **Dice VE (`N=20`)** | **0.9343 ± 0.0230** | 0.9326 ± 0.0193 | `-0.17 pp` |
| **Dice Miocárdio Total (`N=20`)** | **0.8459 ± 0.0469** | 0.8383 ± 0.0416 | `-0.76 pp` |
| **Dice Mio Saudável (`N=20`)** | **0.8318 ± 0.0519** | 0.8213 ± 0.0482 | `-1.05 pp` |
| **Dice Infarto MI (`N=13` GT+)** | 0.5384 *(med **0.5847**)* | **0.5395** *(med 0.5834)* | **`+0.11 pp`** *(empate!)* |
| **Dice MVO (`N=7` GT+)** | 0.2778 *(med 0.2400)* | **0.3452** *(med **0.5128**)* | **`+6.74 pp`** *(único ganho real)* |
| **Dice Patologia Combinada `MI+MVO` (`N=13`)** | 0.5504 *(med **0.6044**)* | **0.5507** *(med 0.5908)* | **`+0.03 pp`** *(empate!)* |
| **vPCC / RAE Massa Patológica** | `0.9096` / `0.2960` | **`0.9187`** / **`0.2921`** | `+0.009` / `-0.4 pp` |
| **AVD / AVDR Patologia (`N=20`)** | `4.44 mL` / `3.44%` | **`4.18 mL`** / **`3.33%`** | `-0.26 mL` / `-0.11 pp` |
| **Board Dice Patologia (`N=20`, inclui normais)** | **0.4578** | 0.3579 | **`-9.99 pp`** *(queda severa!)* |
| **Falsos Positivos em Normais (`N=7`)** | **5/7 (`71.4%`), média `0.32 mL`** (`2` limpos com `0 vx`) | **7/7 (`100.0%`), média `1.05 mL`** (`0` limpos, máx `1.74 mL`) | **`3.3×` mais FP!** |

---

## 3. Veredito Científico (`100 casos` vs. `67 patológicos`)
1. **Manter todos os 100 casos (`Exp 10A`) é claramente superior:** descartar os 33 pacientes normais trouxe ganho nulo em Infarto (`+0.11 pp`) e Patologia Combinada (`+0.03 pp`), degradou Miocárdio Saudável (`-1.05 pp`) e **multiplicou por 3,3× o volume de falsos positivos nos pacientes saudáveis** (`0.32 mL → 1.05 mL`, contaminando **100% (7/7)** dos exames normais).
2. **Ganho isolado em MVO (`+6.74 pp`, mediana `0.240 → 0.513`):** indica que classes ultra-minoritárias se beneficiam de maior frequência de amostragem — o que deve ser resolvido via **ponderação explícita na loss (`Exp 09 Scar-Weighted`) + arquitetura 3D (`Exp 10C`) sobre todos os 100 casos**, e nunca descartando exemplos negativos saudáveis!
