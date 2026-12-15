# Exp 10D — CardioMix 2D no EMIDEC-100 com Lesão Unificada (`MI + MVO → 3`, 4 Classes)

## 1. Objetivo Científico
Avaliar de forma 100% controlada contra o **Exp 10A** (`CardioMix 2D EMIDEC-100`, 5 classes com `MI` e `MVO` separados) se fundir as classes patológicas do EMIDEC (`3 = MI` e `4 = MVO` → `3 = Pathology_Scar`) durante o treinamento melhora o **Dice de lesão miocárdica total**, a especificidade em casos normais e a transferência *zero-shot* para o CMR-MULTI e para a coorte clínica do HU-UFJF.

- **Plataforma:** Google Colab Pro (NVIDIA L4 24 GB, ~4h25m, 250 épocas, `61.3 s/época`).
- **Dataset:** `Dataset502_EMIDEC_LGE` (`robertgvds/emidec-lge-sax`, `--mode all_100 --merge-pathology`, 4 classes no treino: `0=Fundo, 1=VE, 2=Mio, 3=Pathology_Scar`).
- **Split (idêntico ao Exp 10A/10C, `SEED=42`):** 64 treino / 16 validação (`Fold 0`) / **20 teste inédito** (`13 patológicos + 7 normais`, máscaras de teste preservadas em 5 classes nativas para avaliação pareada com `Exp 10A/10B/10C`).
- **Arquitetura & Trainer:** `nnUNetTrainerCardioMixBot_250epochs` (`UxLSTM-Bot` + `HybridLoss` + `MRIAugmentor`, `2d`, 250 épocas).

---

## 2. Resultados no Teste Inédito EMIDEC (N=20: 13 Patológicos + 7 Normais)

| Métrica | Exp 10A (2D, 5c Separados) | Exp 10D (2D, 4c Unificado) | Δ (10D vs 10A) | Exp 10C (3D SW, 5c) |
| :--- | :---: | :---: | :---: | :---: |
| **Dice VE** (N=20) | 0.9343 ± 0.0230 | **0.9355 ± 0.0195** | +0.12 pp | 0.9378 ± 0.0226 |
| **Dice Miocárdio Total** (N=20) | **0.8459 ± 0.0469** | 0.8431 ± 0.0462 | -0.28 pp | 0.8509 ± 0.0493 |
| **Dice MI** (N=13) | **0.5384 ± 0.1244** | 0.5235 ± 0.1438 | -1.49 pp | 0.5161 ± 0.1714 |
| **Dice MVO** (N=7) | **0.2778 ± 0.2733** | — (fundido em 3) | N/A | 0.1586 ± 0.2072 |
| **Dice Lesão Combinada (MI+MVO)** (N=13) | **0.5504 ± 0.1313** (med 0.6044) | 0.5401 ± 0.1511 (med 0.5781) | **-1.03 pp** | 0.5382 ± 0.1656 |
| **Dice Lesão Combinada (`t=0.15`)** (N=13) | — | **0.5551** (med 0.5929) | — | 0.5471 |
| **Board Dice Lesão** (N=20, desafio EMIDEC) | 0.4578 | **0.5511** | **+9.33 pp** | 0.6922 |
| **HD95 Miocárdio** (mm) | **2.4966** | 2.5618 | +0.07 mm | 2.4290 |
| **HD95 Lesão** (mm, N=13) | 14.8621 | **12.8431** | **-2.02 mm** | 12.1645 |
| **ASD Lesão** (mm, N=13) | 3.0661 | **2.9560** | -0.11 mm | 2.7568 |
| **AVD Lesão** (mL / % mio, N=20) | 4.44 mL (3.44%) | **4.28 mL (3.26%)** | **-0.16 mL** | 3.92 mL (2.97%) |
| **vPCC Massa Lesão** (N=20) | **0.9096** | 0.9061 | -0.0035 | 0.8966 |
| **RAE Massa Lesão** (N=13) | 0.2960 (29.6%) | **0.2831 (28.3%)** | **-1.3 pp** | 0.2896 (29.0%) |
| **FP em Saudáveis (Pós-proc)** (N=7) | 5/7 (71.4%, 0.316 mL) | **3/7 (42.9%, 0.285 mL)** | **-28.5 pp** | 0/7 (0.0%, 0.000 mL) |

---

## 3. Transferência Zero-Shot (EMIDEC-4c → Domínios Externos)

| Coorte Externa | Exp 10A (5c) | Exp 10D (4c Unificado) | Observação |
| :--- | :---: | :---: | :--- |
| **CMR-MULTI (N=7)** | VE `0.4838` \| Mio `0.1245` \| Scar `0.0359` | **VE `0.6435`** \| **Mio `0.1445`** \| **Scar `0.0452`** | Ganho de `+15.97 pp` no VE; domínio ainda incompatível sem co-treino |
| **HU-UFJF (N=10)** | VE `0.7890` \| Mio `0.6017` \| Scar `0.0567` | VE `0.7860` \| **Mio `0.6063`** \| **Scar `0.0646`** | Ligeiro ganho em Scar (`+0.79 pp`), mas fibrose de miocardite difere do infarto isquêmico |

---

## 4. Conclusão Científica
1. **Por que o Dice puro de lesão caiu ligeiramente (`0.5504 → 0.5401`, `-1.03 pp`) ao unificar MI + MVO?**
   No LGE-CMR, o **MI** é fortemente **hiperintenso (branco)**, enquanto a **MVO** é **hipointensa (núcleo escuro "no-reflow")** cercado por infarto brilhante. Fundir duas assinaturas de intensidade opostas em um único rótulo força a cabeça de segmentação a aprender uma distribuição **bimodal**, perdendo o sinal auxiliar multi-tarefa que ajuda a separar bordas de fibrose do miocárdio escuro saudável.
2. **Onde a unificação ajudou:** Reduziu falsos positivos em casos normais (`5/7 → 3/7`), elevando o **Board Dice de Lesão** (`0.4578 → 0.5511`, `+9.33 pp`), além de reduzir o **HD95 da lesão** (`14.86 → 12.84 mm`) e o **erro volumétrico (AVD/RAE)**.
3. **Recomendação:** Em datasets com anotação separada de MVO (como EMIDEC), **manter 5 classes no treino** preserva a informação clínica da MVO e gera melhor Dice de lesão combinada (`0.5504` vs `0.5401`), podendo somar `MI ∪ MVO` na avaliação. A unificação 4c só se justifica ao harmonizar EMIDEC com datasets sem MVO (CMR-MULTI / HU-UFJF) em futuro treino multi-domínio.
