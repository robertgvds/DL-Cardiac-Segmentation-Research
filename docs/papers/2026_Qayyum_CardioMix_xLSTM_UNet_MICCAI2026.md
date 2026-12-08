# Notas de Artigo — CardioMix (MICCAI 2026, CMR-MULTI Challenge)

> **PDF arquivado localmente (gitignored):** `docs/papers/pdfs/2026_Qayyum_CardioMix_xLSTM_UNet_MICCAI2026.pdf`

- **Título:** *CardioMix: A Unified Framework for Multi-Sequence and Multi-View Cardiac MRI Segmentation*
- **Autores:** Abdul Qayyum, Moona Mazher, Steven A. Niederer (Imperial College London / Stanford / UCL)
- **Evento / Posição:** MICCAI 2026 — *Universal Multi-Sequence, Multi-Center, and Multi-View Cardiac MRI Challenge (CMR-MULTI)* — **2º lugar no *validation leaderboard*** (texto do artigo submetido) e **1º lugar geral no *final hidden test set*** (resultado oficial do desafio).
- **Links Oficiais:** [MICCAI 2026 Open Access (`CMRSeg_026`)](https://papers.miccai.org/miccai-2026-sat/CMRSeg_026.html) | [Repositório Oficial (`RespectKnowledge/CardioMix`)](https://github.com/RespectKnowledge/CardioMix) | [Página do Desafio (`mwm2026.github.io/cmr-multi`)](https://mwm2026.github.io/cmr-multi)
- **Base Arquitetural:** `xLSTM-UNet` (`UxLSTM_Bot` sobre `nnU-Net v2`, Chen et al., 2024, `arXiv:2407.01530`, [`tianrun-chen/xLSTM-UNet-PyTorch`](https://github.com/tianrun-chen/xLSTM-UNet-PyTorch)).

## Arquitetura e Componentes Chave
1. **Modelagem Independente por Sequência/Vista:** 3D para Cine (`SAX`, `2CH`, `4CH`) e variantes **2D e 3D** para LGE (`SAX`, `2CH`, `4CH`, `RAS`) devido à anisotropia do eixo Z.
2. **Bottleneck `UxLSTM` bidirecional (`mLSTM`):** substitui o bottleneck convolucional padrão por modelagem sequencial *forward + reverse* com memória matricial e complexidade linear $O(N)$.
3. **Perda Híbrida Cardíaca (Seção 2.4.2):**
   $$L_{\text{Hybrid}} = L_{\text{Dice}} + L_{\text{CE}} + 0.5\,L_{\text{TopK}} + 0.3\,L_{\text{Boundary}}$$
   com `TopK` e `Boundary` aplicados **exclusivamente na resolução máxima** da *deep supervision*.
4. **Augmentation Físico de RM:** deformação elástica, ruído Riciano, simulação de *bias-field*, *cardiac motion blur*, baixa resolução, *Gaussian blur*, gama, contraste, *structured dropout* e *random intensity clipping*.
5. **Inferência:** *sliding-window* no volume inteiro + filtragem por componentes conexos + restauração ao espaço nativo.

## Resultados Reportados (Tabela 1 — CMR-MULTI Validation) e Ressalva Crítica
- **Task 1 (Cine):** Baseline `0.6075` → xLSTM `0.6820` → +Aug `0.7167` → **+Loss+Aug `0.7671`** (`Cine DSC = 0.9537`, `EF PCC = 0.9752`).
- **Task 2 (LGE):** Baseline `0.5305` → xLSTM `0.9886` → +Aug `0.9893` → +Loss+Aug `0.9893` (`LGE DSC = 0.9862`, `Mass PCC = 0.99999`, `RAE = 0.0073`).
- **Ressalva Metodológica (confirmada no repositório oficial):** os rótulos de `SAX_VAL` (`LGE_SAX_041`–`047`) eram públicos no HuggingFace (`TaipingQu/CMR-MULTI`), e o README oficial de `RespectKnowledge/CardioMix` confirma treino sobre **47 casos de LGE-SAX** (`40 TR + 7 VAL` combinados). Isso explica os números saturados na Tabela 1 (`LGE DSC = 0.9862`, `Mass PCC = 0.99999`, `RAE = 0.0073`, idênticos até a 6ª casa entre duas variantes). Como referência honesta sem *leakage* no mesmo conjunto de validação, o **2º lugar oficial** ([Chen & Peng, `CMRSeg_018`](https://papers.miccai.org/miccai-2026-sat/CMRSeg_018.html), treinando apenas nos 40 `TR` + EMIDEC) obteve **LGE-SAX DSC = `0.7564`**, **LGE Geral = `0.7841`**, **Mass vPCC = `0.7383`** e **Task 2 = `0.7380`**. Apesar do *leakage* na Tabela 1 de validação, o CardioMix venceu o **1º lugar real no teste oculto (`SAX_TST`)** onde não há vazamento. A replicação sob nosso protocolo rigoroso (`Exp 08A/08B`, `SEED=42` + HU-UFJF externo) avalia o ganho real sem *leakage*.
