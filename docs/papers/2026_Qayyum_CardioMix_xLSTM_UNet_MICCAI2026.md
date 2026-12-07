# Notas de Artigo — CardioMix (MICCAI 2026, CMR-MULTI Challenge)

- **Título:** *CardioMix: A Unified Framework for Multi-Sequence and Multi-View Cardiac MRI Segmentation*
- **Autores:** Abdul Qayyum, Moona Mazher, Steven A. Niederer (Imperial College London / Stanford / UCL)
- **Evento / Posição:** MICCAI 2026 — *Universal Multi-Sequence, Multi-Center, and Multi-View Cardiac MRI Challenge (CMR-MULTI)* — **2º lugar geral (*validation leaderboard*)**.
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
- **Ressalva Metodológica:** os números de LGE (`0.9862` / `0.99999`, idênticos até a 6ª casa entre duas variantes) não correspondem ao Dice isolado de fibrose em teste inédito (que mesmo entre especialistas fica em `0.65–0.78`), indicando saturação de validação ou inclusão de fundo/miocárdio total. A replicação sob nosso protocolo rigoroso (`Exp 08A/08B`, `SEED=42` + HU-UFJF externo) avalia o ganho real sem *leakage*.
