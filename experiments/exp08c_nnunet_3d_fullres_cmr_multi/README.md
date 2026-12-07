# Exp 08C — `nnU-Net v2 3D Fullres` (`PlainConvUNet 3D`, `Dataset501`)

## 1. Configuração e Protocolo
Análise comparativa **2D vs. 3D Fullres** da **`nnU-Net v2`** (2ª prioridade dos orientadores) no `Dataset501_CMRMULTI_LGE` (5 classes, Fold 0, `SEED=42`, `250 épocas`, `ExperimentPlanner` padrão):
- **Plano 3D gerado automaticamente:** `patch_size = [12, 224, 224]`, `batch_size = 2`, espaçamento `[8.00, 0.63, 0.67] mm`, kernels anisotrópicos `((1,3,3)×3, (3,3,3)×3)`, 6 estágios (`32→320` canais).
- **Execução Kaggle:** `robertgvds/dlcs-nnunet-3d-fullres-funcionando` (**6h 20m** na Tesla T4).

---

## 2. Comparação 2D vs. 3D no CMR-MULTI Teste Inédito (`N=7`, `SEED=42`)

| Métrica | Exp 04 (`nnU-Net v2 2D`) | **Exp 08B (`CardioMix 2D`)** | Exp 08C (`nnU-Net v2 3D Fullres`) |
| :--- | :---: | :---: | :---: |
| **Dice VE** | 0.9008 ± 0.0183 | **0.9035 ± 0.0172** | 0.8980 ± 0.0284 *(máx **0.9380**)* |
| **Dice Miocárdio Total** | 0.8085 ± 0.0331 | **0.8176 ± 0.0294** | 0.8021 ± 0.0306 *(erro vol **12.55 mL**)* |
| **Dice Mio Saudável** | 0.7959 ± 0.0258 | **0.8065 ± 0.0244** | 0.7736 ± 0.0545 |
| **Dice Fibrose (`N=5`, argmax)** | **0.5846 ± 0.0907** | 0.5832 ± 0.1007 *(med **0.6336**)* | 0.5136 ± 0.0934 *(máx `0.5999` em `028`)* |
| **Dice Fibrose (`t=0.15` prob.)** | — | **0.6082** *(med **0.6553**)* | 0.5284 *(med 0.5726)* |
| **Dice VD** | 0.7673 ± 0.0541 | 0.7625 ± 0.0618 | **0.7777 ± 0.0729** *(novo recorde VD!)* |
| **vPCC Massa Fibrótica** | 0.9585 | **0.9653** | 0.5488 |
| **RAE Massa Fibrótica** | **0.2482** | 0.2562 | 0.4029 |
| **FP em Saudáveis (`005` / `008`)** | `0.82` / `0.02 mL` | **`0.00`** / `0.10 mL` | **`0.00`** / `0.82 mL` |
| **Task 2 Score MICCAI 2026** | 0.7682 | **0.7948** | 0.7071 |

---

## 3. Generalização Externa *Zero-Shot* — HU-UFJF (`N=10`)

| Versão | Dice VE | Dice Mio Total | Dice Fibrose | Dice VD | HD95 Mio (mm) | RAE Fibrose | Task 2 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 08C (*Raw*, sem LCC 3D) | 0.6497 | 0.5227 | 0.0408 | 0.5319 | 115.29 | 2086% | 0.3208 |
| **Exp 08C (`3D Fullres` + LCC 3D)** | 0.7189 | 0.5895 | 0.0540 | 0.6736 | 51.35 | 1626% | 0.3719 |
| **Exp 08B (`CardioMix 2D` + LCC 3D)** | **0.8331** | **0.6779** | **0.1187** | **0.6908** | **13.08** | **144%** | **0.4632** |

---

## 4. Conclusões Científicas (2D vs. 3D em LGE-CMR)
1. **Superioridade do 2D em LGE anisotrópico com N=35:** Devido à forte anisotropia no eixo Z (`8–10 mm` vs. `0.6 mm` XY) e ao tamanho amostral reduzido (35 volumes 3D com `bs=2` vs. ~420 fatias 2D com `bs=19`), os modelos **2D** (`Exp 08B: 0.7948`, `Exp 04: 0.7682`) superaram amplamente o **3D Fullres** (`0.7071`) em fibrose e correlação volumétrica (`vPCC 0.965 vs. 0.549`).
2. **Ponto forte específico do 3D Fullres — Ventrículo Direito (`VD = 0.7777`, novo recorde!):** O contexto volumétrico basal-apical do 3D trouxe o melhor Dice de VD de todo o projeto e o melhor desempenho em `LGE_SAX_028` (`Scar = 0.600` vs. `0.417` do 2D), mostrando potencial complementar para *ensemble* 2D+3D apenas no domínio-fonte.
3. **Vulnerabilidade do 3D no *zero-shot* multi-centro (`HU-UFJF Task 2 = 0.3719`):** O 3D ajustou-se ao campo de visão recortado do CMR-MULTI (`200×200`) e generalizou bem pior para o tórax inteiro do HU-UFJF (`1.83–2.68 mm/px`) do que o **CardioMix 2D (`0.4632`)** com *augmentation* físico de RM.
