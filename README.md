# Multimodal Youth Ad Detector (Early Fusion: EfficientNet-B7 + BERT)

Framework de classificação binária multimodal para detecção de publicidade (explícita ou velada) em publicações de redes sociais (imagens, carrosséis, vídeos e legendas), baseado na arquitetura **Early Fusion** combinando **EfficientNet-B7** e **BERT**.

## Estrutura do Repositório

* `notebooks/01_pipeline_completo_e_inferencia.ipynb`: Extração de embeddings visuais (`EfficientNet-B7`, até 10 frames por vídeo) e textuais (`bert-base-uncased`), validação cruzada 5-Fold com ponderação de classe (`pos_weight=1.37`), treino definitivo (`modelo_final.pth`) e script de inferência em lote para geração de predições em CSV.
* `notebooks/02_treino_balanceado_5fold.ipynb`: Experimento com balanceamento 1:1 (*undersampling* aleatório para 748 amostras) e validação cruzada estratificada (`StratifiedKFold` 5-Fold).
* `weights/`: Pesos pré-treinados do classificador *Early Fusion* prontos para inferência.
* `results/`: Métricas consolidadas (`metricas_cv.json`) e predições *out-of-fold* anonimizadas (`predicoes_oof.csv`, contendo apenas `ID`, `fold`, `y_true`, `y_prob` e `y_pred`).
* `assets/`: Figuras de avaliação *out-of-fold*, curvas de treinamento e gráficos de análise de inferência e frames.

## Resultados (Validação Cruzada 5-Fold)

| Cenário | Amostras | F1-Score Médio | Acurácia Média |
| :--- | :---: | :---: | :---: |
| **Base Balanceada (1:1)** (`02_treino_balanceado_5fold.ipynb`) | 748 | **0.8879 ± 0.0104** | **88.90% ± 1.02%** |
| **Base Completa Ponderada** (`01_pipeline_completo_e_inferencia.ipynb`) | 886 | 0.8779 ± 0.0194 | — |
| **Reprodução OOF — Base Completa Ponderada** (`results/metricas_cv.json`) | 886 | 0.8773 ± 0.0157 | **89.73% ± 1.25%** |

### Avaliação Out-of-Fold (`n = 886`, desbalanceado com `pos_weight=1.37`)

Reprodução com validação cruzada estratificada em 5 folds sobre toda a base anotada (**374** publicidade / 42.21% e **512** não publicidade / 57.79%), usando `BCEWithLogitsLoss` ponderada por fold (`pos_weight` ≈ `512 / 374 = 1.37`). Os arquivos brutos estão em [`results/metricas_cv.json`](results/metricas_cv.json) e [`results/predicoes_oof.csv`](results/predicoes_oof.csv).

| Métrica | Valor OOF agregado | Média ± DP (5 folds) |
| :--- | :---: | :---: |
| **Acurácia** | **89.73%** | 89.73% ± 1.25% |
| **F1-Score (classe positiva)** | **0.8775** | 0.8773 ± 0.0157 |
| **Precision** | **88.35%** | 88.68% ± 3.83% |
| **Recall** | **87.17%** | 87.16% ± 4.54% |
| **ROC-AUC** | **0.9501** | 0.9529 ± 0.0126 |
| **PR-AUC (Average Precision)** | **0.9431** | 0.9458 ± 0.0160 |
| **F1 Macro** | **0.8945** | — |
| **MCC** | **0.7891** | — |
| **Log Loss / Brier Score** | **0.2784 / 0.0835** | — |

#### Detalhamento por Fold (OOF)

| Fold | Amostras (`n`) | Melhor Época | Acurácia | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 178 | 10 | 88.76% | 83.13% | 92.00% | 0.8734 | 0.9631 | 0.9563 |
| 2 | 177 | 9 | 88.70% | 92.31% | 80.00% | 0.8571 | 0.9288 | 0.9153 |
| 3 | 177 | 10 | 92.09% | 91.78% | 89.33% | 0.9054 | 0.9622 | 0.9606 |
| 4 | 177 | 12 | 89.27% | 85.00% | 90.67% | 0.8774 | 0.9567 | 0.9492 |
| 5 | 177 | 6 | 89.83% | 91.18% | 83.78% | 0.8732 | 0.9537 | 0.9473 |

> **Nota metodológica:** em cada fold foi selecionado o checkpoint de maior F1 na validação (`best_epoch` entre 6 e 12). Os desvios padrão utilizam `ddof=0`, consistentes com `results/metricas_cv.json`. Em época fixa (entre as épocas 6 e 15), o F1 médio oscila no platô de ~0.858 a ~0.867.

## Visualizações

### Matriz de Confusão (Out-of-Fold, `n = 886`)

![Matriz de Confusão OOF](assets/matriz_confusao_oof.png)

* **Verdadeiros Negativos (VN):** 469 (91.6%) | **Falsos Positivos (FP):** 43 (8.4%)
* **Falsos Negativos (FN):** 48 (12.8%) | **Verdadeiros Positivos (VP):** 326 (87.2%)

### Curvas ROC e Precision-Recall

![Curvas ROC e Precision-Recall](assets/curva_roc_pr.png)

### Dinâmica de Treinamento (5-Fold CV)

![Curva de Loss Treino vs. Validação](assets/curva_loss_epocas.png)

![Evolução do F1-Score por Época](assets/curva_f1_epocas.png)

### Análise de Inferência e Frames

![CV e Inferência](assets/fig_cv_e_inferencia.png)

![Matriz de Transição de Frames](assets/fig_matriz_transicao_frames.png)

![Escores Médios por Frame](assets/fig_escores_medios_frames.png)

## Como Usar

1. **Para apenas classificar novos posts (Inferência):**
   * Abra `notebooks/01_pipeline_completo_e_inferencia.ipynb` (localmente ou no Google Colab).
   * Carregue os pesos disponíveis em `weights/`.
   * Na célula de inferência, aponte o diretório de entrada com as mídias/legendas e execute para gerar o `predicoes_publicidade.csv`.

2. **Para treinar em uma nova base de dados:**
   * Prepare um CSV rotulado com os caminhos das mídias, legendas e rótulos binários (`0` / `1`).
   * Execute as células de extração de *embeddings* (`EfficientNet-B7` + `BERT`) e rode o treino no notebook escolhido (`01` para bases desbalanceadas ou `02` para bases balanceadas).
