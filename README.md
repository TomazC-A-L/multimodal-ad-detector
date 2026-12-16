# Multimodal Youth Ad Detector (Early Fusion: EfficientNet-B7 + BERT)

Framework de classificação binária multimodal para detecção de publicidade (explícita ou velada) em publicações de redes sociais (imagens, carrosséis, vídeos e legendas), baseado na arquitetura **Early Fusion** combinando **EfficientNet-B7** e **BERT**.

## Estrutura do Repositório

* `notebooks/01_pipeline_completo_e_inferencia.ipynb`: Extração de embeddings visuais (`EfficientNet-B7`, até 10 frames por vídeo) e textuais (`bert-base-uncased`), validação cruzada 5-Fold com ponderação de classe (`pos_weight=1.37`), treino definitivo (`modelo_final.pth`) e script de inferência em lote para geração de predições em CSV.
* `notebooks/02_treino_balanceado_5fold.ipynb`: Experimento com balanceamento 1:1 (*undersampling* aleatório para 748 amostras) e validação cruzada estratificada (`StratifiedKFold` 5-Fold).
* `weights/`: Pesos pré-treinados do classificador *Early Fusion* prontos para inferência.

## Resultados (Validação Cruzada 5-Fold)

| Cenário | Amostras | F1-Score Médio | Acurácia Média |
| :--- | :---: | :---: | :---: |
| **Base Balanceada (1:1)** (`02_treino_balanceado_5fold.ipynb`) | 748 | **0.8879 ± 0.0104** | **88.90% ± 1.02%** |
| **Base Completa Ponderada** (`01_pipeline_completo_e_inferencia.ipynb`) | 886 | 0.8779 ± 0.0194 | — |

## Como Usar

1. **Para apenas classificar novos posts (Inferência):**
   * Abra `notebooks/01_pipeline_completo_e_inferencia.ipynb` (localmente ou no Google Colab).
   * Carregue os pesos disponíveis em `weights/`.
   * Na célula de inferência, aponte o diretório de entrada com as mídias/legendas e execute para gerar o `predicoes_publicidade.csv`.

2. **Para treinar em uma nova base de dados:**
   * Prepare um CSV rotulado com os caminhos das mídias, legendas e rótulos binários (`0` / `1`).
   * Execute as células de extração de *embeddings* (`EfficientNet-B7` + `BERT`) e rode o treino no notebook escolhido (`01` para bases desbalanceadas ou `02` para bases balanceadas).
