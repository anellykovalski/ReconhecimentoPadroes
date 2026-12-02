# Classificação de Doenças Foliares na Cana-de-Açúcar com Fusão Multi-Backbone e XAI

Pipeline experimental desenvolvido para classificação multiclasse de doenças foliares na cana-de-açúcar utilizando extração de características com múltiplas arquiteturas pré-treinadas (CNNs e Vision Transformers), comparação entre classificadores, estratégias de fusão (*Early Fusion*, *Late Fusion* e fusão dinâmica ponderada por confiança), visualização de embeddings com **t-SNE** e explicabilidade com **Grad-CAM**.

Este repositório reúne os experimentos e artefatos associados ao trabalho submetido no formato da Trilha Principal do **Computer on the Beach (SBC)**.

---

## Base de Dados

* **Dataset:** [Sugarcane Leaf Image Dataset (`kamlesh11v/sugarcane-leaf-image-dataset`)](https://www.kaggle.com/datasets/kamlesh11v/sugarcane-leaf-image-dataset)
* **Total de amostras:** 6.096 imagens
* **Número de classes:** 10 (*Banded Chlorosis*, *Brown Spot*, *BrownRust*, *Dried Leaves*, *Grassy shoot*, *Healthy Leaves*, *Pokkah Boeng*, *Viral Disease*, *Yellow Leaf* e *smut*)
* **Protocolo de divisão:** *Split* estratificado fixo em **70% treino**, **15% validação** e **15% teste** (`seed = 42`), aplicado antes de qualquer aumento de dados para evitar vazamento entre partições (*data leakage*).

---

## Estrutura do Projeto

```text
.
├── parte1_split.py           # Download da base via kagglehub, inspeção e split estratificado
├── parte2_features.py        # Extração de embeddings (com e sem Data Augmentation)
├── parte3_benchmark.py       # Treinamento de classificadores, estratégias de fusão e métricas
├── parte4_xai_tsne.py        # Geração de gráficos t-SNE, matriz de confusão e Grad-CAM
├── artifacts/                # Artefatos gerados (não versionar arquivos .npz pesados)
│   ├── splits.json
│   ├── benchmark_results.csv
│   ├── tsne_comparison.png
│   ├── confusion_matrix.png
│   └── gradcam_samples.png
├── requirements.txt
└── README.md
```

---

## Metodologia Implementada

1. **Aumento de Dados (*Data Augmentation*):** Aplicado exclusivamente ao conjunto de treino (recorte aleatório com escala, espelhamento horizontal/vertical, rotação de até 25° e variações de brilho, contraste e saturação).
2. **Extração de Características (*Backbones*):**
   * `ResNet-50` (CNN residual clássica)
   * `ConvNeXt-Tiny` (arquitetura convolucional moderna)
   * `Swin-Tiny` (`swin_tiny_patch4_window7_224` — Vision Transformer hierárquico)
3. **Classificadores Avaliados:** `SVM (RBF)`, `MLP`, `Random Forest` e `XGBoost`.
4. **Estratégias de Combinação:**
   * **Early Fusion:** Concatenação dos vetores de características normalizados em L2 dos três *backbones*.
   * **Late Fusion (Weighted Soft Voting):** Combinação das probabilidades previstas ponderada pelo *Macro F1-Score* obtido na validação.
   * **Dynamic Confidence Fusion:** Ponderação adaptativa por amostra baseada na redução da entropia preditiva de cada modelo combinada ao desempenho na validação.
5. **Métricas e Interpretabilidade:** Acurácia, *Macro F1-Score*, Precisão Macro, *Recall* Macro, Coeficiente Kappa de Cohen, Matriz de Confusão, projeção **t-SNE** e mapas de ativação **Grad-CAM**.

---

## Configuração do Ambiente

### 1. Clonar o repositório e criar o ambiente virtual

```bash
git clone <URL_DO_SEU_REPOSITORIO>
cd <NOME_DA_PASTA>

python3 -m venv .venv
source .venv/bin/activate
```

### 2. Instalar as dependências

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Se ainda não tiver um arquivo `requirements.txt`, crie um na raiz do projeto com o conteúdo abaixo e instale em seguida:

```text
torch
torchvision
timm
numpy
pandas
scikit-learn
matplotlib
seaborn
pillow
kagglehub
xgboost
```

```bash
pip install -r requirements.txt
```

### 3. Verificar GPU / CUDA (opcional, recomendado para extração de features)

```bash
python3 -c "import torch; print('CUDA disponível:', torch.cuda.is_available()); print('Dispositivo:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### 4. Configurar credenciais do Kaggle (`kagglehub`)

Para baixar o dataset automaticamente via `kagglehub`, configure sua chave de API do Kaggle em `~/.kaggle/kaggle.json` (com permissão restrita) ou defina as variáveis de ambiente:

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

Alternativamente, via variáveis de ambiente:

```bash
export KAGGLE_USERNAME="seu_usuario_kaggle"
export KAGGLE_KEY="sua_chave_api_kaggle"
```

---

## Como Executar

Execute os scripts sequencialmente a partir da raiz do projeto:

```bash
# 1. Baixar a base e gerar o split estratificado fixo
python parte1_split.py

# 2. Extrair os embeddings dos backbones (sem e com Data Augmentation)
python parte2_features.py

# 3. Avaliar classificadores individuais, fusões e salvar métricas
python parte3_benchmark.py

# 4. Gerar visualizações t-SNE, matriz de confusão e mapas Grad-CAM
python parte4_xai_tsne.py
```

---

## Exemplo de `.gitignore` Recomendado

Para evitar subir arquivos binários grandes de *embeddings* e ambientes virtuais para o Git:

```gitignore
.venv/
__pycache__/
*.pyc
artifacts/*.npz
.ipynb_checkpoints/
```

---

## Autoras

* **Anelly Kovalski Santana**
* **Gabriela Smith Ferreira**