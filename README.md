# 🧠 Tradutor de Legendas com IA de Síntese e Refinamento

## 🎯 Objetivo do Projeto

Este projeto treina um modelo de linguagem para atuar como um **“Pós-Editor” inteligente**.  
O objetivo **não é traduzir do zero** e competir com serviços de tradução bilionários, mas **aprimorá-los**.

A IA aprende a receber uma tradução “rascunho” de uma API externa (como a do Google Translate) e a **refina**, usando múltiplos idiomas de origem como contexto adicional.  
Com isso, ela se torna especialista em capturar nuances que tradutores automáticos geralmente perdem, como:

- 🎭 **Gênero de personagens** (inferindo a partir de idiomas que marcam gênero, como o espanhol)  
- 💬 **Nível de formalidade do diálogo** (identificando se a conversa é casual ou formal)  
- 🇧🇷 **Padrões e estilo do português brasileiro** (usando contrações como “pra” e “tá”, e evitando redundâncias como o uso excessivo de “eu”)

O resultado final é uma IA que transforma uma tradução robótica em uma **tradução humana, natural e contextualmente apropriada**.

---

## ⚙️ Instalação e Configuração

Requer **Python 3.11** (recomendado) e uma **placa de vídeo NVIDIA (GTX/RTX)** para acelerar o treinamento.

### 🧩 Passo 1: Ambiente Virtual

Para evitar conflitos, todo o projeto deve rodar em um ambiente virtual isolado.

```bash
# Navegue até a pasta raiz do projeto
cd multisource_translator

# Crie o ambiente virtual
python -m venv .venv

# Ative o ambiente virtual
# Windows (PowerShell)
.\.venv\Scripts ctivate
```

---

### 📦 Passo 2: Dependências

A instalação é feita em duas etapas para garantir o suporte total à sua placa de vídeo.

#### 1. Instalar PyTorch com Suporte a CUDA (GPU NVIDIA)

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

#### 2. Instalar Todas as Outras Bibliotecas

```bash
pip install -r requirements.txt
```

---

## 🧪 Como Treinar a IA (Fluxo de Trabalho)

Para ensinar a IA, execute os scripts **na ordem numérica** a partir da pasta raiz do projeto.

### 🧰 Etapa 1: Preparação dos Dados de Treino

Coloque suas pastas de legendas (cada uma contendo múltiplos idiomas e a tradução “ouro” em pt-BR) dentro de `data/input/`.

#### 🔹 Sincronizar Legendas (`0_align_subtitles.py`)

Organiza e alinha os arquivos de legenda pelos timestamps, garantindo que cada linha em diferentes idiomas corresponda corretamente.

```bash
python src/0_align_subtitles.py
```

#### 🔹 Criar o Dataset Híbrido (`1_prepare_hybrid_dataset.py`)

Gera os “rascunhos” via API do Google Translate e combina com os outros idiomas para criar o dataset final.  
⚠️ Este passo requer **internet** e pode ser **demorado**.

```bash
python src/1_prepare_hybrid_dataset.py
```

---

### 🧠 Etapa 2: Treinamento (`2_train_model.py`)

Nesta etapa, a IA **aprende** a transformar rascunhos em traduções refinadas.  
O modelo lê cada exemplo, compara com a tradução correta (“ouro”) e ajusta seus parâmetros para reduzir o erro.

```bash
python src/2_train_model.py
```

O modelo final será salvo na pasta **`final_model/`**.

---

## 🚀 Como Usar a IA Pronta

Após o treinamento, sua IA personalizada está pronta para traduzir e refinar legendas automaticamente.

### 🔹 Etapa 1: Preparar os Arquivos

Coloque as pastas com legendas dentro de `data/translate_this/`.  
Cada pasta deve conter as legendas nos idiomas de origem (ex: inglês, espanhol, etc.).

### 🔹 Etapa 2: Executar a Tradução e Refinamento (`3_run_inference_hybrid.py`)

Este script:

1. Obtém a tradução “rascunho” via API do Google  
2. Combina com os outros idiomas de contexto  
3. Envia para sua IA treinada refinar  
4. Gera o arquivo final (`_pt-br_refined.srt` ou `.ass`)

```bash
python src/3_run_inference_hybrid.py
```

O resultado será salvo na mesma pasta de origem.

---

## 🧩 Estrutura do Projeto (Resumo)

```txt
multisource_translator/
│
├── data/
│   ├── input/              # Legendas de treino
│   ├── translate_this/     # Legendas a traduzir/refinar
│   └── output/             # Resultados processados
│
├── src/
│   ├── 0_align_subtitles.py
│   ├── 1_prepare_hybrid_dataset.py
│   ├── 2_train_model.py
│   └── 3_run_inference_hybrid.py
│
├── requirements.txt
└── README.md
```

---

## 💡 Conclusão

Com esse pipeline, você pode criar uma **IA especialista em refinar traduções**, capturando nuances culturais, estilísticas e contextuais — algo que nenhum tradutor automático faz sozinho.
