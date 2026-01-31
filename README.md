# 🍦 Gelato Mágico: Predição de Demanda com Machine Learning & MLOps

Este projeto desenvolve um modelo de regressão preditiva para antecipar as vendas diárias de uma sorveteria com base na temperatura ambiente. A solução utiliza o ecossistema **MLflow** para gerenciar o ciclo de vida do modelo, garantindo reprodutibilidade e rastreabilidade.

## 🎯 Objetivo do Projeto
O objetivo principal é auxiliar a gestão da sorveteria **Gelato Mágico** a otimizar sua produção. Através da predição, é possível:

* **Reduzir desperdícios** de insumos em dias frios.
* **Maximizar lucros** garantindo estoque suficiente em dias de calor intenso.
* **Planejamento de escala**, ajustando o número de funcionários conforme a demanda prevista.

## 🛠️ Tecnologias e Ferramentas
* **Linguagem:** Python 3.14.
* **Machine Learning:** Scikit-Learn (Regressão Linear).
* **MLOps & Rastreamento:** MLflow.
* **Manipulação de Dados:** Pandas e Numpy.
* **Ambiente:** macOS com Ambiente Virtual (`.venv`) e VS Code.

## 📊 Arquitetura e Pipeline
O projeto foi dividido em duas fases principais para simular um ambiente de produção real:

### 1. Fase de Treinamento (`train.py`)
Nesta etapa, o modelo "aprende" a correlação entre temperatura e vendas. Os resultados obtidos foram:

* **R² (Coeficiente de Determinação):** 0.955 (indicando que 95,5% da variação das vendas é explicada pela temperatura).
* **MSE (Erro Quadrático Médio):** 29.27.
* **Registro:** Todos os hiperparâmetros e métricas foram logados no servidor local do MLflow.

### 2. Fase de Inferência/Previsão (`predict.py`)
Um script dedicado que consome o modelo persistido no diretório de artefatos do MLflow. Ele permite que o usuário insira uma temperatura e receba a previsão em tempo real.

> **Exemplo:** Para uma temperatura de 26.0°C, o modelo previu a venda de 78 sorvetes.

## 🧩 Desafios Técnicos e Soluções (Troubleshooting)
Durante o desenvolvimento no macOS, enfrentamos desafios de *Path Resolution* devido à forma como o MLflow organiza os diretórios de experimentos:

* **Desafio:** O script de previsão não localizava os artefatos usando caminhos relativos tradicionais.
* **Solução:** Implementação de carregamento dinâmico via URI nativa do MLflow (`runs:/<run_id>/model`) e uso da biblioteca `os` para mapeamento absoluto de diretórios. Isso garantiu a portabilidade do sistema em diferentes ambientes Unix.

## 🚀 Como Executar este Projeto

### Clone o repositório:
```bash
git clone [https://github.com/seu-usuario/desafio-ml-sorveteria.git](https://github.com/seu-usuario/desafio-ml-sorveteria.git)
cd desafio-ml-sorveteria