# Decision Tree e Inducao de Regras para Previsao de Insolvencia

Projeto da disciplina Data Analytics para comparar dois modelos de classificacao aplicados a previsao de insolvencia empresarial:

1. Decision Tree
2. Inducao de Regras extraida da arvore de decisao

A variavel dependente e `CLASS_Y`, em que `1` indica empresa insolvente/concordataria e `0` indica empresa solvente. A classe positiva do problema e `CLASS_Y = 1`.

## Estrutura

```text
code/
  prepare_data.py
  decision_tree_model.py
  rule_induction_model.py
  compare_models.py
data/
  bruto/
  fonte/
  processed/
  outputs/
Enunciado_Aulas/
requirements.txt
relatorio_final.md
```

## Como preparar o ambiente com uv

No Windows, a partir da raiz do projeto:

```powershell
uv venv
uv pip install -r requirements.txt
```

Depois, rode os scripts usando o Python da `.venv`:

```powershell
.\.venv\Scripts\python.exe code\prepare_data.py
```

Em Linux/macOS, o comando equivalente costuma ser:

```bash
.venv/bin/python code/prepare_data.py
```

## Dados de entrada

A planilha original deve estar no caminho:

```text
data/fonte/Aulas09-10_Caso.xlsx
```

Neste projeto, a planilha tambem estava inicialmente em:

```text
data/bruto/Aulas09-10_Caso.xlsx
```

O script `prepare_data.py` copia a planilha de `data/bruto/` para `data/fonte/` caso o arquivo ainda nao exista no destino padrao. A planilha original nao e alterada.

## Ordem recomendada de execucao

1. Preparar as bases de treino e teste:

```powershell
.\.venv\Scripts\python.exe code\prepare_data.py
```

Esse script gera:

```text
data/processed/train_raw.csv
data/processed/test_raw.csv
data/processed/split_summary.txt
```

2. Rodar a Decision Tree:

```powershell
.\.venv\Scripts\python.exe code\decision_tree_model.py
```

3. Rodar a Inducao de Regras:

```powershell
.\.venv\Scripts\python.exe code\rule_induction_model.py
```

4. Comparar os dois modelos:

```powershell
.\.venv\Scripts\python.exe code\compare_models.py
```

## Saidas principais

A Decision Tree salva metricas, matriz de confusao, previsoes, importancia das variaveis, regras textuais, grafico da arvore e resumo em:

```text
data/outputs/decision_tree/
```

A Inducao de Regras salva lista de regras, metricas por regra, previsoes e resumo em:

```text
data/outputs/rules/
```

A comparacao final fica em:

```text
data/outputs/model_comparison/model_comparison_metrics.csv
data/outputs/model_comparison/model_comparison_summary.txt
data/outputs/model_comparison/model_comparison_metrics.png
```

## Observacoes metodologicas

- O split treino/teste e feito apenas em `prepare_data.py`.
- Os scripts dos modelos leem os CSVs ja preparados e nao refazem o split.
- A base nao e padronizada porque Decision Tree e regras nao dependem de escala.
- A classe positiva e insolvencia, entao o recall da classe 1 e especialmente importante: falso negativo significa classificar uma empresa insolvente como solvente.
- As regras foram extraidas da propria arvore escolhida; por isso, o desempenho geral das regras coincide com o desempenho da arvore-base.
- Os resultados devem ser interpretados com cautela, pois a amostra original tem 91 empresas e ha indicios de possiveis outliers fortes.
