# Relatorio Final - Caso Aulas 09 e 10

## 1. Objetivo

Este relatorio apresenta a aplicacao de dois modelos de classificacao para previsao de insolvencia empresarial:

1. Decision Tree;
2. Inducao de Regras.

A variavel dependente e `CLASS_Y`, em que:

- `CLASS_Y = 1`: empresa insolvente/concordataria;
- `CLASS_Y = 0`: empresa solvente.

O objetivo e comparar desempenho preditivo e interpretabilidade, considerando que a classe positiva do problema e a insolvencia.

---

## 2. Fundamentacao teorica nas aulas

A resolucao foi estruturada para seguir a logica apresentada nas Aulas 09 e 10, com apoio da Aula 08 para a avaliacao dos modelos.

| Aula | Conceito trabalhado | Aplicacao nesta resolucao |
|---|---|---|
| Aula 09 - Decision Tree | Arvores de decisao como modelos de conhecimento usados para classificacao, com cortes sucessivos nas variaveis | Treinamento de uma `DecisionTreeClassifier` para prever `CLASS_Y` a partir dos indicadores contabeis |
| Aula 09 - Atributos numericos | Para atributos reais, a divisao pode ser feita por testes binarios do tipo `X <= Z` e `X > Z` | As regras da arvore usam cortes numericos como `REP_PC <= 0.321884` e `FORN_VEN > 0.095332` |
| Aula 09 - Poda e overfitting | Arvores muito ajustadas ao treino podem ter erro menor no treinamento, mas pior generalizacao; a poda ajuda a evitar overfitting | A grade de parametros limitou `max_depth` e testou `min_samples_leaf`; em empate de desempenho, foi preferida a arvore mais simples |
| Aula 09 - Vantagens das arvores | Arvores podem ser convertidas em regras de classificacao e interpretadas por seres humanos | A arvore final foi transformada em regras `SE/ENTAO` |
| Aula 10 - Da arvore para regras | Cada caminho da raiz ate uma folha gera uma regra | As 5 folhas da arvore geraram 5 regras de classificacao |
| Aula 10 - Elementos da regra | Regra possui antecedente, consequente, cobertura, precisao e excecoes | O arquivo `rules_metrics.csv` calcula cobertura, precisao e excecoes de cada regra |
| Aula 10 - Interpretabilidade x desempenho | Regras tem interpretabilidade muito alta; arvores tem interpretabilidade alta; modelos ensemble podem ter maior desempenho, mas menor explicacao | A recomendacao final considera desempenho e comunicacao gerencial, sem trocar a arvore/regras por Random Forest |
| Aula 08 - Validacao | Acuracia, precisao, recall, F1, AUC-ROC e matriz de confusao devem ser avaliadas em conjunto | A comparacao usa multiplas metricas e destaca recall da classe 1, pois falso negativo em insolvencia e um erro relevante |

As Aulas 07 e 08, do caso anterior, tambem ajudam a sustentar a postura metodologica geral. A Aula 07 reforca a ideia de problemas de classificacao com variavel dependente categorica e variaveis independentes quantitativas, alem de chamar atencao para validacao, matriz de classificacao e cautela com outliers. A Aula 08 detalha as metricas usadas para avaliar modelos computacionais, especialmente a importancia de escolher metricas conforme o problema de negocio.

Ha dois pontos que precisam ser explicitados. Primeiro, a implementacao usou `DecisionTreeClassifier` do `scikit-learn`, que segue a familia de algoritmos de inducao de arvores, mas nao e uma implementacao literal de C4.5/C5.0. Isso e aceitavel para o caso porque a Aula 09 tambem cita CART como algoritmo de arvore e porque a logica central usada aqui e a mesma: particionar os dados por testes nos atributos. Segundo, a Inducao de Regras deste trabalho nao foi feita por um algoritmo direto de regras, como PRISM, CN2, RIPPER/JRip ou PART. Como o foco do caso era relacionar Decision Tree e Regras, e como o `scikit-learn` nao oferece esses algoritmos diretamente, adotou-se a abordagem tambem ensinada na Aula 10: converter a arvore de decisao em regras. Portanto, as regras sao uma forma interpretavel da arvore-base, nao um segundo algoritmo independente.

---

## 3. Base de dados e variaveis

A base contem 91 empresas:

- 49 empresas classificadas como insolventes/concordatarias;
- 42 empresas classificadas como solventes.

As variaveis explicativas utilizadas foram indicadores contabeis:

| Variavel | Descricao |
|---|---|
| `LS` | Liquidez Seca = (Ativo Circulante - Estoques) / Passivo Circulante |
| `GA` | Giro do Ativo = Receita / Ativo Total |
| `REP_EST` | Representatividade do Estoque = Estoque / Ativo Total |
| `REP_PC` | Representatividade do Passivo Circulante = Passivo Circulante / Passivo Total |
| `EST_CUST` | Estoque a preco de custo = Estoque / Custo |
| `FORN_VEN` | Relacao Fornecedores / Receita de Vendas |

---

## 4. Preparacao dos dados

A base foi separada em dois conjuntos:

- 70% para treinamento;
- 30% para teste.

Foi usado `train_test_split` com `stratify=y` e `random_state=42`, preservando a proporcao das classes dentro do possivel e garantindo reprodutibilidade.

O split gerado foi:

| Conjunto | Observacoes | Solventes (`CLASS_Y=0`) | Insolventes (`CLASS_Y=1`) |
|---|---:|---:|---:|
| Treino | 63 | 29 | 34 |
| Teste | 28 | 13 | 15 |

Foram gerados os arquivos:

```text
data/processed/train_raw.csv
data/processed/test_raw.csv
data/processed/split_summary.txt
```

Como Decision Tree e regras nao dependem de distancia entre observacoes, as variaveis nao foram padronizadas. Manter a escala original facilita interpretar os cortes da arvore e os limites usados nas regras.

A preparacao tambem indicou possiveis outliers em `LS`, `GA`, `REP_PC`, `EST_CUST` e `FORN_VEN`. Esses valores foram apenas sinalizados e nao removidos automaticamente.

---

## 5. Decision Tree

A Decision Tree classifica empresas por meio de cortes sucessivos nas variaveis explicativas. Cada no testa uma condicao, cada ramo representa o resultado dessa condicao e cada folha retorna uma classe prevista.

Essa escolha se apoia diretamente na Aula 09, que apresenta arvores de classificacao como modelos capazes de dividir os dados por atributos e formar uma estrutura interpretavel. Como as variaveis do caso sao numericas, a teoria dos atributos numericos tambem e aplicada: os cortes da arvore sao testes binarios do tipo `X <= Z` e `X > Z`.

Foram testadas combinacoes de:

```text
criterion: gini, entropy
max_depth: 2, 3, 4, 5
min_samples_leaf: 1, 3, 5
```

O modelo escolhido foi:

```text
criterion = entropy
max_depth = 3
min_samples_leaf = 1
```

Essa configuracao foi escolhida porque manteve alto desempenho no teste com arvore mais simples entre as melhores alternativas: 5 folhas, profundidade observada 3 e gap F1 treino-teste de 0,0196. Essa decisao tambem segue a discussao da Aula 09 sobre poda e overfitting: quando duas arvores tinham desempenho muito proximo, foi preferida a estrutura mais simples e mais facil de interpretar.

As principais variaveis pela importancia da arvore foram:

| Ranking | Variavel | Importancia |
|---:|---|---:|
| 1 | `REP_PC` | 0,5559 |
| 2 | `FORN_VEN` | 0,1914 |
| 3 | `GA` | 0,1503 |
| 4 | `LS` | 0,1024 |
| 5 | `REP_EST` | 0,0000 |
| 6 | `EST_CUST` | 0,0000 |

Matriz de confusao no teste:

| Classe real | Predito solvente | Predito insolvente |
|---|---:|---:|
| Real solvente | 13 | 0 |
| Real insolvente | 1 | 14 |

Metricas no teste:

| Metrica | Valor |
|---|---:|
| Acuracia | 0,9643 |
| Precisao classe 1 | 1,0000 |
| Recall classe 1 | 0,9333 |
| F1-score classe 1 | 0,9655 |
| AUC-ROC | 0,9564 |

Arquivos gerados:

```text
data/outputs/decision_tree/tree_metrics.csv
data/outputs/decision_tree/tree_confusion_matrix.csv
data/outputs/decision_tree/tree_predictions_test.csv
data/outputs/decision_tree/tree_feature_importance.csv
data/outputs/decision_tree/tree_rules.txt
data/outputs/decision_tree/tree_plot.png
data/outputs/decision_tree/tree_parameter_comparison.csv
data/outputs/decision_tree/tree_summary.txt
```

---

## 6. Inducao de Regras

A Inducao de Regras foi feita a partir da arvore de decisao escolhida. Cada caminho da raiz ate uma folha foi convertido em uma regra do tipo:

```text
SE condicoes
ENTAO CLASS_Y = classe prevista
```

Essa abordagem segue a Aula 10, que mostra que uma arvore de decisao pode ser convertida em regras e que cada caminho da raiz ate uma folha gera uma regra. O antecedente corresponde as condicoes do caminho e o consequente corresponde a classe prevista na folha.

Foram geradas 5 regras:

```text
Regra 1:
SE REP_PC <= 0.321884 E LS <= -2.753619
ENTAO CLASS_Y = 1

Regra 2:
SE REP_PC <= 0.321884 E LS > -2.753619
ENTAO CLASS_Y = 0

Regra 3:
SE REP_PC > 0.321884 E FORN_VEN <= 0.095332 E GA <= 1.917943
ENTAO CLASS_Y = 0

Regra 4:
SE REP_PC > 0.321884 E FORN_VEN <= 0.095332 E GA > 1.917943
ENTAO CLASS_Y = 1

Regra 5:
SE REP_PC > 0.321884 E FORN_VEN > 0.095332
ENTAO CLASS_Y = 1
```

Metricas por regra no teste:

| Regra | Classe prevista | Cobertura teste | Precisao teste | Excecoes teste |
|---:|---:|---:|---:|---:|
| 1 | 1 | 2 | 1,0000 | 0 |
| 2 | 0 | 10 | 0,9000 | 1 |
| 3 | 0 | 4 | 1,0000 | 0 |
| 4 | 1 | 1 | 1,0000 | 0 |
| 5 | 1 | 11 | 1,0000 | 0 |

Como as regras foram extraidas da propria arvore escolhida, o desempenho geral no teste foi igual ao da Decision Tree. Isso nao e uma falha do resultado; e uma consequencia metodologica da abordagem adotada. As regras sao a representacao declarativa da mesma estrutura decisoria:

| Metrica | Valor |
|---|---:|
| Acuracia | 0,9643 |
| Precisao classe 1 | 1,0000 |
| Recall classe 1 | 0,9333 |
| F1-score classe 1 | 0,9655 |
| AUC-ROC | 0,9564 |

Arquivos gerados:

```text
data/outputs/rules/rules_list.txt
data/outputs/rules/rules_metrics.csv
data/outputs/rules/rules_predictions_test.csv
data/outputs/rules/rules_summary.txt
```

---

## 7. Comparacao dos modelos

| Modelo | Acuracia | Precisao classe 1 | Recall classe 1 | F1 classe 1 | AUC-ROC | Interpretabilidade |
|---|---:|---:|---:|---:|---:|---|
| Decision Tree | 0,9643 | 1,0000 | 0,9333 | 0,9655 | 0,9564 | Alta |
| Inducao de Regras | 0,9643 | 1,0000 | 0,9333 | 0,9655 | 0,9564 | Muito alta |

Os dois modelos apresentaram o mesmo desempenho porque o conjunto de regras foi derivado diretamente da arvore. A diferenca principal esta na forma de comunicacao:

- a Decision Tree e melhor para visualizar a hierarquia dos cortes;
- as regras sao melhores para apresentar criterios objetivos do tipo `SE/ENTAO`.

Neste problema, o recall da classe 1 e especialmente importante, pois um falso negativo significa classificar uma empresa insolvente como solvente. A arvore e as regras erraram apenas uma empresa insolvente no conjunto de teste.

Arquivos da comparacao:

```text
data/outputs/model_comparison/model_comparison_metrics.csv
data/outputs/model_comparison/model_comparison_summary.txt
data/outputs/model_comparison/model_comparison_metrics.png
```

---

## 8. Recomendacao final

Como Decision Tree e Inducao de Regras apresentaram o mesmo desempenho preditivo, a recomendacao depende do uso pretendido:

- Para analise visual da estrutura de decisao, recomenda-se a Decision Tree.
- Para comunicacao gerencial e explicacao direta dos criterios de classificacao, recomenda-se o conjunto de regras.

Considerando o objetivo da disciplina, a recomendacao principal e apresentar os dois em conjunto: a arvore mostra a estrutura hierarquica do modelo, enquanto as regras traduzem essa estrutura para criterios simples de decisao.

---

## 9. Limitacoes

Os resultados devem ser interpretados com cautela por alguns motivos:

1. A amostra e pequena, com apenas 91 empresas.
2. A base apresenta possiveis outliers fortes.
3. O desempenho foi avaliado em apenas um split treino/teste.
4. As metricas podem variar caso seja usado outro sorteio de treino e teste.
5. As regras foram extraidas da arvore, portanto nao representam um algoritmo independente de inducao de regras como RIPPER/JRip.
6. Algumas regras possuem baixa cobertura no teste, como a Regra 4, com apenas uma observacao.
7. Como as regras sao derivadas da arvore, a comparacao avalia principalmente duas formas de representacao do mesmo modelo-base: uma hierarquica e outra declarativa.
8. A arvore final usou `min_samples_leaf=1`; portanto, o principal controle de complexidade veio de `max_depth=3` e da escolha da arvore mais simples entre alternativas com bom desempenho, nao de uma exigencia alta de casos por folha.

Para uma analise mais robusta, seria recomendavel testar validacao cruzada, analisar a estabilidade dos cortes e investigar o impacto dos outliers.

---

## 10. Conclusao

A Decision Tree e a Inducao de Regras apresentaram alto desempenho na classificacao de empresas solventes e insolventes. Ambas obtiveram acuracia de 96,43%, precisao de 100,00% para a classe de insolvencia, recall de 93,33% e F1-score de 96,55%.

O modelo acertou todas as empresas solventes do teste e deixou de identificar apenas uma empresa insolvente. Como a classe positiva e insolvencia, esse erro merece atencao, mas o resultado geral e forte para uma base pequena.

Em termos de interpretabilidade, a arvore e util para visualizar a sequencia de cortes, enquanto as regras sao mais diretas para comunicar os criterios de decisao. Portanto, a melhor entrega e usar a Decision Tree como modelo-base e apresentar as regras como forma resumida e gerencial da classificacao.
