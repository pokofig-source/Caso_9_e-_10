from pathlib import Path
import os


# Como este script esta dentro da pasta code, a raiz do projeto e a pasta acima.
PROJECT_DIR = Path(__file__).resolve().parents[1]

MPL_CONFIG_DIR = PROJECT_DIR / ".matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier


PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
TREE_OUTPUT_DIR = PROJECT_DIR / "data" / "outputs" / "decision_tree"
OUTPUT_DIR = PROJECT_DIR / "data" / "outputs" / "rules"

TARGET_COL = "CLASS_Y"
FEATURE_COLS = ["LS", "GA", "REP_EST", "REP_PC", "EST_CUST", "FORN_VEN"]
POSITIVE_CLASS = 1


def read_prepared_data():
    """Le as bases raw ja preparadas, sem refazer o split treino/teste."""
    train_raw = pd.read_csv(PROCESSED_DIR / "train_raw.csv")
    test_raw = pd.read_csv(PROCESSED_DIR / "test_raw.csv")
    return train_raw, test_raw


def validate_dataframes(train_raw, test_raw):
    """Confere se as bases contem as colunas esperadas."""
    expected_cols = FEATURE_COLS + [TARGET_COL]

    for name, df in {"train_raw": train_raw, "test_raw": test_raw}.items():
        missing_cols = [col for col in expected_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(
                f"A base {name} nao contem todas as colunas esperadas. "
                f"Colunas ausentes: {missing_cols}. Colunas encontradas: {list(df.columns)}"
            )


def split_x_y(train_raw, test_raw):
    """Separa variaveis explicativas e variavel dependente."""
    X_train = train_raw[FEATURE_COLS]
    y_train = train_raw[TARGET_COL].astype(int)
    X_test = test_raw[FEATURE_COLS]
    y_test = test_raw[TARGET_COL].astype(int)
    return X_train, y_train, X_test, y_test


def read_selected_tree_params():
    """Le a configuracao final da arvore escolhida no script anterior."""
    comparison_path = TREE_OUTPUT_DIR / "tree_parameter_comparison.csv"
    if not comparison_path.exists():
        raise FileNotFoundError(
            "Arquivo de comparacao da arvore nao encontrado. "
            "Rode code/decision_tree_model.py antes de rule_induction_model.py."
        )

    comparison = pd.read_csv(comparison_path)
    if "modelo_escolhido" not in comparison.columns:
        raise ValueError(
            "tree_parameter_comparison.csv nao possui a coluna modelo_escolhido."
        )

    selected = comparison[comparison["modelo_escolhido"].astype(bool)]
    if selected.empty:
        raise ValueError("Nenhum modelo marcado como escolhido em tree_parameter_comparison.csv.")

    row = selected.iloc[0]
    return {
        "criterion": str(row["criterion"]),
        "max_depth": int(row["max_depth"]),
        "min_samples_leaf": int(row["min_samples_leaf"]),
    }


def fit_tree_model(X_train, y_train, params):
    """
    Ajusta a mesma arvore usada como base para as regras.

    Uma regra de classificacao possui antecedente e consequente. O antecedente e o
    conjunto de condicoes, como LS <= 0.5. O consequente e a classe prevista, como
    CLASS_Y = 1. Ao extrair cada caminho raiz-folha da arvore, obtemos regras
    diretamente comunicaveis.
    """
    model = DecisionTreeClassifier(random_state=42, **params)
    model.fit(X_train, y_train)
    return model


def get_positive_probabilities(model, X):
    """Retorna a probabilidade estimada para a classe positiva."""
    positive_index = list(model.classes_).index(POSITIVE_CLASS)
    return model.predict_proba(X)[:, positive_index]


def evaluate_predictions(y_true, y_pred, y_proba):
    """Calcula metricas gerais do conjunto de regras."""
    return {
        "acuracia": accuracy_score(y_true, y_pred),
        "precisao_classe_1": precision_score(
            y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0
        ),
        "recall_sensibilidade_classe_1": recall_score(
            y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0
        ),
        "f1_score_classe_1": f1_score(
            y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0
        ),
        "auc_roc": roc_auc_score(y_true, y_proba),
    }


def condition_to_text(condition):
    """Formata uma condicao simples de regra."""
    feature, operator, threshold = condition
    return f"{feature} {operator} {threshold:.6f}"


def path_to_text(path_conditions):
    """Transforma o antecedente em texto legivel."""
    if not path_conditions:
        return "SEM CONDICOES"
    return " E ".join(condition_to_text(condition) for condition in path_conditions)


def extract_rules_from_tree(model):
    """
    Extrai regras dos caminhos raiz-folha.

    Cada caminho da arvore vira uma regra do tipo:
    SE antecedente ENTAO consequente.

    Cobertura mede quantos casos satisfazem o antecedente. Precisao mede a proporcao
    de acertos entre os casos cobertos. Excecoes sao os casos cobertos que nao
    pertencem a classe prevista pela regra.
    """
    tree = model.tree_
    feature_names = np.array(FEATURE_COLS)
    rules = []

    def recurse(node_id, path_conditions):
        left_child = tree.children_left[node_id]
        right_child = tree.children_right[node_id]

        if left_child == right_child:
            class_counts = tree.value[node_id][0]
            predicted_class_index = int(np.argmax(class_counts))
            predicted_class = int(model.classes_[predicted_class_index])
            rules.append(
                {
                    "numero_regra": len(rules) + 1,
                    "leaf_id": int(node_id),
                    "condicoes_lista": list(path_conditions),
                    "condicoes": path_to_text(path_conditions),
                    "classe_prevista": predicted_class,
                    "amostras_treino_folha_modelo": int(tree.n_node_samples[node_id]),
                    "contagem_classe_0_modelo": float(class_counts[0]),
                    "contagem_classe_1_modelo": float(class_counts[1]),
                }
            )
            return

        feature = feature_names[tree.feature[node_id]]
        threshold = float(tree.threshold[node_id])

        recurse(left_child, path_conditions + [(feature, "<=", threshold)])
        recurse(right_child, path_conditions + [(feature, ">", threshold)])

    recurse(0, [])
    return rules


def apply_rule_conditions(X, conditions):
    """Retorna quais observacoes satisfazem todas as condicoes da regra."""
    mask = pd.Series(True, index=X.index)

    for feature, operator, threshold in conditions:
        if operator == "<=":
            mask &= X[feature] <= threshold
        elif operator == ">":
            mask &= X[feature] > threshold
        else:
            raise ValueError(f"Operador de regra desconhecido: {operator}")

    return mask


def compute_rule_metrics(rules, X_train, y_train, X_test, y_test):
    """Calcula cobertura, precisao e excecoes de cada regra em treino e teste."""
    rows = []

    for rule in rules:
        train_mask = apply_rule_conditions(X_train, rule["condicoes_lista"])
        test_mask = apply_rule_conditions(X_test, rule["condicoes_lista"])

        train_covered = int(train_mask.sum())
        test_covered = int(test_mask.sum())

        train_correct = int((y_train[train_mask] == rule["classe_prevista"]).sum())
        test_correct = int((y_test[test_mask] == rule["classe_prevista"]).sum())

        train_precision = train_correct / train_covered if train_covered else np.nan
        test_precision = test_correct / test_covered if test_covered else np.nan
        test_exceptions = test_covered - test_correct

        rows.append(
            {
                "numero_regra": rule["numero_regra"],
                "leaf_id": rule["leaf_id"],
                "condicoes": rule["condicoes"],
                "classe_prevista": rule["classe_prevista"],
                "cobertura_treino": train_covered,
                "precisao_treino": train_precision,
                "cobertura_teste": test_covered,
                "precisao_teste": test_precision,
                "excecoes_teste": test_exceptions,
            }
        )

    return pd.DataFrame(rows)


def build_predictions_table(model, rules, X_test, y_test, y_pred):
    """Cria tabela de previsoes indicando a regra aplicada em cada observacao."""
    leaf_to_rule = {rule["leaf_id"]: rule["numero_regra"] for rule in rules}
    applied_leaf_ids = model.apply(X_test)
    applied_rules = [leaf_to_rule[int(leaf_id)] for leaf_id in applied_leaf_ids]

    predictions = pd.DataFrame({"observacao_teste": np.arange(len(y_test))})
    predictions["y_real"] = y_test.to_numpy()
    predictions["y_pred_rules"] = y_pred
    predictions["erro"] = (predictions["y_real"] != predictions["y_pred_rules"]).astype(int)
    predictions["regra_aplicada"] = applied_rules
    return predictions


def save_rules_list(rules):
    """Salva uma lista textual legivel das regras extraidas."""
    lines = ["Lista de regras extraidas da arvore", "=================================", ""]

    for rule in rules:
        lines.extend(
            [
                f"Regra {rule['numero_regra']}:",
                f"SE {rule['condicoes']}",
                f"ENTAO CLASS_Y = {rule['classe_prevista']}",
                "",
            ]
        )

    (OUTPUT_DIR / "rules_list.txt").write_text("\n".join(lines), encoding="utf-8")


def save_metrics(metrics):
    metrics_df = pd.DataFrame(
        [{"metrica": metric_name, "valor": metric_value} for metric_name, metric_value in metrics.items()]
    )
    return metrics_df


def save_confusion_matrix(cm):
    cm_df = pd.DataFrame(
        cm,
        index=["real_0_solvente", "real_1_insolvente"],
        columns=["pred_0_solvente", "pred_1_insolvente"],
    )
    cm_df.index.name = "classe_real"
    return cm_df


def format_distribution(y):
    distribution = y.value_counts().sort_index()
    return "\n".join(f"- CLASS_Y={class_value}: {count}" for class_value, count in distribution.items())


def build_relevant_rules_text(rules_metrics):
    """Destaca regras com maior cobertura no teste."""
    ranked = rules_metrics.sort_values(
        by=["cobertura_teste", "precisao_teste", "cobertura_treino"],
        ascending=[False, False, False],
    ).head(5)

    lines = []
    for row in ranked.itertuples(index=False):
        precision_text = (
            "sem cobertura no teste"
            if pd.isna(row.precisao_teste)
            else f"precisao teste {row.precisao_teste:.6f}"
        )
        lines.append(
            f"- Regra {row.numero_regra}: classe {row.classe_prevista}; "
            f"cobertura teste {row.cobertura_teste}; {precision_text}; "
            f"condicoes: {row.condicoes}"
        )

    return "\n".join(lines)


def save_summary(
    X_train,
    y_train,
    X_test,
    y_test,
    params,
    rules,
    rules_metrics,
    cm_df,
    metrics_df,
):
    """Salva um resumo textual curto para interpretacao do conjunto de regras."""
    summary_lines = [
        "Resumo - Inducao de Regras",
        "===========================",
        "",
        "Objetivo do modelo:",
        "Classificar empresas como solventes (CLASS_Y=0) ou insolventes/concordatarias (CLASS_Y=1) usando regras extraidas de uma arvore de decisao controlada.",
        "",
        "Explicacao curta sobre inducao de regras:",
        "A inducao de regras transforma caminhos da arvore em criterios do tipo SE condicoes ENTAO classe. Essa forma e util para comunicacao gerencial porque explicita os cortes usados na classificacao.",
        "",
        "Configuracao da arvore-base:",
        f"criterion={params['criterion']}, max_depth={params['max_depth']}, min_samples_leaf={params['min_samples_leaf']}",
        "",
        "Variaveis utilizadas:",
        ", ".join(FEATURE_COLS),
        "",
        f"Tamanho do treino: {len(X_train)} observacoes",
        f"Tamanho do teste: {len(X_test)} observacoes",
        "",
        "Distribuicao das classes no treino:",
        format_distribution(y_train),
        "",
        "Distribuicao das classes no teste:",
        format_distribution(y_test),
        "",
        f"Quantidade de regras geradas: {len(rules)}",
        "",
        "Regras mais relevantes por cobertura no teste:",
        build_relevant_rules_text(rules_metrics),
        "",
        "Metricas por regra:",
        rules_metrics.to_string(index=False),
        "",
        "Matriz de confusao geral das regras:",
        cm_df.to_string(),
        "",
        "Metricas gerais do conjunto de regras:",
        metrics_df.to_string(index=False),
        "",
        "Observacao sobre interpretabilidade:",
        "As regras sao diretamente legiveis como criterios de classificacao. Isso facilita explicar por que uma empresa foi classificada como solvente ou insolvente.",
        "",
        "Observacao sobre risco de regras especificas demais:",
        "Regras com baixa cobertura podem ser instaveis, especialmente em uma amostra pequena. Por isso, cobertura, excecoes e desempenho geral devem ser analisados em conjunto.",
        "",
    ]

    (OUTPUT_DIR / "rules_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")


def print_results(rules_metrics, cm_df, metrics_df):
    print("\nMetricas por regra:")
    print(rules_metrics.to_string(index=False))

    print("\nMatriz de confusao geral das regras:")
    print(cm_df)

    print("\nMetricas gerais:")
    print(metrics_df.to_string(index=False))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_raw, test_raw = read_prepared_data()
    validate_dataframes(train_raw, test_raw)
    X_train, y_train, X_test, y_test = split_x_y(train_raw, test_raw)

    params = read_selected_tree_params()
    model = fit_tree_model(X_train, y_train, params)
    rules = extract_rules_from_tree(model)

    y_pred = model.predict(X_test)
    y_proba = get_positive_probabilities(model, X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    metrics = evaluate_predictions(y_test, y_pred, y_proba)

    rules_metrics = compute_rule_metrics(rules, X_train, y_train, X_test, y_test)
    rules_metrics.to_csv(OUTPUT_DIR / "rules_metrics.csv", index=False)

    predictions = build_predictions_table(model, rules, X_test, y_test, y_pred)
    predictions.to_csv(OUTPUT_DIR / "rules_predictions_test.csv", index=False)

    save_rules_list(rules)
    metrics_df = save_metrics(metrics)
    cm_df = save_confusion_matrix(cm)
    metrics_df.to_csv(OUTPUT_DIR / "rules_metrics_general.csv", index=False)
    cm_df.to_csv(OUTPUT_DIR / "rules_confusion_matrix.csv")

    save_summary(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        params=params,
        rules=rules,
        rules_metrics=rules_metrics,
        cm_df=cm_df,
        metrics_df=metrics_df,
    )

    print_results(rules_metrics, cm_df, metrics_df)
    print("\nInducao de Regras concluida. Arquivos salvos em:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
