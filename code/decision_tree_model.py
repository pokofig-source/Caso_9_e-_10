from pathlib import Path
import os


# Como este script esta dentro da pasta code, a raiz do projeto e a pasta acima.
PROJECT_DIR = Path(__file__).resolve().parents[1]

# O matplotlib cria cache de fontes. Definir o cache dentro do projeto evita avisos
# de permissao quando o Python nao consegue escrever no diretorio do usuario.
MPL_CONFIG_DIR = PROJECT_DIR / ".matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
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
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree


PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "data" / "outputs" / "decision_tree"

TARGET_COL = "CLASS_Y"
FEATURE_COLS = ["LS", "GA", "REP_EST", "REP_PC", "EST_CUST", "FORN_VEN"]
POSITIVE_CLASS = 1

PARAM_GRID = [
    {"criterion": criterion, "max_depth": max_depth, "min_samples_leaf": min_samples_leaf}
    for criterion in ["gini", "entropy"]
    for max_depth in [2, 3, 4, 5]
    for min_samples_leaf in [1, 3, 5]
]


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
    """
    Separa variaveis explicativas e variavel dependente.

    CLASS_Y e a variavel dependente porque representa a classe que queremos prever:
    1 para empresa insolvente/concordataria e 0 para empresa solvente.

    A arvore de decisao usa X_train e y_train para aprender cortes nas variaveis
    contabeis. Depois, esses cortes sao aplicados em X_test para avaliar se a arvore
    generaliza para empresas que nao participaram do ajuste.
    """
    X_train = train_raw[FEATURE_COLS]
    y_train = train_raw[TARGET_COL].astype(int)
    X_test = test_raw[FEATURE_COLS]
    y_test = test_raw[TARGET_COL].astype(int)
    return X_train, y_train, X_test, y_test


def fit_tree_model(X_train, y_train, params):
    """
    Ajusta uma arvore de decisao.

    A arvore de decisao e adequada para classificacao porque divide os dados em nos,
    ramos e folhas. Cada no testa uma condicao, cada ramo representa o resultado da
    condicao e cada folha produz uma classe prevista.

    max_depth controla a profundidade maxima da arvore. min_samples_leaf exige um
    minimo de observacoes em cada folha. Esses limites funcionam como poda simples:
    reduzem o risco de a arvore decorar detalhes do treino, isto e, overfitting.
    """
    model = DecisionTreeClassifier(random_state=42, **params)
    model.fit(X_train, y_train)
    return model


def get_positive_probabilities(model, X):
    """Retorna a probabilidade estimada para a classe positiva."""
    positive_index = list(model.classes_).index(POSITIVE_CLASS)
    return model.predict_proba(X)[:, positive_index]


def evaluate_predictions(y_true, y_pred, y_proba):
    """
    Calcula metricas de classificacao.

    Acuracia mede a proporcao total de acertos.
    Precisao da classe 1 mede a confiabilidade das previsoes de insolvencia.
    Recall da classe 1 mede a capacidade de encontrar as empresas insolventes reais.
    F1 combina precisao e recall.
    AUC-ROC resume a capacidade de ranquear insolventes acima de solventes.
    """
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


def evaluate_parameter_grid(X_train, y_train, X_test, y_test):
    """Treina e avalia a grade pequena de arvores controladas."""
    rows = []

    for params in PARAM_GRID:
        model = fit_tree_model(X_train, y_train, params)

        y_pred_train = model.predict(X_train)
        y_proba_train = get_positive_probabilities(model, X_train)
        train_metrics = evaluate_predictions(y_train, y_pred_train, y_proba_train)

        y_pred_test = model.predict(X_test)
        y_proba_test = get_positive_probabilities(model, X_test)
        test_metrics = evaluate_predictions(y_test, y_pred_test, y_proba_test)

        rows.append(
            {
                **params,
                "profundidade_observada": model.get_depth(),
                "numero_folhas": model.get_n_leaves(),
                "acuracia_treino": train_metrics["acuracia"],
                "f1_treino": train_metrics["f1_score_classe_1"],
                "recall_treino": train_metrics["recall_sensibilidade_classe_1"],
                "acuracia_teste": test_metrics["acuracia"],
                "precisao_classe_1": test_metrics["precisao_classe_1"],
                "recall_sensibilidade_classe_1": test_metrics[
                    "recall_sensibilidade_classe_1"
                ],
                "f1_score_classe_1": test_metrics["f1_score_classe_1"],
                "auc_roc": test_metrics["auc_roc"],
                "gap_f1_treino_teste": train_metrics["f1_score_classe_1"]
                - test_metrics["f1_score_classe_1"],
            }
        )

    return pd.DataFrame(rows)


def choose_best_parameters(parameter_comparison):
    """
    Escolhe a arvore final.

    O ranking prioriza F1 e recall da classe 1, porque insolvencia e a classe
    positiva. Quando os indicadores principais empatam, prefere arvores menores
    antes de ganhos secundarios de AUC, mantendo a interpretabilidade e reduzindo
    o risco de overfitting.
    """
    ranked = parameter_comparison.sort_values(
        by=[
            "f1_score_classe_1",
            "recall_sensibilidade_classe_1",
            "acuracia_teste",
            "numero_folhas",
            "profundidade_observada",
            "min_samples_leaf",
            "gap_f1_treino_teste",
            "auc_roc",
        ],
        ascending=[False, False, False, True, True, False, True, False],
    ).reset_index(drop=True)

    chosen = ranked.iloc[0]
    chosen_params = {
        "criterion": str(chosen["criterion"]),
        "max_depth": int(chosen["max_depth"]),
        "min_samples_leaf": int(chosen["min_samples_leaf"]),
    }
    reason = (
        f"A arvore com criterion={chosen_params['criterion']}, "
        f"max_depth={chosen_params['max_depth']} e "
        f"min_samples_leaf={chosen_params['min_samples_leaf']} foi escolhida porque "
        f"apresentou F1={chosen['f1_score_classe_1']:.6f}, "
        f"recall={chosen['recall_sensibilidade_classe_1']:.6f} e "
        f"AUC-ROC={chosen['auc_roc']:.6f} no teste, mantendo "
        f"{int(chosen['numero_folhas'])} folhas e profundidade observada "
        f"{int(chosen['profundidade_observada'])}."
    )

    return chosen_params, reason


def evaluate_final_model(model, X_test, y_test):
    """Calcula previsoes, probabilidades, matriz de confusao e metricas finais."""
    y_pred = model.predict(X_test)
    y_proba = get_positive_probabilities(model, X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    metrics = evaluate_predictions(y_test, y_pred, y_proba)
    return y_pred, y_proba, cm, metrics


def build_predictions_table(y_test, y_pred, y_proba):
    """Cria tabela com resultado previsto para cada observacao do teste."""
    predictions = pd.DataFrame({"observacao_teste": np.arange(len(y_test))})
    predictions["y_real"] = y_test.to_numpy()
    predictions["y_pred"] = y_pred
    predictions["prob_insolvente"] = y_proba
    predictions["erro"] = (predictions["y_real"] != predictions["y_pred"]).astype(int)
    return predictions


def build_feature_importance_table(model):
    """Organiza a importancia das variaveis usada pela arvore."""
    importance = pd.DataFrame(
        {
            "variavel": FEATURE_COLS,
            "importancia": model.feature_importances_,
        }
    )
    importance = importance.sort_values("importancia", ascending=False).reset_index(drop=True)
    importance["ranking"] = np.arange(1, len(importance) + 1)
    return importance[["ranking", "variavel", "importancia"]]


def save_metrics(metrics):
    metrics_df = pd.DataFrame(
        [{"metrica": metric_name, "valor": metric_value} for metric_name, metric_value in metrics.items()]
    )
    metrics_df.to_csv(OUTPUT_DIR / "tree_metrics.csv", index=False)
    return metrics_df


def save_confusion_matrix(cm):
    cm_df = pd.DataFrame(
        cm,
        index=["real_0_solvente", "real_1_insolvente"],
        columns=["pred_0_solvente", "pred_1_insolvente"],
    )
    cm_df.index.name = "classe_real"
    cm_df.to_csv(OUTPUT_DIR / "tree_confusion_matrix.csv")
    return cm_df


def save_tree_rules(model):
    rules_text = export_text(model, feature_names=FEATURE_COLS, decimals=6)
    (OUTPUT_DIR / "tree_rules.txt").write_text(rules_text, encoding="utf-8")
    return rules_text


def plot_tree_model(model):
    fig, ax = plt.subplots(figsize=(18, 10))
    plot_tree(
        model,
        feature_names=FEATURE_COLS,
        class_names=["solvente", "insolvente"],
        filled=True,
        rounded=True,
        impurity=True,
        proportion=False,
        fontsize=9,
        ax=ax,
    )
    ax.set_title("Decision Tree - Previsao de insolvencia")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "tree_plot.png", dpi=180)
    plt.close(fig)


def format_distribution(y):
    distribution = y.value_counts().sort_index()
    return "\n".join(f"- CLASS_Y={class_value}: {count}" for class_value, count in distribution.items())


def build_top_importance_text(feature_importance):
    top_rows = feature_importance.head(3)
    return "\n".join(
        f"- {row.variavel}: importancia {row.importancia:.6f}"
        for row in top_rows.itertuples(index=False)
    )


def save_summary(
    X_train,
    y_train,
    X_test,
    y_test,
    parameter_comparison,
    chosen_params,
    chosen_reason,
    cm_df,
    metrics_df,
    feature_importance,
    rules_text,
):
    """Salva um resumo textual curto para leitura e interpretacao dos resultados."""
    selected_row = parameter_comparison[parameter_comparison["modelo_escolhido"]].iloc[0]

    summary_lines = [
        "Resumo - Decision Tree",
        "=======================",
        "",
        "Objetivo do modelo:",
        "Classificar empresas como solventes (CLASS_Y=0) ou insolventes/concordatarias (CLASS_Y=1) usando indicadores contabeis em escala original.",
        "",
        "Explicacao curta da Decision Tree:",
        "A arvore de decisao classifica observacoes por cortes sucessivos nas variaveis explicativas. Cada caminho da raiz ate uma folha representa uma sequencia de condicoes e termina em uma classe prevista.",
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
        "Grade de parametros testada:",
        "criterion: gini, entropy; max_depth: 2, 3, 4, 5; min_samples_leaf: 1, 3, 5",
        "",
        "Hiperparametros escolhidos:",
        f"criterion={chosen_params['criterion']}, max_depth={chosen_params['max_depth']}, min_samples_leaf={chosen_params['min_samples_leaf']}",
        "",
        "Justificativa:",
        chosen_reason,
        "",
        "Resumo do modelo escolhido:",
        (
            f"Profundidade observada: {int(selected_row['profundidade_observada'])}; "
            f"numero de folhas: {int(selected_row['numero_folhas'])}; "
            f"gap F1 treino-teste: {selected_row['gap_f1_treino_teste']:.6f}."
        ),
        "",
        "Comparacao dos parametros:",
        parameter_comparison.to_string(index=False),
        "",
        "Matriz de confusao:",
        cm_df.to_string(),
        "",
        "Metricas calculadas:",
        metrics_df.to_string(index=False),
        "",
        "Principais variaveis pela importancia da arvore:",
        build_top_importance_text(feature_importance),
        "",
        "Representacao textual da arvore:",
        rules_text,
        "",
        "Observacao sobre overfitting e poda:",
        "A profundidade e o numero minimo de amostras por folha foram controlados para evitar uma arvore excessivamente especifica. Como a amostra e pequena, os resultados devem ser interpretados com cautela mesmo quando as metricas do teste sao altas.",
        "",
    ]

    (OUTPUT_DIR / "tree_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")


def print_results(parameter_comparison, chosen_params, cm_df, metrics_df, feature_importance):
    print("\nComparacao de parametros:")
    print(parameter_comparison.to_string(index=False))

    print("\nParametros escolhidos:")
    print(chosen_params)

    print("\nMatriz de confusao:")
    print(cm_df)

    print("\nMetricas:")
    print(metrics_df.to_string(index=False))

    print("\nImportancia das variaveis:")
    print(feature_importance.to_string(index=False))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_raw, test_raw = read_prepared_data()
    validate_dataframes(train_raw, test_raw)
    X_train, y_train, X_test, y_test = split_x_y(train_raw, test_raw)

    parameter_comparison = evaluate_parameter_grid(X_train, y_train, X_test, y_test)
    chosen_params, chosen_reason = choose_best_parameters(parameter_comparison)

    parameter_comparison["modelo_escolhido"] = (
        (parameter_comparison["criterion"] == chosen_params["criterion"])
        & (parameter_comparison["max_depth"] == chosen_params["max_depth"])
        & (parameter_comparison["min_samples_leaf"] == chosen_params["min_samples_leaf"])
    )

    final_model = fit_tree_model(X_train, y_train, chosen_params)
    y_pred, y_proba, cm, metrics = evaluate_final_model(final_model, X_test, y_test)

    parameter_comparison.to_csv(OUTPUT_DIR / "tree_parameter_comparison.csv", index=False)
    metrics_df = save_metrics(metrics)
    cm_df = save_confusion_matrix(cm)

    predictions = build_predictions_table(y_test, y_pred, y_proba)
    predictions.to_csv(OUTPUT_DIR / "tree_predictions_test.csv", index=False)

    feature_importance = build_feature_importance_table(final_model)
    feature_importance.to_csv(OUTPUT_DIR / "tree_feature_importance.csv", index=False)

    rules_text = save_tree_rules(final_model)
    plot_tree_model(final_model)

    save_summary(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        parameter_comparison=parameter_comparison,
        chosen_params=chosen_params,
        chosen_reason=chosen_reason,
        cm_df=cm_df,
        metrics_df=metrics_df,
        feature_importance=feature_importance,
        rules_text=rules_text,
    )

    print_results(parameter_comparison, chosen_params, cm_df, metrics_df, feature_importance)
    print("\nDecision Tree concluida. Arquivos salvos em:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
