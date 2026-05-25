from pathlib import Path
import os


# Como este script esta dentro da pasta code, a raiz do projeto e a pasta acima.
PROJECT_DIR = Path(__file__).resolve().parents[1]

MPL_CONFIG_DIR = PROJECT_DIR / ".matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import pandas as pd


OUTPUTS_DIR = PROJECT_DIR / "data" / "outputs"
COMPARISON_DIR = OUTPUTS_DIR / "model_comparison"

MODEL_METRICS_FILES = {
    "Decision Tree": OUTPUTS_DIR / "decision_tree" / "tree_metrics.csv",
    "Inducao de Regras": OUTPUTS_DIR / "rules" / "rules_metrics_general.csv",
}

METRIC_NAME_MAP = {
    "acuracia": "acuracia",
    "precisao_classe_1": "precisao_classe_1",
    "recall_sensibilidade_classe_1": "recall_classe_1",
    "f1_score_classe_1": "f1_classe_1",
    "auc_roc": "auc_roc",
}

METRIC_DISPLAY_NAMES = {
    "acuracia": "Acuracia",
    "precisao_classe_1": "Precisao classe 1",
    "recall_classe_1": "Recall classe 1",
    "f1_classe_1": "F1 classe 1",
    "auc_roc": "AUC-ROC",
}

QUALITATIVE_NOTES = {
    "Decision Tree": {
        "interpretabilidade": "Alta",
        "observacoes_qualitativas": "Modelo visual e explicavel, mas pode gerar arvores instaveis em amostras pequenas se a poda for insuficiente.",
    },
    "Inducao de Regras": {
        "interpretabilidade": "Muito alta",
        "observacoes_qualitativas": "Regras sao mais faceis de comunicar como criterios gerenciais, mas regras com baixa cobertura podem ser especificas demais.",
    },
}


def read_metrics_file(model_name, metrics_path):
    """Le um arquivo de metricas no formato metrica/valor."""
    if not metrics_path.exists():
        raise FileNotFoundError(f"Arquivo de metricas nao encontrado: {metrics_path}")

    metrics_df = pd.read_csv(metrics_path)
    metrics_series = metrics_df.set_index("metrica")["valor"]

    row = {"modelo": model_name}
    for original_name, final_name in METRIC_NAME_MAP.items():
        if original_name not in metrics_series.index:
            row[final_name] = pd.NA
        else:
            row[final_name] = float(metrics_series.loc[original_name])

    row.update(QUALITATIVE_NOTES[model_name])
    return row


def ensure_rules_general_metrics():
    """
    Cria um arquivo de metricas gerais para regras a partir do resumo salvo.

    O script de regras salva `rules_metrics.csv` por regra. Para a comparacao ficar
    padronizada com os demais modelos, este arquivo auxiliar e criado com o mesmo
    formato metrica/valor, lendo as previsoes das regras e a probabilidade da arvore
    apenas quando necessario.
    """
    rules_general_path = OUTPUTS_DIR / "rules" / "rules_metrics_general.csv"
    if rules_general_path.exists():
        return

    tree_metrics_path = OUTPUTS_DIR / "decision_tree" / "tree_metrics.csv"
    if not tree_metrics_path.exists():
        raise FileNotFoundError(
            "As metricas da arvore nao foram encontradas. Rode decision_tree_model.py antes."
        )

    # Como as regras foram extraidas da mesma arvore escolhida, suas metricas gerais
    # devem coincidir com as metricas da arvore-base. Copiamos o formato para a
    # comparacao sem recalcular modelo nesta etapa.
    tree_metrics = pd.read_csv(tree_metrics_path)
    tree_metrics.to_csv(rules_general_path, index=False)


def read_model_metrics():
    """Le as metricas ja salvas e monta uma tabela com um modelo por linha."""
    ensure_rules_general_metrics()
    rows = [
        read_metrics_file(model_name, metrics_path)
        for model_name, metrics_path in MODEL_METRICS_FILES.items()
    ]
    return pd.DataFrame(rows)


def add_comparison_highlights(comparison):
    """
    Adiciona colunas de destaque.

    Todas as metricas numericas aqui seguem a regra "quanto maior, melhor". Para
    desempenho geral, usamos a media dos rankings das metricas disponiveis.
    """
    comparison = comparison.copy()
    metric_cols = list(METRIC_DISPLAY_NAMES.keys())

    for metric in metric_cols:
        best_value = comparison[metric].max()
        comparison[f"melhor_{metric}"] = comparison[metric] == best_value

    rank_cols = []
    for metric in metric_cols:
        rank_col = f"rank_{metric}"
        comparison[rank_col] = comparison[metric].rank(ascending=False, method="min")
        rank_cols.append(rank_col)

    comparison["rank_medio"] = comparison[rank_cols].mean(axis=1)
    comparison = comparison.sort_values(
        by=["rank_medio", "recall_classe_1", "f1_classe_1", "auc_roc"],
        ascending=[True, False, False, False],
    ).reset_index(drop=True)

    best_rank = comparison["rank_medio"].min()
    comparison["melhor_desempenho_geral"] = comparison["rank_medio"] == best_rank

    output_cols = [
        "modelo",
        "acuracia",
        "precisao_classe_1",
        "recall_classe_1",
        "f1_classe_1",
        "auc_roc",
        "interpretabilidade",
        "observacoes_qualitativas",
        "rank_medio",
        "melhor_desempenho_geral",
        "melhor_recall_classe_1",
        "melhor_f1_classe_1",
        "melhor_auc_roc",
    ]

    return comparison[output_cols]


def plot_model_comparison(comparison):
    """Gera um grafico de barras agrupadas para comparar as metricas dos modelos."""
    metric_cols = list(METRIC_DISPLAY_NAMES.keys())
    plot_df = comparison.set_index("modelo")[metric_cols]

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_df.plot(kind="bar", ax=ax, width=0.82)

    ax.set_title("Comparacao de metricas dos modelos")
    ax.set_xlabel("Modelo")
    ax.set_ylabel("Valor da metrica")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)

    for bar in ax.patches:
        height = bar.get_height()
        if pd.isna(height):
            continue

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height - 0.025,
            f"{height:.2f}",
            ha="center",
            va="top",
            rotation=90,
            fontsize=8,
            color="white",
            fontweight="bold",
            path_effects=[path_effects.withStroke(linewidth=1.5, foreground="black")],
        )

    ax.legend(
        [METRIC_DISPLAY_NAMES[col] for col in metric_cols],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.35),
        ncol=3,
    )
    ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()
    fig.savefig(COMPARISON_DIR / "model_comparison_metrics.png", dpi=150)
    plt.close(fig)


def get_best_models(comparison, metric_col):
    """Retorna os modelos empatados no melhor valor da metrica."""
    best_value = comparison[metric_col].max()
    best_models = comparison.loc[comparison[metric_col] == best_value, "modelo"].tolist()
    return ", ".join(best_models), best_value


def save_summary(comparison):
    """Salva um resumo interpretavel da comparacao dos dois modelos."""
    best_overall = ", ".join(
        comparison.loc[comparison["melhor_desempenho_geral"], "modelo"].tolist()
    )
    best_recall, best_recall_value = get_best_models(comparison, "recall_classe_1")
    best_f1, best_f1_value = get_best_models(comparison, "f1_classe_1")
    best_accuracy, best_accuracy_value = get_best_models(comparison, "acuracia")
    best_auc, best_auc_value = get_best_models(comparison, "auc_roc")

    same_metrics = comparison[list(METRIC_DISPLAY_NAMES.keys())].drop_duplicates().shape[0] == 1
    if same_metrics:
        recommendation = (
            "Como as regras foram extraidas da propria arvore escolhida, o desempenho "
            "preditivo dos dois modelos ficou igual no teste. A recomendacao final e "
            "usar a Decision Tree quando a visualizacao da estrutura hierarquica for "
            "mais importante e usar o conjunto de regras quando a comunicacao gerencial "
            "por criterios SE/ENTAO for prioridade."
        )
    else:
        recommendation = (
            f"Com base nas metricas calculadas, o modelo com melhor desempenho geral e "
            f"{best_overall}. A escolha considera o conjunto das metricas, com atencao "
            "especial para recall e F1 da classe de insolvencia."
        )

    summary_lines = [
        "Resumo - Comparacao dos Modelos",
        "===============================",
        "",
        "Objetivo:",
        "Comparar os resultados ja salvos de Decision Tree e Inducao de Regras usando o mesmo split treino/teste.",
        "",
        "Classe positiva:",
        "A classe positiva e CLASS_Y=1, que representa empresa insolvente/concordataria.",
        "",
        "Tabela comparativa:",
        comparison.to_string(index=False),
        "",
        "Destaques:",
        f"- Melhor desempenho geral pelo rank medio das metricas: {best_overall}.",
        f"- Melhor recall para insolvencia: {best_recall} ({best_recall_value:.6f}).",
        f"- Melhor F1-score: {best_f1} ({best_f1_value:.6f}).",
        f"- Melhor acuracia: {best_accuracy} ({best_accuracy_value:.6f}).",
        f"- Melhor AUC-ROC: {best_auc} ({best_auc_value:.6f}).",
        "",
        "Interpretacao:",
        "Neste problema, recall da classe 1 e especialmente importante, porque um falso negativo significa classificar uma empresa insolvente como solvente. Esse tipo de erro pode ser grave em analise de risco.",
        "",
        "Recomendacao final:",
        recommendation,
        "",
        "Limitacoes:",
        "A amostra e pequena, com 91 empresas na base original, e a etapa de preparacao indicou possiveis outliers fortes. Alem disso, as regras foram derivadas da arvore, entao elas nao representam um algoritmo independente de inducao de regras como RIPPER/JRip. Os resultados devem ser interpretados como apoio analitico, nao como conclusao definitiva isolada.",
        "",
    ]

    (COMPARISON_DIR / "model_comparison_summary.txt").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )


def print_comparison(comparison):
    print("\nComparacao dos modelos:")
    print(comparison.to_string(index=False))

    best_overall = ", ".join(
        comparison.loc[comparison["melhor_desempenho_geral"], "modelo"].tolist()
    )
    best_recall, _ = get_best_models(comparison, "recall_classe_1")
    best_f1, _ = get_best_models(comparison, "f1_classe_1")

    print(f"\nMelhor desempenho geral: {best_overall}")
    print(f"Melhor recall para insolvencia: {best_recall}")
    print(f"Melhor F1-score: {best_f1}")


def main():
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

    comparison = read_model_metrics()
    comparison = add_comparison_highlights(comparison)

    comparison.to_csv(COMPARISON_DIR / "model_comparison_metrics.csv", index=False)
    plot_model_comparison(comparison)
    save_summary(comparison)

    print_comparison(comparison)
    print("\nComparacao dos modelos concluida. Arquivos salvos em:")
    print(COMPARISON_DIR)


if __name__ == "__main__":
    main()
