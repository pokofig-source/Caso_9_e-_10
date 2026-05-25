from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# Como este script esta dentro da pasta code, a raiz do projeto e a pasta acima.
# A estrutura segue o caso anterior: dados originais em data/fonte e arquivos
# preparados em data/processed.
PROJECT_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_DIR / "data" / "fonte"
LEGACY_SOURCE_DIR = PROJECT_DIR / "data" / "bruto"
INPUT_FILE = SOURCE_DIR / "Aulas09-10_Caso.xlsx"
LEGACY_INPUT_FILE = LEGACY_SOURCE_DIR / "Aulas09-10_Caso.xlsx"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

TARGET_COL = "CLASS_Y"
FEATURE_COLS = ["LS", "GA", "REP_EST", "REP_PC", "EST_CUST", "FORN_VEN"]


def ensure_input_file():
    """Garante que a planilha esteja no padrao data/fonte sem apagar a origem."""
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)

    if INPUT_FILE.exists():
        return

    if LEGACY_INPUT_FILE.exists():
        shutil.copy2(LEGACY_INPUT_FILE, INPUT_FILE)
        print(f"Planilha copiada para a estrutura padrao: {INPUT_FILE}")
        return

    raise FileNotFoundError(
        "Arquivo Excel nao encontrado. Caminhos procurados: "
        f"{INPUT_FILE} e {LEGACY_INPUT_FILE}"
    )


def normalize_column_name(column_name):
    """Padroniza nomes de colunas para facilitar o uso nos modelos."""
    normalized = str(column_name).strip().upper()
    normalized = re.sub(r"\s+", "_", normalized)
    normalized = re.sub(r"[^A-Z0-9_]", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized


def print_initial_diagnostics(df, title):
    """Mostra um retrato simples da base antes de qualquer modelagem."""
    print(f"\n{title}")
    print("-" * len(title))
    print("Colunas:")
    print(list(df.columns))
    print(f"\nQuantidade de linhas e colunas: {df.shape[0]} linhas x {df.shape[1]} colunas")
    print("\nValores faltantes por coluna:")
    print(df.isna().sum())

    if TARGET_COL in df.columns:
        print(f"\nDistribuicao da variavel {TARGET_COL}:")
        print(df[TARGET_COL].value_counts(dropna=False).sort_index())


def standardize_columns(df):
    """Remove espacos e caracteres especiais dos nomes, mantendo nomes curtos."""
    df = df.copy()
    df.columns = [normalize_column_name(col) for col in df.columns]

    # A planilha pode trazer a variavel de estoque/custo como EST_CUST ou EST_CUSTO.
    # Para que os modelos posteriores usem sempre o mesmo nome, preservamos EST_CUST.
    if "EST_CUSTO" in df.columns and "EST_CUST" not in df.columns:
        df = df.rename(columns={"EST_CUSTO": "EST_CUST"})
    elif "EST_CUSTO" in df.columns and "EST_CUST" in df.columns:
        print(
            "\nAviso: as colunas EST_CUST e EST_CUSTO existem. "
            "Vou combinar valores faltantes de EST_CUST com EST_CUSTO e manter apenas EST_CUST."
        )
        df["EST_CUST"] = df["EST_CUST"].combine_first(df["EST_CUSTO"])
        df = df.drop(columns=["EST_CUSTO"])

    return df


def validate_columns(df):
    """Confere se as variaveis necessarias para os modelos estao na base."""
    expected_cols = FEATURE_COLS + [TARGET_COL]
    missing_cols = [col for col in expected_cols if col not in df.columns]

    if missing_cols:
        raise ValueError(
            "A base nao contem todas as colunas esperadas. "
            f"Colunas ausentes: {missing_cols}. "
            f"Colunas encontradas: {list(df.columns)}"
        )


def build_outlier_report(df_features, z_limit=3.0):
    """
    Gera um diagnostico simples de valores extremos.

    A regra usada aqui e apenas descritiva: valores com z-score absoluto maior que
    z_limit sao marcados como possiveis outliers. Nenhuma linha e removida.
    """
    lines = [
        f"Diagnostico simples de possiveis outliers no treino raw (regra: |z-score| > {z_limit}):"
    ]
    outlier_counts = {}

    means = df_features.mean()
    stds = df_features.std(ddof=0).replace(0, np.nan)
    z_scores = (df_features - means) / stds

    for col in df_features.columns:
        extreme_mask = z_scores[col].abs() > z_limit
        extreme_values = df_features.loc[extreme_mask, col]
        outlier_counts[col] = int(extreme_mask.sum())

        if extreme_values.empty:
            lines.append(f"- {col}: nenhum valor acima do limite definido.")
        else:
            top_examples = (
                pd.DataFrame(
                    {
                        "valor": extreme_values,
                        "z_score": z_scores.loc[extreme_mask, col],
                    }
                )
                .assign(abs_z=lambda data: data["z_score"].abs())
                .sort_values("abs_z", ascending=False)
                .head(5)
            )

            examples = "; ".join(
                f"indice {idx}: valor={row.valor:.6g}, z={row.z_score:.2f}"
                for idx, row in top_examples.iterrows()
            )
            lines.append(
                f"- {col}: {len(extreme_values)} possivel(is) outlier(s). Exemplos: {examples}"
            )

    if sum(outlier_counts.values()) == 0:
        observation = "Nao foram encontrados valores com z-score absoluto acima do limite definido no treino."
    else:
        observation = (
            "Ha variaveis com valores muito distantes da media no treino. "
            "Como solicitado, eles foram apenas sinalizados e nao removidos automaticamente."
        )

    return "\n".join(lines), observation


def save_split_summary(train_raw, test_raw, missing_values, outlier_text, outlier_observation):
    """Salva um resumo do split para documentar a preparacao dos dados."""
    summary_path = OUTPUT_DIR / "split_summary.txt"

    train_distribution = train_raw[TARGET_COL].value_counts().sort_index()
    test_distribution = test_raw[TARGET_COL].value_counts().sort_index()
    train_stats = train_raw[FEATURE_COLS].agg(["mean", "std"]).T

    summary = [
        "Resumo da preparacao dos dados",
        "==============================",
        "",
        f"Tamanho do treino: {len(train_raw)} linhas",
        f"Tamanho do teste: {len(test_raw)} linhas",
        "",
        f"Distribuicao das classes no treino ({TARGET_COL}):",
        train_distribution.to_string(),
        "",
        f"Distribuicao das classes no teste ({TARGET_COL}):",
        test_distribution.to_string(),
        "",
        "Valores faltantes apos conversao numerica:",
        missing_values.to_string(),
        "",
        "Medias e desvios padrao das variaveis no treino raw:",
        train_stats.to_string(),
        "",
        "Observacao sobre possiveis outliers:",
        outlier_observation,
        "",
        outlier_text,
        "",
    ]

    summary_path.write_text("\n".join(summary), encoding="utf-8")


def main():
    ensure_input_file()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Leitura da planilha original. O arquivo Excel nao e modificado; todas as
    # transformacoes acontecem em memoria e depois sao salvas como novos CSVs.
    df_original = pd.read_excel(INPUT_FILE)
    print_initial_diagnostics(df_original, "Diagnostico da base original")

    df = standardize_columns(df_original)
    print_initial_diagnostics(df, "Diagnostico apos padronizacao dos nomes")
    validate_columns(df)

    # Mantemos apenas as variaveis que serao usadas como explicativas e a variavel
    # dependente. Isso evita levar colunas auxiliares para os modelos sem querer.
    model_df = df[FEATURE_COLS + [TARGET_COL]].copy()

    # Garante que as variaveis estejam em formato numerico. Caso exista algum texto
    # inesperado em uma coluna contabil, ele vira NaN e aparece nos diagnosticos.
    for col in FEATURE_COLS + [TARGET_COL]:
        model_df[col] = pd.to_numeric(model_df[col], errors="coerce")

    missing_values = model_df.isna().sum()
    print("\nValores faltantes apos conversao numerica:")
    print(missing_values)

    if model_df[TARGET_COL].isna().any():
        raise ValueError(
            f"A coluna {TARGET_COL} contem valores faltantes ou nao numericos. "
            "O split estratificado precisa de uma classe valida para cada empresa."
        )

    if model_df[FEATURE_COLS].isna().any().any():
        raise ValueError(
            "Ha valores faltantes nas variaveis explicativas. "
            "Revise a planilha antes de treinar arvore e regras."
        )

    # X contem os indicadores contabeis que os modelos usarao para tentar prever
    # a situacao da empresa. y contem CLASS_Y, que e aquilo que queremos prever.
    X = model_df[FEATURE_COLS]
    y = model_df[TARGET_COL].astype(int)

    # O split treino/teste separa uma parte dos dados para ajustar os modelos e
    # outra para avaliacao. O mesmo split sera usado na arvore e nas regras.
    #
    # stratify=y preserva, dentro do possivel, a proporcao de empresas solventes e
    # insolventes em treino e teste. Isso e importante em bases pequenas.
    #
    # random_state=42 fixa a aleatoriedade, tornando os resultados reprodutiveis.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=0.70,
        test_size=0.30,
        stratify=y,
        random_state=42,
    )

    train_raw = X_train.copy()
    train_raw[TARGET_COL] = y_train
    test_raw = X_test.copy()
    test_raw[TARGET_COL] = y_test

    outlier_text, outlier_observation = build_outlier_report(train_raw[FEATURE_COLS])
    print("\n" + outlier_text)

    train_raw.to_csv(OUTPUT_DIR / "train_raw.csv", index=False)
    test_raw.to_csv(OUTPUT_DIR / "test_raw.csv", index=False)
    save_split_summary(train_raw, test_raw, missing_values, outlier_text, outlier_observation)

    print("\nPreparacao dos dados concluida. Arquivos salvos em:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
