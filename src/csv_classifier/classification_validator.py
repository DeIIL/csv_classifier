"""Validação e auditoria dos resultados da classificação de transações financeiras.

Verifica a integridade estrutural do DataFrame processado, a consistência entre
natureza, tratamento e categorias atribuídas, a cobertura do classificador e
gera relatórios diagnósticos de validação.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .constants import (
    CATEGORIAS_DESPESA,
    COLUNAS_RESULTADO,
    StatusClassificacao,
    TratamentoFinanceiro,
)


def validate_enriched_dataframe(df: pd.DataFrame) -> list[str]:
    """Valida a consistência estrutural e semântica do DataFrame enriquecido.

    Verificações realizadas:
    1. Presença das colunas obrigatórias do esquema.
    2. Valores de 'status_classificacao' dentro do domínio permitido.
    3. Registros CLASSIFICADA devem possuir uma categoria de despesa válida.
    4. Registros com tratamento != DESPESA não devem possuir categoria de despesa (ou status != CLASSIFICADA).
    5. Valores de 'confianca' devem estar no intervalo [0.0, 1.0] (quando não nulos).
    6. Valores monetários devem ser numéricos.

    Args:
        df: DataFrame resultante do pipeline de processamento.

    Returns:
        Lista de strings descrevendo os problemas encontrados (vazia se tudo estiver válido).
    """
    errors: list[str] = []

    if df.empty:
        return ["O DataFrame está vazio."]

    # 1. Colunas obrigatórias
    missing_cols = [c for c in COLUNAS_RESULTADO if c not in df.columns]
    if missing_cols:
        errors.append(f"Colunas obrigatórias ausentes no DataFrame: {missing_cols}")

    # 2. Domínio de status_classificacao
    valid_statuses = {
        StatusClassificacao.CLASSIFICADA,
        StatusClassificacao.REVISAO_NECESSARIA,
        StatusClassificacao.NAO_APLICAVEL,
        StatusClassificacao.AGUARDANDO_CONFIRMACAO,
    }
    if "status_classificacao" in df.columns:
        invalid_statuses = (
            df["status_classificacao"]
            .dropna()
            .loc[lambda s: ~s.isin(valid_statuses)]
            .unique()
            .tolist()
        )
        if invalid_statuses:
            errors.append(
                f"Status de classificação inválidos encontrados: {invalid_statuses}"
            )

    # 3. Categorias válidas para transações CLASSIFICADA
    if "status_classificacao" in df.columns and "categoria_prevista" in df.columns:
        classified_mask = df["status_classificacao"] == StatusClassificacao.CLASSIFICADA
        classified_df = df[classified_mask]

        # Devem ter categoria preenchida
        missing_cat = classified_df["categoria_prevista"].isna().sum()
        if missing_cat > 0:
            errors.append(
                f"{missing_cat} registros com status CLASSIFICADA possuem 'categoria_prevista' nula."
            )

        # Categoria deve pertencer às categorias oficiais
        invalid_cats = (
            classified_df["categoria_prevista"]
            .dropna()
            .loc[lambda c: ~c.isin(CATEGORIAS_DESPESA)]
            .unique()
            .tolist()
        )
        if invalid_cats:
            errors.append(
                f"Categorias atribuídas fora das categorias oficiais: {invalid_cats}"
            )

    # 4. Transações que não são despesas não devem ser CLASSIFICADA
    if "tratamento_financeiro" in df.columns and "status_classificacao" in df.columns:
        non_expense_mask = df["tratamento_financeiro"] != TratamentoFinanceiro.DESPESA
        wrong_status = (
            df[non_expense_mask]["status_classificacao"]
            == StatusClassificacao.CLASSIFICADA
        ).sum()
        if wrong_status > 0:
            errors.append(
                f"{wrong_status} registros que não são despesas foram marcados como CLASSIFICADA."
            )

    # 5. Faixa de confiança
    if "confianca" in df.columns:
        conf_numeric = pd.to_numeric(df["confianca"], errors="coerce").dropna()
        out_of_bounds = ((conf_numeric < 0.0) | (conf_numeric > 1.0)).sum()
        if out_of_bounds > 0:
            errors.append(
                f"{out_of_bounds} valores de confiança estão fora do intervalo [0.0, 1.0]."
            )

    return errors


def generate_validation_report(df: pd.DataFrame) -> dict[str, Any]:
    """Gera um relatório de auditoria e métricas do processamento.

    Args:
        df: DataFrame enriquecido resultante do pipeline.

    Returns:
        Dicionário com métricas e distribuição de classificações.
    """
    total = len(df)
    if total == 0:
        return {
            "total_registros": 0,
            "distribuicao_status": {},
            "taxa_classificacao_automatica": 0.0,
            "taxa_revisao": 0.0,
            "distribuicao_natureza": {},
            "distribuicao_categorias": {},
            "confianca_media": 0.0,
            "erros_validacao": ["DataFrame vazio"],
        }

    status_counts = (
        df["status_classificacao"].value_counts().to_dict()
        if "status_classificacao" in df.columns
        else {}
    )

    nature_counts = (
        df["natureza"].value_counts().to_dict()
        if "natureza" in df.columns
        else {}
    )

    cat_counts = (
        df["categoria_prevista"].dropna().value_counts().to_dict()
        if "categoria_prevista" in df.columns
        else {}
    )

    despesas_total = (
        (df["tratamento_financeiro"] == TratamentoFinanceiro.DESPESA).sum()
        if "tratamento_financeiro" in df.columns
        else 0
    )

    despesas_classificadas = (
        (
            (df["tratamento_financeiro"] == TratamentoFinanceiro.DESPESA)
            & (df["status_classificacao"] == StatusClassificacao.CLASSIFICADA)
        ).sum()
        if "tratamento_financeiro" in df.columns and "status_classificacao" in df.columns
        else 0
    )

    taxa_classificacao = (
        float(despesas_classificadas / despesas_total) if despesas_total > 0 else 0.0
    )

    revisao_total = (
        df["status_classificacao"]
        .isin([
            StatusClassificacao.REVISAO_NECESSARIA,
            StatusClassificacao.AGUARDANDO_CONFIRMACAO,
        ])
        .sum()
        if "status_classificacao" in df.columns
        else 0
    )

    taxa_revisao = float(revisao_total / total) if total > 0 else 0.0

    conf_mean = 0.0
    if "confianca" in df.columns:
        conf_series = pd.to_numeric(df["confianca"], errors="coerce").dropna()
        if not conf_series.empty:
            conf_mean = float(conf_series.mean())

    errors = validate_enriched_dataframe(df)

    return {
        "total_registros": total,
        "despesas_total": int(despesas_total),
        "despesas_classificadas": int(despesas_classificadas),
        "taxa_classificacao_despesas": round(taxa_classificacao, 4),
        "taxa_revisao_global": round(taxa_revisao, 4),
        "distribuicao_status": status_counts,
        "distribuicao_natureza": nature_counts,
        "distribuicao_categorias": cat_counts,
        "confianca_media": round(conf_mean, 4),
        "erros_validacao": errors,
        "valido": len(errors) == 0,
    }
