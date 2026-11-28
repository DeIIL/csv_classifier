"""Exportação de resultados do pipeline de classificação financeira.

Exporta extratos enriquecidos, registros pendentes de revisão e relatórios
resumidos de indicadores em formato de texto legível.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .constants import COLUNAS_RESULTADO, StatusClassificacao


def export_enriched_statement(df: pd.DataFrame, path: Path | str) -> None:
    """Exporta o extrato enriquecido completo para arquivo CSV.

    O arquivo é gerado com separador ';' e codificação 'utf-8-sig'. As colunas são
    exportadas na ordem definida em COLUNAS_RESULTADO, acrescidas da coluna
    'saldo_pos_transacao' caso esteja presente no DataFrame.

    Args:
        df: DataFrame enriquecido após as etapas de parsing, regras e classificação.
        path: Caminho do arquivo CSV de destino.
    """
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    cols = list(COLUNAS_RESULTADO)
    if "saldo_pos_transacao" in df.columns:
        cols.append("saldo_pos_transacao")

    df_out = df.copy()
    for col in cols:
        if col not in df_out.columns:
            df_out[col] = None

    df_out[cols].to_csv(target_path, sep=";", encoding="utf-8-sig", index=False)


def export_pending_review(df: pd.DataFrame, path: Path | str) -> None:
    """Exporta para CSV apenas os registros que necessitam de intervenção ou revisão.

    Filtra registros onde status_classificacao é REVISAO_NECESSARIA ou
    AGUARDANDO_CONFIRMACAO, mantendo o mesmo esquema e formato de
    export_enriched_statement.

    Args:
        df: DataFrame enriquecido com os dados processados.
        path: Caminho do arquivo CSV de destino.
    """
    review_statuses = {
        StatusClassificacao.REVISAO_NECESSARIA,
        StatusClassificacao.AGUARDANDO_CONFIRMACAO,
    }

    if "status_classificacao" in df.columns:
        mask = df["status_classificacao"].isin(review_statuses)
        df_pending = df[mask]
    else:
        df_pending = df.iloc[0:0]

    export_enriched_statement(df_pending, path)


def _format_num_brl(val: float) -> str:
    """Formata valor absoluto com separador de milhar '.' e decimal ','."""
    return f"{abs(val):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _format_currency_brl(val: float, width: int = 8) -> str:
    """Formata valor monetário no padrão brasileiro: R$ 1.234,56."""
    num_str = _format_num_brl(val)
    if val < 0:
        return f"-R$ {num_str:>{width}}"
    return f"R$ {num_str:>{width}}"


def export_financial_summary(indicators: dict[str, float], path: Path | str) -> None:
    """Grava arquivo de texto legível resumindo os indicadores financeiros do período.

    Formata valores monetários no padrão brasileiro (R$ 1.234,56) e alinha
    os totais em colunas legíveis.

    Args:
        indicators: Dicionário retornado por calculate_indicators.
        path: Caminho do arquivo de texto de destino.
    """
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    items = [
        ("total_rendas", "Rendas:"),
        ("total_transferencias_recebidas", "Transferências recebidas:"),
        ("total_despesas_brutas", "Despesas brutas:"),
        ("total_estornos", "Estornos:"),
        ("total_despesas_liquidas", "Despesas líquidas:"),
        ("total_aplicacoes", "Aplicações (investimentos):"),
        ("total_resgates", "Resgates (investimentos):"),
        ("total_cashback_beneficios", "Cashback / Benefícios:"),
        ("total_pagamentos_fatura", "Pagamentos de fatura:"),
    ]

    # Determinar largura mínima para alinhamento dos números
    all_values = [float(indicators.get(k, 0.0)) for k, _ in items] + [
        float(indicators.get("saldo_periodo", 0.0))
    ]
    max_num_len = max([len(_format_num_brl(v)) for v in all_values] + [8])

    lines = ["=== Resumo Financeiro do Período ===", ""]

    for key, label in items:
        val = float(indicators.get(key, 0.0))
        lines.append(f"{label:<31}{_format_currency_brl(val, width=max_num_len)}")

    lines.append("")
    saldo = float(indicators.get("saldo_periodo", 0.0))
    lines.append(f"{'Fluxo líquido do período:':<31}{_format_currency_brl(saldo, width=max_num_len)}")
    lines.append("")

    content = "\n".join(lines)
    target_path.write_text(content, encoding="utf-8")
