"""Cálculo de saldo da conta corrente e consolidação de indicadores financeiros."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import Natureza, TratamentoFinanceiro


def calculate_balance(df: pd.DataFrame, saldo_inicial: float = 0.0) -> pd.DataFrame:
    """Calcula o saldo pós-transação acumulado na conta corrente.

    Ordena as movimentações cronologicamente por data, preservando a ordem
    original para lançamentos ocorridos na mesma data, e calcula a soma cumulativa
    de valor_original a partir de saldo_inicial.

    Args:
        df: DataFrame de movimentações com as colunas 'valor_original' e opcionalmente 'data'.
        saldo_inicial: Saldo inicial da conta antes do primeiro lançamento no período.

    Returns:
        DataFrame ordenado contendo a coluna 'saldo_pos_transacao'.
    """
    result = df.copy()
    if result.empty:
        result["saldo_pos_transacao"] = pd.Series(dtype=float)
        return result

    if "valor_original" not in result.columns:
        raise ValueError("A coluna 'valor_original' é obrigatória para o cálculo de saldo.")

    # Preservar ordem original de entrada para desempate
    result["_ordem_original"] = np.arange(len(result))

    # Ordenar por data cronologicamente e manter ordem original na mesma data
    if "data" in result.columns:
        result["_data_sort"] = pd.to_datetime(result["data"], dayfirst=True, errors="coerce")
        result = result.sort_values(
            by=["_data_sort", "_ordem_original"],
            ascending=[True, True],
            kind="mergesort",
        )
        result = result.drop(columns=["_data_sort"])
    else:
        result = result.sort_values(by="_ordem_original", ascending=True)

    result = result.drop(columns=["_ordem_original"]).reset_index(drop=True)

    # Conversão segura para numérico e cálculo do saldo acumulado
    valores = pd.to_numeric(result["valor_original"], errors="coerce").fillna(0.0)
    result["saldo_pos_transacao"] = (float(saldo_inicial) + valores.cumsum()).round(2)

    return result


def calculate_indicators(df: pd.DataFrame) -> dict[str, float]:
    """Calcula indicadores financeiros do período a partir de natureza e tratamento financeiro.

    Args:
        df: DataFrame contendo movimentações com colunas 'natureza',
            'tratamento_financeiro', 'valor_absoluto' e 'valor_original'.

    Returns:
        Dicionário com os totais calculados (floats arredondados a 2 casas decimais):
        - total_rendas: soma de valor_absoluto onde natureza == RENDA
        - total_transferencias_recebidas: soma onde natureza == TRANSFERENCIA_ENTRADA
        - total_despesas_brutas: soma onde tratamento_financeiro == DESPESA
        - total_estornos: soma onde natureza == ESTORNO
        - total_despesas_liquidas: total_despesas_brutas - total_estornos
        - total_aplicacoes: soma onde natureza == INVESTIMENTO_APLICACAO
        - total_resgates: soma onde natureza == INVESTIMENTO_RESGATE
        - total_cashback_beneficios: soma onde natureza == BENEFICIO
        - total_pagamentos_fatura: soma onde natureza == PAGAMENTO_FATURA
        - saldo_periodo: soma de todos os valor_original (fluxo líquido do período)
    """
    if df.empty:
        return {
            "total_rendas": 0.0,
            "total_transferencias_recebidas": 0.0,
            "total_despesas_brutas": 0.0,
            "total_estornos": 0.0,
            "total_despesas_liquidas": 0.0,
            "total_aplicacoes": 0.0,
            "total_resgates": 0.0,
            "total_cashback_beneficios": 0.0,
            "total_pagamentos_fatura": 0.0,
            "saldo_periodo": 0.0,
        }

    # Assegurar valores numéricos para valor_absoluto e valor_original
    if "valor_absoluto" in df.columns:
        val_abs = pd.to_numeric(df["valor_absoluto"], errors="coerce").fillna(0.0)
    elif "valor_original" in df.columns:
        val_abs = pd.to_numeric(df["valor_original"], errors="coerce").fillna(0.0).abs()
    else:
        val_abs = pd.Series(0.0, index=df.index)

    if "valor_original" in df.columns:
        val_orig = pd.to_numeric(df["valor_original"], errors="coerce").fillna(0.0)
    else:
        val_orig = pd.Series(0.0, index=df.index)

    natureza_col = df["natureza"] if "natureza" in df.columns else pd.Series("", index=df.index)
    tratamento_col = (
        df["tratamento_financeiro"]
        if "tratamento_financeiro" in df.columns
        else pd.Series("", index=df.index)
    )

    total_rendas = round(float(val_abs[natureza_col == Natureza.RENDA].sum()), 2)
    total_transferencias_recebidas = round(
        float(val_abs[natureza_col == Natureza.TRANSFERENCIA_ENTRADA].sum()), 2
    )
    total_despesas_brutas = round(
        float(val_abs[tratamento_col == TratamentoFinanceiro.DESPESA].sum()), 2
    )
    total_estornos = round(float(val_abs[natureza_col == Natureza.ESTORNO].sum()), 2)
    total_despesas_liquidas = round(total_despesas_brutas - total_estornos, 2)
    total_aplicacoes = round(
        float(val_abs[natureza_col == Natureza.INVESTIMENTO_APLICACAO].sum()), 2
    )
    total_resgates = round(
        float(val_abs[natureza_col == Natureza.INVESTIMENTO_RESGATE].sum()), 2
    )
    total_cashback_beneficios = round(
        float(val_abs[natureza_col == Natureza.BENEFICIO].sum()), 2
    )
    total_pagamentos_fatura = round(
        float(val_abs[natureza_col == Natureza.PAGAMENTO_FATURA].sum()), 2
    )
    saldo_periodo = round(float(val_orig.sum()), 2)

    return {
        "total_rendas": total_rendas,
        "total_transferencias_recebidas": total_transferencias_recebidas,
        "total_despesas_brutas": total_despesas_brutas,
        "total_estornos": total_estornos,
        "total_despesas_liquidas": total_despesas_liquidas,
        "total_aplicacoes": total_aplicacoes,
        "total_resgates": total_resgates,
        "total_cashback_beneficios": total_cashback_beneficios,
        "total_pagamentos_fatura": total_pagamentos_fatura,
        "saldo_periodo": saldo_periodo,
    }
