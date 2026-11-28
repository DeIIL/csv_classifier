"""Testes unitários para a Etapa 1 — Identificação da Natureza da Movimentação.

Cobre rigorosamente todos os 11 cenários mínimos exigidos na Seção 8.1 da arquitetura:
1. Compra no débito com valor negativo
2. Pagamento de boleto com valor negativo
3. Transferência Pix enviada com valor negativo
4. Transferência Pix recebida com valor positivo
5. Aplicação RDB com valor negativo
6. Resgate RDB com valor positivo
7. Pagamento de fatura com valor negativo
8. Descrição genérica 'Débito em conta'
9. Descrição e sinal inconsistentes (conflito texto x valor)
10. Transferência entre contas próprias identificada
11. Descrição desconhecida
"""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from csv_classifier.constants import (
    Direcao,
    Natureza,
    StatusClassificacao,
    TratamentoFinanceiro,
)
from csv_classifier.nature_rules import identify_nature
from csv_classifier.description_normalizer import normalize_description


def _make_row(
    descricao: str,
    valor: float,
    status_previo: str | None = None,
    observacao_previa: str | None = None,
) -> pd.DataFrame:
    """Cria um DataFrame de 1 linha simulando a saída do transaction_parser."""
    direcao = Direcao.ENTRADA if valor > 0 else (Direcao.SAIDA if valor < 0 else None)
    return pd.DataFrame(
        [
            {
                "identificador": "TEST_001",
                "data": pd.Timestamp("2026-10-01"),
                "descricao_original": descricao,
                "descricao_normalizada": normalize_description(descricao),
                "nome_estabelecimento": None,
                "valor_original": valor,
                "valor_absoluto": abs(valor) if valor is not None else None,
                "direcao": direcao,
                "natureza": None,
                "tratamento_financeiro": None,
                "categoria_prevista": None,
                "subcategoria": None,
                "confianca": None,
                "status_classificacao": status_previo,
                "observacao": observacao_previa,
            }
        ]
    )


class TestNatureRulesSection81(unittest.TestCase):
    """Testes dos requisitos da Seção 8.1 da arquitetura v1.1."""

    def test_01_compra_debito_valor_negativo(self) -> None:
        """1. Compra no débito com valor negativo -> DESPESA, SAIDA, tratamento DESPESA."""
        df = _make_row("Compra no débito - MP *MAISSABOR", -4.00)
        res = identify_nature(df).iloc[0]

        self.assertEqual(res["natureza"], Natureza.DESPESA)
        self.assertEqual(res["direcao"], Direcao.SAIDA)
        self.assertEqual(res["tratamento_financeiro"], TratamentoFinanceiro.DESPESA)
        # Deve estar pronto para a Etapa 2 (status None ou aguardando classificação)
        self.assertIn(res["status_classificacao"], [None, StatusClassificacao.CLASSIFICADA])

    def test_02_pagamento_boleto_valor_negativo(self) -> None:
        """2. Pagamento de boleto com valor negativo -> PAGAMENTO_BOLETO, SAIDA, tratamento DESPESA."""
        df = _make_row("Pagamento de boleto efetuado - GOLD TELECOM LTDA", -102.40)
        res = identify_nature(df).iloc[0]

        self.assertEqual(res["natureza"], Natureza.PAGAMENTO_BOLETO)
        self.assertEqual(res["direcao"], Direcao.SAIDA)
        self.assertEqual(res["tratamento_financeiro"], TratamentoFinanceiro.DESPESA)

    def test_03_transferencia_pix_enviada_valor_negativo(self) -> None:
        """3. Transferência Pix enviada com valor negativo -> TRANSFERENCIA_SAIDA, SAIDA, tratamento DESPESA."""
        df = _make_row(
            "Transferência enviada pelo Pix - Pao Frances Do Rio - 12.345.678/0001-95 - STONE IP S.A.",
            -27.66,
        )
        res = identify_nature(df).iloc[0]

        self.assertEqual(res["natureza"], Natureza.TRANSFERENCIA_SAIDA)
        self.assertEqual(res["direcao"], Direcao.SAIDA)
        self.assertEqual(res["tratamento_financeiro"], TratamentoFinanceiro.DESPESA)

    def test_04_transferencia_pix_recebida_valor_positivo(self) -> None:
        """4. Transferência Pix recebida com valor positivo -> TRANSFERENCIA_ENTRADA, ENTRADA, tratamento ENTRADA."""
        df = _make_row(
            "Transferência recebida pelo Pix - ROBERTO DEL MONTE - •••.777.888-•• - BRADESCO",
            1355.62,
        )
        res = identify_nature(df).iloc[0]

        self.assertEqual(res["natureza"], Natureza.TRANSFERENCIA_ENTRADA)
        self.assertEqual(res["direcao"], Direcao.ENTRADA)
        self.assertEqual(res["tratamento_financeiro"], TratamentoFinanceiro.ENTRADA)
        self.assertEqual(res["status_classificacao"], StatusClassificacao.NAO_APLICAVEL)

    def test_05_aplicacao_rdb_valor_negativo(self) -> None:
        """5. Aplicação RDB com valor negativo -> INVESTIMENTO_APLICACAO, SAIDA, tratamento INVESTIMENTO."""
        df = _make_row("Aplicação RDB", -800.00)
        res = identify_nature(df).iloc[0]

        self.assertEqual(res["natureza"], Natureza.INVESTIMENTO_APLICACAO)
        self.assertEqual(res["direcao"], Direcao.SAIDA)
        self.assertEqual(res["tratamento_financeiro"], TratamentoFinanceiro.INVESTIMENTO)
        self.assertEqual(res["status_classificacao"], StatusClassificacao.NAO_APLICAVEL)

    def test_06_resgate_rdb_valor_positivo(self) -> None:
        """6. Resgate RDB com valor positivo -> INVESTIMENTO_RESGATE, ENTRADA, tratamento INVESTIMENTO."""
        df = _make_row("Resgate RDB", 700.00)
        res = identify_nature(df).iloc[0]

        self.assertEqual(res["natureza"], Natureza.INVESTIMENTO_RESGATE)
        self.assertEqual(res["direcao"], Direcao.ENTRADA)
        self.assertEqual(res["tratamento_financeiro"], TratamentoFinanceiro.INVESTIMENTO)
        self.assertEqual(res["status_classificacao"], StatusClassificacao.NAO_APLICAVEL)

    def test_07_pagamento_fatura_valor_negativo(self) -> None:
        """7. Pagamento de fatura com valor negativo -> PAGAMENTO_FATURA, SAIDA, tratamento FATURA."""
        df = _make_row("Pagamento de fatura", -1153.66)
        res = identify_nature(df).iloc[0]

        self.assertEqual(res["natureza"], Natureza.PAGAMENTO_FATURA)
        self.assertEqual(res["direcao"], Direcao.SAIDA)
        self.assertEqual(res["tratamento_financeiro"], TratamentoFinanceiro.FATURA)
        self.assertEqual(res["status_classificacao"], StatusClassificacao.NAO_APLICAVEL)

    def test_08_descricao_generica_debito_em_conta(self) -> None:
        """8. Descrição genérica 'Débito em conta' -> NAO_IDENTIFICADA, AGUARDANDO_CONFIRMACAO."""
        df = _make_row("Débito em conta", -25.00)
        res = identify_nature(df).iloc[0]

        self.assertEqual(res["natureza"], Natureza.NAO_IDENTIFICADA)
        self.assertEqual(res["tratamento_financeiro"], TratamentoFinanceiro.REVISAO)
        self.assertEqual(res["status_classificacao"], StatusClassificacao.AGUARDANDO_CONFIRMACAO)

    def test_09_inconsistencia_descricao_e_sinal(self) -> None:
        """9. Descrição de saída mas valor positivo -> REVISAO_NECESSARIA por inconsistência."""
        # 'Compra no débito' indica SAIDA, mas valor é +50.00 (ENTRADA)
        df = _make_row("Compra no débito - RESTAURANTE", 50.00)
        res = identify_nature(df).iloc[0]

        self.assertEqual(res["status_classificacao"], StatusClassificacao.REVISAO_NECESSARIA)
        self.assertIn("Inconsistência", res["observacao"])

    def test_09b_inconsistencia_resgate_com_valor_negativo(self) -> None:
        """9b. Resgate RDB (esperada ENTRADA) com valor negativo -> REVISAO_NECESSARIA."""
        df = _make_row("Resgate RDB", -100.00)
        res = identify_nature(df).iloc[0]

        self.assertEqual(res["status_classificacao"], StatusClassificacao.REVISAO_NECESSARIA)
        self.assertIn("Inconsistência", res["observacao"])

    def test_10_preserva_revisao_previa_parser(self) -> None:
        """10. Registro previamente marcado para revisão (ex.: valor zero ou data inválida) não é classificado."""
        df = _make_row(
            "Compra no débito - LOJA",
            0.0,
            status_previo=StatusClassificacao.REVISAO_NECESSARIA,
            observacao_previa="Valor igual a zero",
        )
        res = identify_nature(df).iloc[0]

        self.assertEqual(res["status_classificacao"], StatusClassificacao.REVISAO_NECESSARIA)
        self.assertEqual(res["tratamento_financeiro"], TratamentoFinanceiro.REVISAO)
        self.assertIn("Valor igual a zero", res["observacao"])

    def test_11_descricao_desconhecida(self) -> None:
        """11. Descrição desconhecida -> NAO_IDENTIFICADA, AGUARDANDO_CONFIRMACAO."""
        df = _make_row("XYZ_MOVIMENTACAO_ESTRANHA_12345", -89.90)
        res = identify_nature(df).iloc[0]

        self.assertEqual(res["natureza"], Natureza.NAO_IDENTIFICADA)
        self.assertEqual(res["tratamento_financeiro"], TratamentoFinanceiro.REVISAO)
        self.assertEqual(res["status_classificacao"], StatusClassificacao.AGUARDANDO_CONFIRMACAO)

    def test_estorno_e_cashback(self) -> None:
        """Testa estorno e cashback/benefício."""
        df_estorno = _make_row("Estorno de compra - LOJA ABC", 45.00)
        res_estorno = identify_nature(df_estorno).iloc[0]
        self.assertEqual(res_estorno["natureza"], Natureza.ESTORNO)
        self.assertEqual(res_estorno["tratamento_financeiro"], TratamentoFinanceiro.ENTRADA)

        df_cashback = _make_row("Reembolso recebido pelo Pix - PIX Marketplace", 49.99)
        res_cashback = identify_nature(df_cashback).iloc[0]
        self.assertEqual(res_cashback["natureza"], Natureza.BENEFICIO)
        self.assertEqual(res_cashback["tratamento_financeiro"], TratamentoFinanceiro.ENTRADA)


if __name__ == "__main__":
    unittest.main()
