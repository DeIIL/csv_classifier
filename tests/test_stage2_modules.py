"""Testes unitários para os módulos da Etapa 2 e finalização do pipeline financeiro.

Cobre:
- expense_classifier.py (ExpenseClassifier)
- balance_calculator.py (calculate_balance, calculate_indicators)
- export_results.py (export_enriched_statement, export_pending_review, export_financial_summary)
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from csv_classifier.constants import (
    COLUNAS_RESULTADO,
    LIMIAR_CONFIANCA_PADRAO,
    LIMIAR_MARGEM_PADRAO,
    Natureza,
    StatusClassificacao,
    TratamentoFinanceiro,
)
from csv_classifier.balance_calculator import (
    calculate_balance,
    calculate_indicators,
)
from csv_classifier.expense_classifier import ExpenseClassifier
from csv_classifier.export_results import (
    export_enriched_statement,
    export_financial_summary,
    export_pending_review,
)


class DummyMerchantDict:
    """Mock do dicionário de estabelecimentos para teste."""

    def __init__(self, entries: dict[str, tuple[str, str | None]] | None = None) -> None:
        self.entries = entries or {
            "PHARMA VIDA": ("Despesas médicas", "Farmácia"),
            "COPASA MINAS GERAIS": ("Contas e serviços", "Água"),
        }

    def lookup(self, name: str) -> tuple[str, str | None] | None:
        return self.entries.get(name)


class TestExpenseClassifier(unittest.TestCase):
    """Testes para o classificador de despesas (Etapa 2)."""

    @classmethod
    def setUpClass(cls) -> None:
        # Testa o carregamento com o modelo real do projeto
        cls.classifier = ExpenseClassifier(
            merchant_dict=DummyMerchantDict(),
            confidence_threshold=LIMIAR_CONFIANCA_PADRAO,
            margin_threshold=LIMIAR_MARGEM_PADRAO,
        )

    def test_classifier_loads_classes(self) -> None:
        self.assertGreater(len(self.classifier.classes_), 0)
        self.assertIn("Alimentação", self.classifier.classes_)

    PESSOA_PIX = (
        "Transferência enviada pelo Pix - Marta Alves ***** - •••.111.222-•• - "
        "CAIXA ECONOMICA FEDERAL Agência: 1111 Conta: 1234000000000000001-0"
    )

    def _row(self, desc, nome=None, natureza=Natureza.TRANSFERENCIA_SAIDA) -> dict:
        return {
            "identificador": "p-1",
            "descricao_original": desc,
            "descricao_normalizada": desc.lower(),
            "nome_estabelecimento": nome,
            "natureza": natureza,
            "tratamento_financeiro": TratamentoFinanceiro.DESPESA,
            "status_classificacao": None,
        }

    def test_person_rule_classifies_pix_to_person(self) -> None:
        res = self.classifier.classify(pd.DataFrame([self._row(self.PESSOA_PIX)]))
        self.assertEqual(res.at[0, "categoria_prevista"], "Transferências para pessoas")
        self.assertEqual(res.at[0, "confianca"], 1.0)
        self.assertEqual(res.at[0, "status_classificacao"], StatusClassificacao.CLASSIFICADA)
        self.assertIsNone(res.at[0, "subcategoria"])
        self.assertTrue(res.at[0, "observacao"].startswith("Transferência para pessoa física: "))

    def test_dictionary_beats_person_rule(self) -> None:
        res = self.classifier.classify(
            pd.DataFrame([self._row(self.PESSOA_PIX, nome="PHARMA VIDA")])
        )
        self.assertEqual(res.at[0, "categoria_prevista"], "Despesas médicas")

    def test_pix_business_without_documents_goes_to_ml(self) -> None:
        res = self.classifier.classify(
            pd.DataFrame(
                [self._row("Transferência enviada pelo Pix - PADARIA BOM PAO", nome="PADARIA BOM PAO")]
            )
        )
        self.assertIn(res.at[0, "categoria_prevista"], list(self.classifier.classes_))
        self.assertNotEqual(res.at[0, "categoria_prevista"], "Transferências para pessoas")

    def test_person_description_with_despesa_nature_not_person(self) -> None:
        res = self.classifier.classify(
            pd.DataFrame([self._row(self.PESSOA_PIX, natureza=Natureza.DESPESA)])
        )
        self.assertNotEqual(res.at[0, "categoria_prevista"], "Transferências para pessoas")

    def test_card_purchase_never_person(self) -> None:
        res = self.classifier.classify(
            pd.DataFrame(
                [self._row("Compra no débito - ANTONIO PEREIRA LEMOS", natureza=Natureza.DESPESA)]
            )
        )
        self.assertNotEqual(res.at[0, "categoria_prevista"], "Transferências para pessoas")

    def test_classify_without_original_description_columns(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "identificador": "x",
                    "descricao_normalizada": "compra debito mercado",
                    "tratamento_financeiro": TratamentoFinanceiro.DESPESA,
                    "status_classificacao": None,
                }
            ]
        )
        self.classifier.classify(df)
        row = self._row("x")
        row["descricao_original"] = float("nan")
        self.classifier.classify(pd.DataFrame([row]))

    def test_classify_with_merchant_dict(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "identificador": "id-1",
                    "descricao_normalizada": "compra debito pharma vida",
                    "nome_estabelecimento": "PHARMA VIDA",
                    "tratamento_financeiro": TratamentoFinanceiro.DESPESA,
                    "status_classificacao": None,
                }
            ]
        )
        res = self.classifier.classify(df)

        self.assertEqual(res.at[0, "categoria_prevista"], "Despesas médicas")
        self.assertEqual(res.at[0, "subcategoria"], "Farmácia")
        self.assertEqual(res.at[0, "confianca"], 1.0)
        self.assertEqual(res.at[0, "status_classificacao"], StatusClassificacao.CLASSIFICADA)
        self.assertEqual(
            res.at[0, "observacao"],
            "Classificado por dicionário de estabelecimentos: PHARMA VIDA",
        )

    def test_classify_with_ml_model_high_confidence(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "identificador": "id-2",
                    "descricao_normalizada": "compra debito ifood refeicao lanche",
                    "nome_estabelecimento": "OUTRO ESTABELECIMENTO DESCONHECIDO",
                    "tratamento_financeiro": TratamentoFinanceiro.DESPESA,
                    "status_classificacao": None,
                }
            ]
        )
        res = self.classifier.classify(df)

        self.assertIsNotNone(res.at[0, "categoria_prevista"])
        self.assertGreaterEqual(res.at[0, "confianca"], 0.0)
        self.assertLessEqual(res.at[0, "confianca"], 1.0)
        self.assertIn(
            res.at[0, "status_classificacao"],
            [StatusClassificacao.CLASSIFICADA, StatusClassificacao.REVISAO_NECESSARIA],
        )

    def test_classify_non_despesa_is_nao_aplicavel(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "identificador": "id-3",
                    "descricao_normalizada": "pix recebido salario",
                    "nome_estabelecimento": "EMPRESA XYZ",
                    "tratamento_financeiro": TratamentoFinanceiro.ENTRADA,
                    "status_classificacao": None,
                },
                {
                    "identificador": "id-4",
                    "descricao_normalizada": "aplicacao rdb",
                    "nome_estabelecimento": None,
                    "tratamento_financeiro": TratamentoFinanceiro.INVESTIMENTO,
                    "status_classificacao": None,
                },
            ]
        )
        res = self.classifier.classify(df)

        self.assertEqual(res.at[0, "status_classificacao"], StatusClassificacao.NAO_APLICAVEL)
        self.assertIsNone(res.at[0, "categoria_prevista"])
        self.assertEqual(res.at[1, "status_classificacao"], StatusClassificacao.NAO_APLICAVEL)
        self.assertIsNone(res.at[1, "categoria_prevista"])

    def test_classify_ignores_existing_revisao_necessaria(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "identificador": "id-5",
                    "descricao_normalizada": "compra debito valor divergente",
                    "nome_estabelecimento": "PHARMA VIDA",
                    "tratamento_financeiro": TratamentoFinanceiro.DESPESA,
                    "status_classificacao": StatusClassificacao.REVISAO_NECESSARIA,
                    "observacao": "Sinal do valor divergente da natureza",
                }
            ]
        )
        res = self.classifier.classify(df)

        # Deve manter a revisão necessária prévia e não classificar
        self.assertEqual(res.at[0, "status_classificacao"], StatusClassificacao.REVISAO_NECESSARIA)
        self.assertIsNone(res.at[0, "categoria_prevista"])
        self.assertEqual(res.at[0, "observacao"], "Sinal do valor divergente da natureza")

    def test_classify_with_mock_ambiguous_model(self) -> None:
        # Mock do classificador com probabilidades muito próximas
        mock_model = MagicMock()
        mock_model.classes_ = ["Alimentação", "Lazer", "Outros"]
        mock_model.predict_proba.return_value = np.array([[0.28, 0.26, 0.24]])

        classifier = ExpenseClassifier.__new__(ExpenseClassifier)
        classifier.confidence_threshold = LIMIAR_CONFIANCA_PADRAO
        classifier.margin_threshold = LIMIAR_MARGEM_PADRAO
        classifier.merchant_dict = None
        classifier.model = mock_model
        classifier.classes_ = np.array(mock_model.classes_)

        df = pd.DataFrame(
            [
                {
                    "identificador": "id-6",
                    "descricao_normalizada": "texto generico",
                    "nome_estabelecimento": None,
                    "tratamento_financeiro": TratamentoFinanceiro.DESPESA,
                    "status_classificacao": None,
                }
            ]
        )
        res = classifier.classify(df)

        self.assertEqual(res.at[0, "categoria_prevista"], "Alimentação")
        self.assertEqual(res.at[0, "status_classificacao"], StatusClassificacao.REVISAO_NECESSARIA)
        self.assertIn("confiança baixa", res.at[0, "observacao"])
        self.assertIn("margem ambígua", res.at[0, "observacao"])


class TestBalanceCalculator(unittest.TestCase):
    """Testes para o cálculo de saldo e indicadores financeiros."""

    def test_calculate_balance_ordering_and_cumsum(self) -> None:
        data = {
            "data": ["05/08/2026", "01/08/2026", "01/08/2026", "10/08/2026"],
            "valor_original": [100.0, -20.0, -30.0, -10.0],
            "identificador": ["t1", "t2", "t3", "t4"],
        }
        df = pd.DataFrame(data)

        res = calculate_balance(df, saldo_inicial=50.0)

        # Ordem esperada:
        # 1. 01/08/2026 (-20.0) -> saldo = 50.0 - 20.0 = 30.0
        # 2. 01/08/2026 (-30.0) -> saldo = 30.0 - 30.0 = 0.0
        # 3. 05/08/2026 (100.0) -> saldo = 0.0 + 100.0 = 100.0
        # 4. 10/08/2026 (-10.0) -> saldo = 100.0 - 10.0 = 90.0
        self.assertEqual(res["identificador"].tolist(), ["t2", "t3", "t1", "t4"])
        self.assertEqual(res["saldo_pos_transacao"].tolist(), [30.0, 0.0, 100.0, 90.0])

    def test_calculate_balance_empty(self) -> None:
        df = pd.DataFrame(columns=["data", "valor_original"])
        res = calculate_balance(df, saldo_inicial=100.0)
        self.assertTrue(res.empty)
        self.assertIn("saldo_pos_transacao", res.columns)

    def test_calculate_indicators(self) -> None:
        df = pd.DataFrame(
            [
                {"natureza": Natureza.RENDA, "tratamento_financeiro": TratamentoFinanceiro.ENTRADA, "valor_absoluto": 3000.0, "valor_original": 3000.0},
                {"natureza": Natureza.TRANSFERENCIA_ENTRADA, "tratamento_financeiro": TratamentoFinanceiro.ENTRADA, "valor_absoluto": 200.0, "valor_original": 200.0},
                {"natureza": Natureza.DESPESA, "tratamento_financeiro": TratamentoFinanceiro.DESPESA, "valor_absoluto": 1500.0, "valor_original": -1500.0},
                {"natureza": Natureza.ESTORNO, "tratamento_financeiro": TratamentoFinanceiro.ENTRADA, "valor_absoluto": 50.0, "valor_original": 50.0},
                {"natureza": Natureza.INVESTIMENTO_APLICACAO, "tratamento_financeiro": TratamentoFinanceiro.INVESTIMENTO, "valor_absoluto": 500.0, "valor_original": -500.0},
                {"natureza": Natureza.INVESTIMENTO_RESGATE, "tratamento_financeiro": TratamentoFinanceiro.INVESTIMENTO, "valor_absoluto": 300.0, "valor_original": 300.0},
                {"natureza": Natureza.BENEFICIO, "tratamento_financeiro": TratamentoFinanceiro.ENTRADA, "valor_absoluto": 40.0, "valor_original": 40.0},
                {"natureza": Natureza.PAGAMENTO_FATURA, "tratamento_financeiro": TratamentoFinanceiro.FATURA, "valor_absoluto": 1000.0, "valor_original": -1000.0},
            ]
        )

        ind = calculate_indicators(df)

        self.assertEqual(ind["total_rendas"], 3000.0)
        self.assertEqual(ind["total_transferencias_recebidas"], 200.0)
        self.assertEqual(ind["total_despesas_brutas"], 1500.0)
        self.assertEqual(ind["total_estornos"], 50.0)
        self.assertEqual(ind["total_despesas_liquidas"], 1450.0)
        self.assertEqual(ind["total_aplicacoes"], 500.0)
        self.assertEqual(ind["total_resgates"], 300.0)
        self.assertEqual(ind["total_cashback_beneficios"], 40.0)
        self.assertEqual(ind["total_pagamentos_fatura"], 1000.0)
        # Saldo líquido do período: 3000 + 200 - 1500 + 50 - 500 + 300 + 40 - 1000 = 590.0
        self.assertEqual(ind["saldo_periodo"], 590.0)


class TestExportResults(unittest.TestCase):
    """Testes para o módulo de exportação."""

    def setUp(self) -> None:
        self.sample_df = pd.DataFrame(
            [
                {
                    "identificador": "id-1",
                    "data": "01/08/2026",
                    "descricao_original": "Compra no débito - PHARMA VIDA",
                    "descricao_normalizada": "compra no debito pharma vida",
                    "valor_original": -20.0,
                    "valor_absoluto": 20.0,
                    "direcao": "SAIDA",
                    "natureza": Natureza.DESPESA,
                    "tratamento_financeiro": TratamentoFinanceiro.DESPESA,
                    "categoria_prevista": "Despesas médicas",
                    "subcategoria": "Farmácia",
                    "confianca": 1.0,
                    "status_classificacao": StatusClassificacao.CLASSIFICADA,
                    "observacao": "Classificado por dicionário",
                    "saldo_pos_transacao": 180.0,
                },
                {
                    "identificador": "id-2",
                    "data": "02/08/2026",
                    "descricao_original": "Débito em conta",
                    "descricao_normalizada": "debito em conta",
                    "valor_original": -50.0,
                    "valor_absoluto": 50.0,
                    "direcao": "SAIDA",
                    "natureza": Natureza.NAO_IDENTIFICADA,
                    "tratamento_financeiro": TratamentoFinanceiro.REVISAO,
                    "categoria_prevista": None,
                    "subcategoria": None,
                    "confianca": None,
                    "status_classificacao": StatusClassificacao.REVISAO_NECESSARIA,
                    "observacao": "Descrição ambígua",
                    "saldo_pos_transacao": 130.0,
                },
            ]
        )

    def test_export_enriched_statement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "enriched.csv"
            export_enriched_statement(self.sample_df, out_path)

            self.assertTrue(out_path.is_file())
            # Verifica cabeçalho e separador ;
            content = out_path.read_text(encoding="utf-8-sig")
            first_line = content.splitlines()[0]
            expected_header = ";".join(COLUNAS_RESULTADO + ["saldo_pos_transacao"])
            self.assertEqual(first_line, expected_header)

            df_read = pd.read_csv(out_path, sep=";", encoding="utf-8-sig")
            self.assertEqual(len(df_read), 2)

    def test_export_pending_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "pending.csv"
            export_pending_review(self.sample_df, out_path)

            self.assertTrue(out_path.is_file())
            df_read = pd.read_csv(out_path, sep=";", encoding="utf-8-sig")
            # Apenas 1 registro possui status REVISAO_NECESSARIA
            self.assertEqual(len(df_read), 1)
            self.assertEqual(df_read["identificador"].iloc[0], "id-2")

    def test_export_financial_summary(self) -> None:
        indicators = {
            "total_rendas": 3007.90,
            "total_transferencias_recebidas": 283.08,
            "total_despesas_brutas": 1695.52,
            "total_estornos": 0.0,
            "total_despesas_liquidas": 1695.52,
            "total_aplicacoes": 800.0,
            "total_resgates": 752.37,
            "total_cashback_beneficios": 49.99,
            "total_pagamentos_fatura": 1153.66,
            "saldo_periodo": 1444.19,
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "resumo.txt"
            export_financial_summary(indicators, out_path)

            self.assertTrue(out_path.is_file())
            content = out_path.read_text(encoding="utf-8")
            self.assertIn("=== Resumo Financeiro do Período ===", content)
            self.assertIn("Rendas:                        R$ 3.007,90", content)
            self.assertIn("Estornos:                      R$     0,00", content)
            self.assertIn("Aplicações (investimentos):    R$   800,00", content)
            self.assertIn("Fluxo líquido do período:      R$ 1.444,19", content)


if __name__ == "__main__":
    unittest.main()
