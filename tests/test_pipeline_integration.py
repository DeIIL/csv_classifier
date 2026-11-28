"""Testes integrados de ponta a ponta do pipeline de classificação financeira (v1.1).

Executa o fluxo completo em extratos reais do Nubank (agosto e outubro de 2026) e valida:
- Leitura e estruturação dos dados
- Identificação de naturezas (Etapa 1)
- Classificação por dicionário de estabelecimentos e modelo supervisionado (Etapa 2)
- Integridade matemática do saldo e dos indicadores financeiros
- Exportação correta dos arquivos de saída
- Relatório de validação e auditoria
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from classify_statement import run_pipeline
from csv_classifier.constants import (
    CATEGORIAS_DESPESA,
    Natureza,
    StatusClassificacao,
    TratamentoFinanceiro,
)


class TestPipelineIntegration(unittest.TestCase):
    """Testes integrados do pipeline com dados reais do Nubank."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parent.parent
        cls.oct_path = cls.repo_root / "tests" / "extrato_out_2026.csv"
        cls.aug_path = cls.repo_root / "tests" / "extrato_ago_2026.csv"
        cls.model_path = cls.repo_root / "artifacts" / "classifier" / "financial_transaction_classifier.joblib"
        cls.merchants_path = cls.repo_root / "datasets" / "reference" / "merchant_aliases.csv"

    def test_pipeline_october_statement(self) -> None:
        """Valida a execução completa no extrato de Outubro/2026."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            initial_balance = 1000.00

            enriched_df, indicators, val_report = run_pipeline(
                statement_path=self.oct_path,
                output_dir=out_dir,
                model_path=self.model_path,
                merchants_path=self.merchants_path,
                initial_balance=initial_balance,
            )

            # 1. Quantidade de transações
            self.assertEqual(len(enriched_df), 32)

            # 2. Arquivos exportados
            self.assertTrue((out_dir / "extrato_enriquecido.csv").is_file())
            self.assertTrue((out_dir / "registros_para_revisao.csv").is_file())
            self.assertTrue((out_dir / "resumo_financeiro.txt").is_file())

            # 3. Integridade do cálculo de saldo
            # Saldo final = saldo inicial + soma dos valores originais
            expected_final_balance = round(initial_balance + enriched_df["valor_original"].sum(), 2)
            actual_final_balance = round(enriched_df["saldo_pos_transacao"].iloc[-1], 2)
            self.assertAlmostEqual(actual_final_balance, expected_final_balance, places=2)

            # 4. Consistência matemática dos indicadores
            self.assertAlmostEqual(
                indicators["total_despesas_liquidas"],
                indicators["total_despesas_brutas"] - indicators["total_estornos"],
                places=2,
            )
            self.assertAlmostEqual(
                indicators["saldo_periodo"],
                round(float(enriched_df["valor_original"].sum()), 2),
                places=2,
            )

            # 5. Operações não-despesa NÃO devem ser CLASSIFICADA
            non_expenses = enriched_df[enriched_df["tratamento_financeiro"] != TratamentoFinanceiro.DESPESA]
            classified_non_expenses = non_expenses[
                non_expenses["status_classificacao"] == StatusClassificacao.CLASSIFICADA
            ]
            self.assertEqual(len(classified_non_expenses), 0)

            # 6. 'Débito em conta' deve ser AGUARDANDO_CONFIRMACAO
            debito_conta = enriched_df[enriched_df["descricao_original"] == "Débito em conta"]
            self.assertGreater(len(debito_conta), 0)
            for _, row in debito_conta.iterrows():
                self.assertEqual(row["natureza"], Natureza.NAO_IDENTIFICADA)
                self.assertEqual(row["status_classificacao"], StatusClassificacao.AGUARDANDO_CONFIRMACAO)

            # 7. Match no dicionário de estabelecimentos (ex.: PAO FRANCES DO RIO, MAISSABOR)
            pao_frances = enriched_df[enriched_df["nome_estabelecimento"] == "PAO FRANCES DO RIO"]
            if not pao_frances.empty:
                row = pao_frances.iloc[0]
                self.assertEqual(row["categoria_prevista"], "Alimentação")
                self.assertEqual(row["confianca"], 1.0)
                self.assertEqual(row["status_classificacao"], StatusClassificacao.CLASSIFICADA)

            # 8. Relatório de validação deve estar válido
            self.assertTrue(val_report["valido"])

    def test_pipeline_august_statement(self) -> None:
        """Valida a execução completa no extrato de Agosto/2026."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)

            enriched_df, indicators, val_report = run_pipeline(
                statement_path=self.aug_path,
                output_dir=out_dir,
                model_path=self.model_path,
                merchants_path=self.merchants_path,
            )

            # 1. Total de transações
            self.assertEqual(len(enriched_df), 32)

            # 2. Dicionário de estabelecimentos: PHARMA VIDA -> Despesas médicas
            pharma = enriched_df[enriched_df["nome_estabelecimento"] == "PHARMA VIDA"]
            self.assertFalse(pharma.empty)
            self.assertEqual(pharma.iloc[0]["categoria_prevista"], "Despesas médicas")
            self.assertEqual(pharma.iloc[0]["confianca"], 1.0)

            # 3. Dicionário: COPASA -> Contas e serviços
            copasa = enriched_df[enriched_df["nome_estabelecimento"] == "COPASA MINAS GERAIS"]
            self.assertFalse(copasa.empty)
            self.assertEqual(copasa.iloc[0]["categoria_prevista"], "Contas e serviços")

            # 4. Benefício / Cashback reconhecido
            cashback = enriched_df[enriched_df["natureza"] == Natureza.BENEFICIO]
            self.assertFalse(cashback.empty)
            self.assertEqual(cashback.iloc[0]["tratamento_financeiro"], TratamentoFinanceiro.ENTRADA)
            self.assertEqual(cashback.iloc[0]["status_classificacao"], StatusClassificacao.NAO_APLICAVEL)

            # 5. Validação global
            self.assertTrue(val_report["valido"])


if __name__ == "__main__":
    unittest.main()
