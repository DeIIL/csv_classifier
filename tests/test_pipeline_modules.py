"""Testes unitários para os módulos do pipeline de classificação financeira.

Cobre:
- description_normalizer.py (normalize_description, extract_merchant_name)
- statement_importer.py (import_statement)
- transaction_parser.py (parse_transactions)
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from csv_classifier.constants import Direcao, StatusClassificacao
from csv_classifier.description_normalizer import (
    extract_merchant_name,
    model_text,
    normalize_description,
    normalize_texts,
)
from csv_classifier.statement_importer import import_statement
from csv_classifier.transaction_parser import parse_transactions


class TestDescriptionNormalizer(unittest.TestCase):
    """Testes para o módulo description_normalizer."""

    def test_normalize_description_basic(self) -> None:
        raw = "Compra no débito - PHARMA VIDA"
        expected = "compra no debito - pharma vida"
        self.assertEqual(normalize_description(raw), expected)

    def test_normalize_description_pix_with_metadata(self) -> None:
        raw = (
            "Transferência enviada pelo Pix - FUNDACAO ARTHUR BERNARDES - "
            "98.765.432/0001-10 - BCO DO BRASIL S.A. (0001) Agência: 432 Conta: 11111-1"
        )
        normalized = normalize_description(raw)
        self.assertNotIn("98.765.432/0001-10", normalized)
        self.assertNotIn("(0001)", normalized)
        self.assertNotIn("agencia:", normalized)
        self.assertNotIn("conta:", normalized)
        self.assertIn("transferencia enviada pelo pix", normalized)
        self.assertIn("fundacao arthur bernardes", normalized)
        self.assertIn("bco do brasil s.a.", normalized)

    def test_normalize_description_masked_cpf(self) -> None:
        raw = (
            "Transferência recebida pelo Pix - Paulo Cesar Moreira De Lima - "
            "•••.555.666-•• - PICPAY (0380) Agência: 1 Conta: 12345678-0"
        )
        normalized = normalize_description(raw)
        self.assertNotIn("•••.555.666-••", normalized)
        self.assertNotIn("(0380)", normalized)
        self.assertIn("paulo cesar moreira de lima", normalized)
        self.assertIn("picpay", normalized)

    def test_normalize_description_uuid_and_spaces(self) -> None:
        raw = "  Compra no débito   00000000-0000-4000-8000-000000000001   SUPERMERCADO  "
        normalized = normalize_description(raw)
        self.assertNotIn("00000000-0000-4000-8000-000000000001", normalized)
        self.assertEqual(normalized, "compra no debito supermercado")

    def test_extract_merchant_name_patterns(self) -> None:
        cases = [
            ("Compra no débito - PHARMA VIDA", "PHARMA VIDA"),
            ("Compra débito - RESTAURANTE CENTRAL", "RESTAURANTE CENTRAL"),
            (
                "Transferência enviada pelo Pix - FUNDACAO ARTHUR BERNARDES - 98.765.432/0001-10 - BCO DO BRASIL S.A.",
                "FUNDACAO ARTHUR BERNARDES",
            ),
            (
                "Transferência Recebida - Rafael Tavares ***** - •••.333.444-•• - NU PAGAMENTOS",
                "RAFAEL TAVARES *****",
            ),
            ("Pix enviado - DROGARIA ARAUJO - •••.123.456-••", "DROGARIA ARAUJO"),
            ("Pix recebido - CLIENTE PARTICULAR - •••.123.456-••", "CLIENTE PARTICULAR"),
            ("Pagamento de boleto efetuado - COPASA MINAS GERAIS", "COPASA MINAS GERAIS"),
            ("Boleto pago - CEMIG DISTRIBUICAO", "CEMIG DISTRIBUICAO"),
            ("Débito automático - VIVO FIBRA", "VIVO FIBRA"),
            ("Reembolso recebido pelo Pix - PIX Marketplace - 55.444.333/0001-22", "PIX MARKETPLACE"),
            (
                "Transferência enviada pelo Pix - Carlos M**** ***** (Transferência enviada)",
                "CARLOS M**** *****",
            ),
            (
                "Transferência enviada pelo Pix - Beatriz Moura de Lima (Transferência enviada)",
                "BEATRIZ MOURA DE LIMA",
            ),
        ]
        for desc, expected in cases:
            with self.subTest(desc=desc):
                self.assertEqual(extract_merchant_name(desc), expected)

    def test_extract_merchant_card_keeps_inner_dash(self) -> None:
        self.assertEqual(
            extract_merchant_name("Compra no débito - COFFEE - PAO DE QUEIJA"),
            "COFFEE - PAO DE QUEIJA",
        )
        self.assertEqual(
            extract_merchant_name("Pagamento de boleto efetuado - A - B"),
            "A - B",
        )

    def test_extract_merchant_pix_cuts_documents(self) -> None:
        desc = (
            "Transferência enviada pelo Pix - CEMIG DISTRIBUICAO S.A - 11.222.333/0001-81 - "
            "BCO SANTANDER (BRASIL) S.A. (0033) Agência: 3333 Conta: 12345678-1"
        )
        self.assertEqual(extract_merchant_name(desc), "CEMIG DISTRIBUICAO S.A")

    def test_normalize_idempotent(self) -> None:
        descs = [
            "Compra no débito - COFFEE - PAO DE QUEIJA",
            "Pagamento de boleto efetuado - A - B",
            "Transferência enviada pelo Pix - CEMIG DISTRIBUICAO S.A - 11.222.333/0001-81 - "
            "BCO SANTANDER (BRASIL) S.A. (0033) Agência: 3333 Conta: 12345678-1",
            "Transferência Recebida - Rafael Tavares ***** - •••.333.444-•• - NU PAGAMENTOS",
        ]
        for d in descs:
            with self.subTest(desc=d):
                once = normalize_description(d)
                self.assertEqual(normalize_description(once), once)

    def test_normalize_texts_handles_nan(self) -> None:
        self.assertEqual(
            normalize_texts(["Compra no débito - X", None, float("nan")]),
            ["compra no debito - x", "", ""],
        )

    def test_model_text_drops_pix_counterparty_bank(self) -> None:
        raw = (
            "Transferência enviada pelo Pix - FUNDACAO ARTHUR BERNARDES - "
            "98.765.432/0001-10 - BCO DO BRASIL S.A. (0001) Agência: 432 Conta: 11111-1"
        )
        self.assertEqual(model_text(raw), "transferencia enviada pelo pix - fundacao arthur bernardes")

    def test_model_text_same_for_raw_and_normalized(self) -> None:
        raw = (
            "Transferência enviada pelo Pix - CARREFOUR - 75.337.429/0001-10 - "
            "CAIXA ECONOMICA (0104) Agência: 1 Conta: 544240901-2"
        )
        self.assertEqual(model_text(normalize_description(raw)), model_text(raw))
        self.assertEqual(model_text(model_text(raw)), model_text(raw))

    def test_model_text_keeps_merchant_with_internal_dash(self) -> None:
        for raw, expected in [
            ("Compra no débito - LOJA A - FILIAL B", "compra no debito - loja a - filial b"),
            ("Pagamento de boleto efetuado - A - B", "pagamento de boleto efetuado - a - b"),
            ("Débito automático - X - Y", "debito automatico - x - y"),
            ("Transferência enviada pelo Pix - NIKE", "transferencia enviada pelo pix - nike"),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(model_text(raw), expected)

    def test_normalize_texts_applies_model_text(self) -> None:
        raw = "Transferência enviada pelo Pix - CARREFOUR - 75.337.429/0001-10 - CAIXA ECONOMICA (0104)"
        self.assertEqual(normalize_texts([raw]), ["transferencia enviada pelo pix - carrefour"])

    def test_extract_merchant_name_none_cases(self) -> None:
        none_cases = [
            "Débito em conta",
            "Pagamento de fatura",
            "Aplicação RDB",
            "Resgate RDB",
            "Aplicação financeira - RDB",
            "",
            None,
        ]
        for desc in none_cases:
            with self.subTest(desc=desc):
                self.assertIsNone(extract_merchant_name(desc))


class TestStatementImporter(unittest.TestCase):
    """Testes para o módulo statement_importer."""

    def test_import_real_csv_files(self) -> None:
        base_dir = Path(__file__).resolve().parent
        csv_ago = base_dir / "extrato_ago_2026.csv"
        csv_out = base_dir / "extrato_out_2026.csv"

        df_ago = import_statement(csv_ago)
        self.assertFalse(df_ago.empty)
        for col in ["Data", "Valor", "Identificador", "Descrição"]:
            self.assertIn(col, df_ago.columns)

        df_out = import_statement(csv_out)
        self.assertFalse(df_out.empty)
        for col in ["Data", "Valor", "Identificador", "Descrição"]:
            self.assertIn(col, df_out.columns)

    def test_import_synthetic_semicolon_csv(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8-sig") as f:
            f.write("Data;Valor;Identificador;Descrição\n")
            f.write("01/08/2026;-1.119,92;id-1;Compra no débito - MERCADO\n")
            f.flush()
            temp_path = Path(f.name)

        try:
            df = import_statement(temp_path)
            self.assertEqual(len(df), 1)
            self.assertEqual(df["Valor"].iloc[0], "-1.119,92")
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def test_import_statement_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            import_statement(Path("caminho_inexistente/extrato.csv"))

    def test_import_statement_missing_columns(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as f:
            f.write("ColunaA,ColunaB\n1,2\n")
            f.flush()
            temp_path = Path(f.name)

        try:
            with self.assertRaises(ValueError):
                import_statement(temp_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()


class TestTransactionParser(unittest.TestCase):
    """Testes para o módulo transaction_parser."""

    def test_parse_transactions_real_and_synthetic_formats(self) -> None:
        raw_data = {
            "Data": ["01/08/2026", "05/08/2026", "10/08/2026", "15/08/2026"],
            "Valor": ["-20.00", "1759.50", "-1.119,92", "54,00"],
            "Identificador": ["id-1", "id-2", "id-3", "id-4"],
            "Descrição": [
                "Compra no débito - PHARMA VIDA",
                "Transferência recebida pelo Pix - ROBERTO - •••.777.888-••",
                "Compra no débito - SUPERMERCADO BH",
                "Transferência recebida pelo Pix - Paulo - •••.555.666-••",
            ],
        }
        df_raw = pd.DataFrame(raw_data)
        parsed = parse_transactions(df_raw)

        # Verifica colunas presentes
        expected_cols = [
            "identificador",
            "data",
            "descricao_original",
            "descricao_normalizada",
            "nome_estabelecimento",
            "valor_original",
            "valor_absoluto",
            "direcao",
            "natureza",
            "tratamento_financeiro",
            "categoria_prevista",
            "subcategoria",
            "confianca",
            "status_classificacao",
            "observacao",
        ]
        self.assertEqual(list(parsed.columns), expected_cols)

        # Linha 1: -20.00
        self.assertEqual(parsed["valor_original"].iloc[0], -20.0)
        self.assertEqual(parsed["valor_absoluto"].iloc[0], 20.0)
        self.assertEqual(parsed["direcao"].iloc[0], Direcao.SAIDA)
        self.assertEqual(parsed["nome_estabelecimento"].iloc[0], "PHARMA VIDA")
        self.assertIsNone(parsed["status_classificacao"].iloc[0])

        # Linha 2: 1759.50
        self.assertEqual(parsed["valor_original"].iloc[1], 1759.5)
        self.assertEqual(parsed["valor_absoluto"].iloc[1], 1759.5)
        self.assertEqual(parsed["direcao"].iloc[1], Direcao.ENTRADA)
        self.assertIsNone(parsed["status_classificacao"].iloc[1])

        # Linha 3: -1.119,92 (formato brasileiro sintético)
        self.assertEqual(parsed["valor_original"].iloc[2], -1119.92)
        self.assertEqual(parsed["valor_absoluto"].iloc[2], 1119.92)
        self.assertEqual(parsed["direcao"].iloc[2], Direcao.SAIDA)

        # Linha 4: 54,00
        self.assertEqual(parsed["valor_original"].iloc[3], 54.0)
        self.assertEqual(parsed["direcao"].iloc[3], Direcao.ENTRADA)

    def test_parse_transactions_zero_and_invalid_date(self) -> None:
        raw_data = {
            "Data": ["01/08/2026", "data_invalida", "02/08/2026"],
            "Valor": ["0.00", "50.00", "valor_invalido"],
            "Identificador": ["id-z", "id-d", "id-v"],
            "Descrição": ["Débito em conta", "Pix enviado - LOJA", "Pix recebido - CLIENTE"],
        }
        df_raw = pd.DataFrame(raw_data)
        parsed = parse_transactions(df_raw)

        # Linha 1: valor zero -> REVISAO_NECESSARIA
        self.assertEqual(parsed["status_classificacao"].iloc[0], StatusClassificacao.REVISAO_NECESSARIA)
        self.assertIn("Valor igual a zero", parsed["observacao"].iloc[0])

        # Linha 2: data inválida -> REVISAO_NECESSARIA
        self.assertEqual(parsed["status_classificacao"].iloc[1], StatusClassificacao.REVISAO_NECESSARIA)
        self.assertIn("Data inválida", parsed["observacao"].iloc[1])

        # Linha 3: valor inválido -> REVISAO_NECESSARIA
        self.assertEqual(parsed["status_classificacao"].iloc[2], StatusClassificacao.REVISAO_NECESSARIA)
        self.assertIn("Valor inválido", parsed["observacao"].iloc[2])


if __name__ == "__main__":
    unittest.main()
