"""Testes da regra de transferência para pessoa física."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csv_classifier.person_transfer import is_person_transfer


class TestIsPersonTransfer(unittest.TestCase):
    def test_true_cases(self) -> None:
        for desc in [
            "Transferência enviada pelo Pix - Marta Alves ***** - •••.111.222-•• - CAIXA ECONOMICA FEDERAL Agência: 1111 Conta: 1234000000000000001-0",
            "Transferência enviada pelo Pix - Carlos M**** ***** (Transferência enviada)",
            "Transferência enviada pelo Pix - Beatriz Moura de Lima (Transferência enviada)",
        ]:
            with self.subTest(desc=desc):
                self.assertTrue(is_person_transfer(desc))

    def test_ted_person_transfer(self) -> None:
        self.assertTrue(
            is_person_transfer(
                "Transferência Enviada - Gabriel Silva Costa - •••.123.456-•• - BANCO INTER (0077) Agência: 1 Conta: 123-4"
            )
        )

    def test_business_suffix_whole_word_only(self) -> None:
        self.assertTrue(
            is_person_transfer(
                "Transferência enviada pelo Pix - Ana Meireles - •••.123.456-•• - NU PAGAMENTOS - IP (0260)"
            )
        )
        self.assertFalse(
            is_person_transfer(
                "Transferência enviada pelo Pix - MARCOS TEIXEIRA DA SILVA ME - •••.123.456-••"
            )
        )

    def test_false_cases(self) -> None:
        for desc in [
            "Transferência enviada pelo Pix - MUNICIPIO DE RIO PARANAIBA - 12.345.678/0001-95 - BCO DO BRASIL S.A. (0001) Agência: 1234 Conta: 5678-9",
            "Compra no débito - ANTONIO PEREIRA LEMOS",
            "Transferência recebida pelo Pix - ANA - •••.123.456-••",
            "",
            None,
        ]:
            with self.subTest(desc=desc):
                self.assertFalse(is_person_transfer(desc))

    def test_surname_sa_is_person_not_business(self) -> None:
        for name in ("Maria de Sa", "Maria de Sá"):
            with self.subTest(name=name):
                self.assertTrue(
                    is_person_transfer(
                        f"Transferência enviada pelo Pix - {name} - •••.123.456-••"
                    )
                )
        self.assertFalse(
            is_person_transfer(
                "Transferência enviada pelo Pix - ACME COMERCIO S.A - •••.123.456-••"
            )
        )

    def test_bank_tail_sa_does_not_veto_person(self) -> None:
        self.assertTrue(
            is_person_transfer(
                "Transferência enviada pelo Pix - Maria Souza - •••.123.456-•• - BCO DO BRASIL S.A. (0001)"
            )
        )


if __name__ == "__main__":
    unittest.main()
