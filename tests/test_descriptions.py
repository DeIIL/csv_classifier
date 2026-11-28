"""Testes do gerador compositional de estabelecimentos e formatos Nubank."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from dataset_generator import config, merchant_vocab
from dataset_generator.descriptions import (
    REAL_MERCHANT_BLOCKLIST,
    is_blocked,
    build_merchant,
    expense_description,
    person_transfer_description,
    render_merchant,
)
from csv_classifier.constants import TratamentoFinanceiro
from csv_classifier.description_normalizer import normalize_description
from csv_classifier.nature_rules import identify_nature
from csv_classifier.person_transfer import is_person_transfer

PAYMENT_METHODS = ["Pix", "Cartão de Débito", "Boleto", "Débito Automático", "TED / Transferência"]
ALLOWED_PREFIXES = (
    "Compra no débito - ",
    "Pagamento de boleto efetuado - ",
    "Débito automático - ",
    "Transferência enviada pelo Pix - ",
)
ALL_SUBS = [(c, s) for c, subs in config.CATEGORIES.items() for s in subs]


def _row(desc: str) -> pd.DataFrame:
    return pd.DataFrame([{
        "identificador": "T1", "data": pd.Timestamp("2026-10-01"),
        "descricao_original": desc, "descricao_normalizada": normalize_description(desc),
        "nome_estabelecimento": None, "valor_original": -50.0, "valor_absoluto": 50.0,
        "direcao": None, "natureza": None, "tratamento_financeiro": None,
        "categoria_prevista": None, "subcategoria": None, "confianca": None,
        "status_classificacao": None, "observacao": None,
    }])


class TestDescriptions(unittest.TestCase):
    def test_distinct_merchants_per_subcategory(self) -> None:
        for cat, sub in ALL_SUBS:
            rng = random.Random(42)
            names = {build_merchant(cat, sub, rng) for _ in range(300)}
            self.assertGreaterEqual(len(names), 60, (cat, sub, len(names)))

    def test_no_blocklisted_merchant(self) -> None:
        for name in ("MAISSABOR", "PHARMA VIDA", "GOLD TELECOM LTDA"):
            self.assertIn(name, REAL_MERCHANT_BLOCKLIST)
        rng = random.Random(7)
        for i in range(20000):
            cat, sub = ALL_SUBS[i % len(ALL_SUBS)]
            name = build_merchant(cat, sub, rng)
            self.assertNotIn(name, REAL_MERCHANT_BLOCKLIST)
            self.assertNotIn(render_merchant(name, rng), REAL_MERCHANT_BLOCKLIST)

    def test_no_near_blocklisted_merchant(self) -> None:
        self.assertTrue(is_blocked("SUPERMERCADO SAO FRANCISCO"))
        self.assertTrue(is_blocked("PAG*PHARMA VIDA LTDA"))
        self.assertTrue(is_blocked("SUPERMERCADO SAO"))
        self.assertFalse(is_blocked("FARMACIA BOA VISTA"))
        rng = random.Random(9)
        for i in range(20000):
            cat, sub = ALL_SUBS[i % len(ALL_SUBS)]
            name = build_merchant(cat, sub, rng)
            self.assertFalse(is_blocked(name), name)
            rendered = render_merchant(name, rng)
            self.assertFalse(is_blocked(rendered), rendered)

    def test_heads_unique_across_categories(self) -> None:
        owner: dict[str, str] = {}
        for (cat, _sub), heads in merchant_vocab.HEADS.items():
            for h in heads:
                self.assertEqual(owner.setdefault(h, cat), cat, h)
        self.assertFalse(set(merchant_vocab.MODIFIERS) & set(owner))
        brand_owner: dict[str, str] = {}
        for (cat, _sub), brands in merchant_vocab.BRANDS.items():
            for b in brands:
                self.assertEqual(brand_owner.setdefault(b, cat), cat, b)

    def test_expense_formats_are_real_nubank(self) -> None:
        for pm in PAYMENT_METHODS:
            rng = random.Random(3)
            for i in range(200):
                cat, sub = ALL_SUBS[i % len(ALL_SUBS)]
                d = expense_description(cat, sub, pm, rng)
                self.assertTrue(d.startswith(ALLOWED_PREFIXES), d)
                for bad in ("Pix enviado", "Compra débito", "Boleto pago", "Pagamento de boleto -"):
                    self.assertFalse(d.startswith(bad), d)

    def test_expense_descriptions_reach_stage2(self) -> None:
        for pm in PAYMENT_METHODS:
            rng = random.Random(5)
            for i in range(200):
                cat, sub = ALL_SUBS[i % len(ALL_SUBS)]
                d = expense_description(cat, sub, pm, rng)
                res = identify_nature(_row(d)).iloc[0]
                self.assertEqual(res["tratamento_financeiro"], TratamentoFinanceiro.DESPESA, d)
                self.assertFalse(is_person_transfer(d), d)

    def test_person_transfer_descriptions_match_rule(self) -> None:
        rng = random.Random(11)
        for _ in range(200):
            d = person_transfer_description(rng)
            self.assertTrue(is_person_transfer(d), d)

    def test_reproducible(self) -> None:
        def run():
            rng = random.Random(42)
            out = []
            for i in range(500):
                cat, sub = ALL_SUBS[i % len(ALL_SUBS)]
                out.append(build_merchant(cat, sub, rng))
                out.append(expense_description(cat, sub, PAYMENT_METHODS[i % 5], rng))
            return out
        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
