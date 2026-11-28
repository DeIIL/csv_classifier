"""Testes de evaluate_real.py (sem depender dos extratos reais, que são gitignored)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import pandas as pd

from evaluate_real import build_holdout, score

PESSOAS = "Transferências para pessoas"


def _row(chave, esperada, prevista, status, fonte):
    return {
        "chave": chave,
        "categoria_esperada": esperada,
        "categoria_prevista": prevista,
        "status_classificacao": status,
        "fonte": fonte,
    }


C = "CLASSIFICADA"
R = "REVISAO_NECESSARIA"


class TestScore(unittest.TestCase):
    def test_score_counts_person_separately(self) -> None:
        pred = pd.DataFrame([
            _row("A", "Alimentação", "Alimentação", C, "ml"),
            _row("B", "Lazer", "Lazer", C, "ml"),
            _row("C", "Lazer", None, R, "ml"),
            _row("Marta Alves", PESSOAS, PESSOAS, C, "person_rule"),
            _row("Carlos M", PESSOAS, "Outros", C, "ml"),
            _row("X", "DESCONHECIDO", None, R, "ml"),
        ])
        s = score(pred)
        self.assertEqual(s["ml_rows"], 4)
        self.assertEqual(s["ml_auto"], 2)
        self.assertEqual(s["ml_precision_rows"], 1.0)
        self.assertEqual(s["ml_review_rate"], 0.5)
        self.assertEqual(s["desconhecido_to_review"], 1)
        self.assertEqual(s["person_expected"], 2)
        self.assertEqual(s["person_hits"], 1)
        self.assertEqual(s["person_leaked_to_ml"], 1)

    def test_score_per_counterparty(self) -> None:
        pred = pd.DataFrame(
            [_row("A", "Alimentação", "Alimentação", C, "ml")] * 3
            + [_row("B", "Lazer", "Outros", C, "ml")]
        )
        s = score(pred)
        self.assertEqual(s["ml_precision_rows"], 0.75)
        self.assertEqual(s["ml_precision_counterparty"], 0.5)

    def test_desconhecido_auto_classified_is_incorrect(self) -> None:
        pred = pd.DataFrame([
            _row("X", "DESCONHECIDO", "Lazer", C, "ml"),
            _row("A", "Lazer", "Lazer", C, "ml"),
        ])
        s = score(pred)
        self.assertEqual(s["ml_precision_rows"], 0.5)
        self.assertEqual(s["ml_precision_counterparty"], 0.5)


class TestBuildHoldout(unittest.TestCase):
    def _statement(self, tmp: Path, descs: list[str]) -> Path:
        lines = ["Data,Valor,Identificador,Descrição"]
        for i, d in enumerate(descs):
            lines.append(f"0{i + 1}/10/2026,-10.00,id-{i},{d}")
        p = tmp / "extrato.csv"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p

    def test_build_holdout_labels_accent_insensitive(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            p = self._statement(Path(t), [
                "Compra no débito - PADARIA DO ZE",
                "Transferência enviada pelo Pix - Beatriz Moura de Lima (Transferência enviada)",
            ])
            labels = {
                "padaria do ze": ("Alimentação", "Padaria/Lanche"),
                "Beatriz Moura": (PESSOAS, None),
            }
            df = build_holdout([p], labels)
            self.assertEqual(len(df), 2)
            self.assertEqual(
                sorted(df["categoria_esperada"]), sorted(["Alimentação", PESSOAS])
            )

    def test_build_holdout_raises_on_unlabeled(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            p = self._statement(Path(t), [
                "Compra no débito - PADARIA DO ZE",
                "Compra no débito - LOJA SEM ROTULO",
            ])
            with self.assertRaises(ValueError) as ctx:
                build_holdout([p], {"PADARIA DO ZE": ("Alimentação", None)})
            self.assertIn("LOJA SEM ROTULO", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
