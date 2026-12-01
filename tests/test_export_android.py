"""Testes do exportador do modelo/golden para o app Android."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import export_android  # noqa: E402
from csv_classifier.description_normalizer import model_text  # noqa: E402
from dataset_generator.descriptions import REAL_MERCHANT_BLOCKLIST, is_blocked  # noqa: E402


def _predict_from_json(modelo: dict, descricao: str) -> np.ndarray:
    """Reimplementa a inferência (TF-IDF + regressão logística) só com o JSON."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    partes = []
    texto = model_text(descricao)
    for vet in modelo["vetorizadores"]:
        analisador = TfidfVectorizer(
            analyzer=vet["analyzer"], ngram_range=tuple(vet["ngram"])
        ).build_analyzer()
        vetor = np.zeros(len(vet["idf"]))
        for termo in analisador(texto):
            col = vet["vocabulario"].get(termo)
            if col is not None:
                vetor[col] += 1.0
        mask = vetor > 0
        vetor[mask] = 1.0 + np.log(vetor[mask])
        vetor *= np.array(vet["idf"])
        norma = np.linalg.norm(vetor)
        if norma > 0:
            vetor /= norma
        partes.append(vetor)
    x = np.concatenate(partes)
    z = np.array(modelo["coef"]) @ x + np.array(modelo["intercept"])
    e = np.exp(z - z.max())
    return e / e.sum()


class TestExportAndroid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = export_android.load_model()
        cls.modelo = export_android.build_model_json(cls.model)
        cls.golden = export_android.build_golden(cls.model)

    def test_model_json_shape(self):
        m = self.modelo
        self.assertEqual(m["versao"], 2)
        self.assertEqual(len(m["classes"]), 9)
        self.assertEqual(m["limiar_confianca"], 0.30)
        self.assertEqual(m["limiar_margem"], 0.10)
        self.assertEqual(m["categoria_pessoas"], "Transferências para pessoas")
        word, char = m["vetorizadores"]
        self.assertEqual((word["nome"], word["analyzer"], word["ngram"]), ("word", "word", [1, 2]))
        self.assertEqual((char["nome"], char["analyzer"], char["ngram"]), ("char", "char_wb", [3, 5]))
        total = len(word["vocabulario"]) + len(char["vocabulario"])
        self.assertEqual(len(m["coef"]), 9)
        for linha in m["coef"]:
            self.assertEqual(len(linha), total)
        self.assertEqual(len(m["intercept"]), 9)
        for vet in (word, char):
            self.assertEqual(len(vet["idf"]), len(vet["vocabulario"]))
            self.assertTrue(vet["sublinear_tf"])
            self.assertEqual(sorted(vet["vocabulario"].values()), list(range(len(vet["idf"]))))

    def test_model_json_reproduces_sklearn(self):
        df = pd.read_csv(export_android.TRAINING_CSV, sep=";", encoding="utf-8-sig")
        amostra = df["descricao"].sample(50, random_state=7).tolist()
        proba = self.model.predict_proba(amostra)
        maior = 0.0
        for desc, esperado in zip(amostra, proba):
            obtido = _predict_from_json(self.modelo, desc)
            maior = max(maior, float(np.abs(obtido - esperado).max()))
        self.assertLessEqual(maior, 1e-6)

    def test_golden_uses_only_synthetic_sources(self):
        df = pd.read_csv(export_android.TRAINING_CSV, sep=";", encoding="utf-8-sig")
        self.assertTrue(set(df["origem"].unique()) <= {"simulacao", "amostragem"})
        self.assertGreater(len(REAL_MERCHANT_BLOCKLIST), 0)
        casos = self.golden["casos"]
        self.assertGreaterEqual(len(casos), 300)
        for caso in casos:
            self.assertFalse(is_blocked(caso["descricao"]), caso["descricao"])
            if caso["estabelecimento"]:
                self.assertFalse(is_blocked(caso["estabelecimento"]), caso["estabelecimento"])
            self.assertEqual(len(caso["probabilidades"]), 9)
            self.assertTrue(math.isclose(sum(caso["probabilidades"]), 1.0, abs_tol=1e-5))

    def test_golden_carries_model_text(self):
        for caso in self.golden["casos"]:
            self.assertEqual(caso["texto_modelo"], model_text(caso["descricao"]))
        pix = [c for c in self.golden["casos"] if "Pix" in c["descricao"] and "Agência" in c["descricao"]]
        self.assertTrue(pix)
        for caso in pix:
            self.assertNotIn("agencia", caso["texto_modelo"])

    def test_golden_covers_edge_cases(self):
        casos = self.golden["casos"]

        def tem(pred, msg):
            self.assertTrue(any(pred(c) for c in casos), msg)

        d = lambda c: c["descricao"]  # noqa: E731
        tem(lambda c: c["pessoa"] and "•" in d(c), "pessoa com CPF")
        tem(lambda c: c["pessoa"] and d(c).rstrip().endswith("(Transferência enviada)"), "pessoa com sufixo")
        tem(lambda c: not c["pessoa"] and "0001-81" in d(c) and "Pix" in d(c), "Pix para CNPJ")
        tem(lambda c: "Maria de Sá" in d(c), "Maria de Sá")
        tem(lambda c: c["natureza"] == "INVESTIMENTO_APLICACAO", "aplicação RDB")
        tem(lambda c: c["natureza"] == "INVESTIMENTO_RESGATE", "resgate RDB")
        tem(lambda c: c["natureza"] == "PAGAMENTO_FATURA", "fatura")
        tem(lambda c: c["natureza"] == "ESTORNO", "estorno")
        tem(lambda c: c["natureza"] == "BENEFICIO" and "ashback" in d(c), "cashback")
        tem(lambda c: c["natureza"] == "TRANSFERENCIA_ENTRADA", "recebido")
        tem(lambda c: d(c).startswith("Débito em conta"), "Débito em conta")
        tem(lambda c: d(c) == "", "vazio")
        tem(lambda c: "MP *" in d(c), "prefixo MP *")
        tem(lambda c: d(c).count(" - ") >= 2 and c["estabelecimento"] and " - " in c["estabelecimento"], "' - ' interno")
        tem(lambda c: c["natureza"] == "DESPESA" and c["valor_centavos"] > 0 and c["sinal_inconsistente"],
            "valor positivo em despesa")
        tem(lambda c: c["natureza"] == "RENDA", "salário")
        tem(lambda c: c["natureza"] == "PAGAMENTO_BOLETO", "boleto")

    def test_statement_samples_are_consistent(self):
        amostras = export_android.build_statement_samples()
        self.assertEqual(set(amostras["esperado"]), set(amostras["arquivos"]))
        for nome, linhas in amostras["esperado"].items():
            self.assertEqual(len(linhas), 8)
        bruto = amostras["arquivos"]["extrato_ponto_e_virgula_cp1252.csv"]
        self.assertIn("-1.234,56".encode("cp1252"), bruto)
        self.assertTrue(amostras["arquivos"]["extrato_virgula.csv"].startswith(b"\xef\xbb\xbf"))


if __name__ == "__main__":
    unittest.main()
