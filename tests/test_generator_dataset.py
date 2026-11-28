import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset_generator.config import CATEGORIES
from dataset_generator.descriptions import REAL_MERCHANT_BLOCKLIST, is_blocked
from dataset_generator.generator import DatasetGenerator, export_dataset
from dataset_generator.validation import validate_outputs


def generate_into(output_dir: Path, seed: int = 42) -> None:
    generator = DatasetGenerator(seed=seed)
    transactions, users, categories = generator.generate()
    sampled = generator.sample_labeled_descriptions()
    export_dataset(transactions, users, categories, output_dir, sampled=sampled)


class GeneratorDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls._tmp.name) / "a"
        generate_into(cls.out)
        cls.path = cls.out / "training" / "transactions_labeled.csv"
        cls.training = pd.read_csv(cls.path, sep=";", encoding="utf-8-sig")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_training_columns(self):
        self.assertEqual(
            list(self.training.columns),
            ["transaction_id", "descricao", "categoria", "subcategoria", "estabelecimento", "user_id", "origem"],
        )
        self.assertEqual(set(self.training["origem"]), {"simulacao", "amostragem"})
        self.assertFalse(self.training["estabelecimento"].isna().any())

    def test_training_size_and_diversity(self):
        self.assertGreaterEqual(len(self.training), 8000)
        self.assertGreaterEqual(self.training["estabelecimento"].nunique(), 2000)
        counts = self.training["categoria"].value_counts()
        for category in CATEGORIES:
            self.assertGreaterEqual(counts.get(category, 0), 300, category)

    def test_training_formats(self):
        for prefix in ("Pix enviado", "Compra débito", "Boleto pago"):
            self.assertFalse(self.training["descricao"].str.startswith(prefix).any(), prefix)

    def test_no_real_merchants(self):
        for name in self.training["estabelecimento"].unique():
            self.assertNotIn(name, REAL_MERCHANT_BLOCKLIST)
            self.assertFalse(is_blocked(name), name)

    def test_validation_passes(self):
        errors, _ = validate_outputs(self.out)
        self.assertEqual(errors, [])

    def test_sample_rows(self):
        sampled = self.training[self.training["origem"] == "amostragem"]
        self.assertTrue((sampled["user_id"] == "AMOSTRA").all())
        self.assertTrue(sampled["transaction_id"].str.startswith("AMS_").all())
        self.assertEqual(sampled["transaction_id"].iloc[0], "AMS_000001")

    def test_users_have_habitual_merchants(self):
        generator = DatasetGenerator(seed=42)
        generator.create_users()
        user = generator.users[0]
        seen = {generator.merchant_for_user(user, "Alimentação", "Restaurante") for _ in range(300)}
        self.assertTrue(2 <= len(seen) <= 6)

    def test_seed_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            second = Path(tmp) / "b"
            generate_into(second)
            self.assertEqual(
                self.path.read_bytes(),
                (second / "training" / "transactions_labeled.csv").read_bytes(),
            )


if __name__ == "__main__":
    unittest.main()
