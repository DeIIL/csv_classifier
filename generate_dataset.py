from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dataset_generator.config import SEED
from dataset_generator.generator import DatasetGenerator, export_dataset
from dataset_generator.validation import validate_frames, validate_outputs


def main() -> int:
    parser = argparse.ArgumentParser(description="Gera o dataset sintético CSV Classifier.")
    parser.add_argument("--output", default=str(ROOT / "datasets"), help="Diretório de saída dos CSVs.")
    parser.add_argument("--seed", type=int, default=SEED, help="Seed para reprodutibilidade (padrão: 42).")
    args = parser.parse_args()

    output_dir = Path(args.output).resolve()
    generator = DatasetGenerator(seed=args.seed)
    transactions, users, categories = generator.generate()
    errors = validate_frames(transactions, users)
    if errors:
        print("Falha na validação antes da exportação:")
        for error in errors:
            print(f" - {error}")
        return 1

    sampled = generator.sample_labeled_descriptions()
    paths = export_dataset(transactions, users, categories, output_dir, sampled=sampled)
    output_errors, summary = validate_outputs(output_dir)
    if output_errors:
        print("Arquivos gerados, mas a validação encontrou problemas:")
        for error in output_errors:
            print(f" - {error}")
        return 1

    print("Dataset gerado e validado com sucesso.")
    print(f"Seed: {args.seed}")
    print(f"Diretório: {output_dir}")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("\nArquivos principais:")
    for key, path in paths.items():
        print(f"{key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
