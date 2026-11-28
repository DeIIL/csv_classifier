"""Treina um classificador de categorias financeiras a partir de descrições.

Uso, a partir da raiz do projeto:
    python train_classifier.py \
        --data datasets/training/transactions_labeled.csv \
        --output-dir artifacts/classifier

O dataset esperado deve ser um CSV separado por ponto e vírgula, com as colunas:
    descricao, categoria, user_id, estabelecimento
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# O pickle referencia csv_classifier.description_normalizer; por isso src
# entra no sys.path e o import nunca usa o prefixo "src.".
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from csv_classifier.description_normalizer import normalize_texts

C_GRID = [0.5, 1, 2, 4, 8]
THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(13)]  # 0.30 ... 0.90


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Treina um classificador de categorias de transações financeiras."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("datasets/training/transactions_labeled.csv"),
        help="Caminho do CSV rotulado (separador ;).",
    )
    parser.add_argument(
        "--group-by",
        choices=["estabelecimento", "descricao", "user_id"],
        default="estabelecimento",
        help=("Agrupamento da validação: estabelecimento testa comerciantes não "
              "vistos; descricao evita textos idênticos; user_id testa usuários "
              "não vistos."),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/classifier"),
        help="Pasta onde serão salvos modelo e resultados.",
    )
    return parser.parse_args()


def load_dataset(path: Path, group_by: str = "estabelecimento") -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset não encontrado: {path.resolve()}\n"
            "Confira o caminho passado em --data."
        )

    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")

    required_columns = {"descricao", "categoria", "user_id", group_by}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes no CSV: {sorted(missing)}")

    cols = sorted(required_columns)
    df = df.dropna(subset=cols).copy()
    for column in cols:
        df[column] = df[column].astype(str).str.strip()
    for column in cols:
        df = df[df[column] != ""]
    df = df.reset_index(drop=True)

    if df.empty:
        raise ValueError("O dataset ficou vazio após a limpeza dos campos obrigatórios.")
    if df["categoria"].nunique() < 2:
        raise ValueError("O treinamento exige pelo menos duas categorias diferentes.")
    if df[group_by].nunique() < 5:
        raise ValueError("A validação com 5 folds exige pelo menos 5 grupos.")
    return df


def build_model(C: float = 1.0) -> Pipeline:
    # normalize: limpeza textual dentro do pipeline (aceita texto bruto).
    # features: TF-IDF de palavras (1-2) + caracteres (3-5) para tolerar
    # variações ortográficas de estabelecimentos nunca vistos.
    return Pipeline(
        steps=[
            ("normalize", FunctionTransformer(normalize_texts, validate=False)),
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                analyzer="word",
                                ngram_range=(1, 2),
                                min_df=2,
                                sublinear_tf=True,
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                min_df=2,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced", max_iter=3000, C=C, random_state=42
                ),
            ),
        ]
    )


def grouped_splits(df: pd.DataFrame, groups, splitter=None):
    """Gera (treino, teste) sem compartilhar grupos entre os dois lados."""
    if splitter is None:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    groups = pd.Series(np.asarray(groups))
    for train_idx, test_idx in splitter.split(df["descricao"], df["categoria"], groups=groups):
        overlap = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
        if overlap:
            raise RuntimeError(f"Vazamento de grupos entre treino e teste: {list(overlap)[:5]}")
        yield train_idx, test_idx


def cross_validate_grouped(df: pd.DataFrame, groups, C: float):
    """Retorna métricas por fold e probabilidades out-of-fold (ordem de df)."""
    X, y = df["descricao"], df["categoria"]
    classes = np.array(sorted(y.unique()))
    oof = np.zeros((len(df), len(classes)))
    rows = []
    for fold, (tr, te) in enumerate(grouped_splits(df, groups), start=1):
        model = build_model(C).fit(X.iloc[tr], y.iloc[tr])
        proba = model.predict_proba(X.iloc[te])
        # Um fold pode não ver alguma classe; alinha às colunas globais.
        idx = np.searchsorted(classes, model.classes_)
        oof[np.ix_(te, idx)] = proba
        pred = model.classes_[proba.argmax(axis=1)]
        rows.append(
            {
                "fold": fold,
                "C": C,
                "n_train": len(tr),
                "n_test": len(te),
                "accuracy": accuracy_score(y.iloc[te], pred),
                "macro_f1": f1_score(y.iloc[te], pred, average="macro", zero_division=0),
            }
        )
    return pd.DataFrame(rows), oof


def select_threshold(
    oof_proba: np.ndarray,
    y_true: np.ndarray,
    classes: np.ndarray,
    margin: float = 0.10,
    target_precision: float = 0.90,
):
    """Menor limiar cuja precisão automática atinge o alvo (0.90 se nenhum)."""
    oof_proba = np.asarray(oof_proba)
    y_true = np.asarray(y_true)
    order = np.sort(oof_proba, axis=1)
    top1 = order[:, -1]
    top2 = order[:, -2] if oof_proba.shape[1] > 1 else np.zeros(len(top1))
    pred = np.asarray(classes)[oof_proba.argmax(axis=1)]
    ok = pred == y_true
    rows = []
    for t in THRESHOLDS:
        auto = (top1 >= t - 1e-9) & ((top1 - top2) >= margin - 1e-9)
        n = int(auto.sum())
        rows.append(
            {
                "threshold": t,
                "coverage": n / len(top1) if len(top1) else 0.0,
                "precision": float(ok[auto].mean()) if n else 0.0,
            }
        )
    table = pd.DataFrame(rows)
    meets = table[(table["coverage"] > 0) & (table["precision"] >= target_precision)]
    chosen = float(meets["threshold"].iloc[0]) if len(meets) else 0.90
    return chosen, table


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.data, args.group_by)
    y = df["categoria"]
    groups = df[args.group_by]
    classes = np.array(sorted(y.unique()))

    print("=== Dataset carregado ===")
    print(f"Registros: {len(df)}  Categorias: {y.nunique()}  "
          f"Grupos ({args.group_by}): {groups.nunique()}")

    fold_frames, oof_by_c, summary = [], {}, []
    for C in C_GRID:
        folds, oof = cross_validate_grouped(df, groups, C)
        fold_frames.append(folds)
        oof_by_c[C] = oof
        summary.append(
            {
                "C": C,
                "f1_mean": folds["macro_f1"].mean(),
                "f1_std": folds["macro_f1"].std(ddof=0),
                "acc_mean": folds["accuracy"].mean(),
                "acc_std": folds["accuracy"].std(ddof=0),
            }
        )
        s = summary[-1]
        print(f"C={C:<4} macro-F1 {s['f1_mean']:.4f} ± {s['f1_std']:.4f}  "
              f"acc {s['acc_mean']:.4f} ± {s['acc_std']:.4f}")
    pd.concat(fold_frames).to_csv(
        args.output_dir / "cv_folds.csv", sep=";", index=False, encoding="utf-8"
    )

    best = max(summary, key=lambda s: s["f1_mean"])
    best_c = best["C"]
    oof = oof_by_c[best_c]
    oof_pred = classes[oof.argmax(axis=1)]
    print(f"\nC escolhido: {best_c}")

    labels = list(classes)
    report = classification_report(y, oof_pred, labels=labels, zero_division=0)
    oof_acc = accuracy_score(y, oof_pred)
    oof_bal = balanced_accuracy_score(y, oof_pred)
    print(report)

    threshold, table = select_threshold(oof, y.to_numpy(), classes)
    table.to_csv(args.output_dir / "threshold_table.csv", sep=";", index=False, encoding="utf-8")
    row = table[np.isclose(table["threshold"], threshold)].iloc[0]
    met = bool(((table["coverage"] > 0) & (table["precision"] >= 0.90)).any())
    print(f"Limiar escolhido: {threshold:.2f} (cobertura {row['coverage']:.3f}, "
          f"precisão {row['precision']:.3f})")

    # Predições OOF e matriz de confusão (substituem os antigos splits).
    pd.DataFrame(
        {
            "descricao": df["descricao"],
            args.group_by: groups,
            "categoria_real": y,
            "categoria_prevista": oof_pred,
            "confianca": oof.max(axis=1),
            "acertou": oof_pred == y.to_numpy(),
        }
    ).to_csv(args.output_dir / "oof_predictions.csv", sep=";", index=False, encoding="utf-8")
    for stale in ("train_split.csv", "test_split.csv", "test_predictions.csv"):
        (args.output_dir / stale).unlink(missing_ok=True)
    pd.DataFrame(
        confusion_matrix(y, oof_pred, labels=labels), index=labels, columns=labels
    ).to_csv(args.output_dir / "confusion_matrix.csv", sep=";", encoding="utf-8")

    model = build_model(best_c).fit(df["descricao"], y)
    joblib.dump(model, args.output_dir / "financial_transaction_classifier.joblib")

    lines = [
        f"Registros totais: {len(df)}",
        f"Agrupamento: {args.group_by} ({groups.nunique()} grupos)",
        "Validação: StratifiedGroupKFold 5 folds (shuffle, random_state=42)",
        "",
        "Resultados por C (média ± desvio entre folds):",
    ]
    for s in summary:
        lines.append(
            f"  C={s['C']}: macro-F1 {s['f1_mean']:.4f} ± {s['f1_std']:.4f} | "
            f"accuracy {s['acc_mean']:.4f} ± {s['acc_std']:.4f}"
        )
    lines += [
        "",
        f"C escolhido: {best_c}",
        f"Macro-F1 (média dos folds): {best['f1_mean']:.4f} ± {best['f1_std']:.4f}",
        f"Accuracy OOF: {oof_acc:.4f} | Balanced accuracy OOF: {oof_bal:.4f}",
        "",
        f"Limiar de confiança escolhido: {threshold:.2f} (margem 0.10)",
        f"Cobertura no limiar: {row['coverage']:.4f}",
        f"Precisão no limiar: {row['precision']:.4f}",
    ]
    if not met:
        lines.append("AVISO: nenhum limiar atingiu precisão 0.90; usando 0.90 por padrão.")
    lines += ["", "Relatório por categoria (predições out-of-fold):", report]
    (args.output_dir / "metrics.txt").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nArquivos salvos em: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
