"""Avaliação em holdout real (extratos do Nubank rotulados manualmente).

Uso:
    python evaluate_real.py

Avalia todo tests/extrato_*.csv (gitignored). Os rótulos ficam em
datasets/real_holdout/labels.csv (gitignored; chave;categoria;subcategoria):
quando há despesas sem rótulo, as contrapartes são acrescentadas ao fim do
arquivo com a categoria em branco para preenchimento manual.
Gera datasets/real_holdout/labeled.csv e artifacts/real_holdout_report.txt
(ambos gitignored: contêm dados pessoais). Executa o pipeline com o dicionário
desligado (resultado principal, por grupo de extratos) e ligado ("dicionário
vaza o holdout").
"""

from __future__ import annotations

import sys
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import pandas as pd

from csv_classifier import identify_nature, import_statement, parse_transactions
from csv_classifier.constants import (
    CATEGORIAS_DESPESA,
    StatusClassificacao,
    TratamentoFinanceiro,
)
from csv_classifier.description_normalizer import extract_merchant_name

PESSOAS = "Transferências para pessoas"
DESCONHECIDO = "DESCONHECIDO"

TESTS_DIR = ROOT / "tests"
# Extratos cujas contrapartes eram conhecidas ao escrever o vocabulário do
# gerador: o resultado neles é otimista e é reportado à parte.
ORIGINAIS = {"extrato_out_2026.csv", "extrato_ago_2026.csv"}
CATEGORIAS_VALIDAS = set(CATEGORIAS_DESPESA) | {PESSOAS, DESCONHECIDO}
LABELS_HEADER = "chave;categoria;subcategoria\n"
MODEL_PATH = ROOT / "artifacts" / "classifier" / "financial_transaction_classifier.joblib"
MERCHANTS_PATH = ROOT / "datasets" / "reference" / "merchant_aliases.csv"
LABELED_PATH = ROOT / "datasets" / "real_holdout" / "labeled.csv"
REPORT_PATH = ROOT / "artifacts" / "real_holdout_report.txt"

LABELS_PATH = ROOT / "datasets" / "real_holdout" / "labels.csv"

LABELED_COLUMNS = [
    "arquivo", "identificador", "descricao", "categoria_esperada", "subcategoria_esperada",
]


def discover_statements(tests_dir: Path = TESTS_DIR) -> list[Path]:
    """Todos os extratos reais em tests/ (extrato_*.csv), em ordem de nome."""
    return sorted(Path(tests_dir).glob("extrato_*.csv"))


def group_of(arquivo: str) -> str:
    return "originais" if Path(arquivo).name in ORIGINAIS else "novos"


def load_labels(path: Path = LABELS_PATH) -> dict[str, tuple[str, str | None]]:
    """Carrega os rótulos (chave;categoria;subcategoria) do arquivo local gitignored.

    Linhas com categoria em branco ainda não foram rotuladas e são ignoradas.
    """
    if not Path(path).exists():
        return {}
    df = pd.read_csv(path, sep=";", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df = df[df["categoria"].str.strip() != ""]
    invalidas = sorted(set(df["categoria"].str.strip()) - CATEGORIAS_VALIDAS)
    if invalidas:
        raise ValueError(
            f"Categorias inválidas em {path}: {invalidas}. "
            f"Use uma de: {sorted(CATEGORIAS_VALIDAS)}"
        )
    return {
        r["chave"]: (r["categoria"].strip(), r["subcategoria"].strip() or None)
        for _, r in df.iterrows()
    }


def append_missing_labels(path: Path, keys: list[str]) -> int:
    """Acrescenta 'chave;;' para cada chave ainda ausente do arquivo. Retorna quantas entraram."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    texto = path.read_text(encoding="utf-8-sig") if path.exists() else LABELS_HEADER
    if texto and not texto.endswith("\n"):
        texto += "\n"
    existentes = {linha.split(";", 1)[0] for linha in texto.splitlines()[1:]}
    novas = []
    for k in keys:
        k = k.replace(";", " ")
        if k not in existentes and k not in novas:
            novas.append(k)
    texto += "".join(f"{k};;\n" for k in novas)
    path.write_text(texto, encoding="utf-8")
    return len(novas)


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.casefold()


def _stage1(statement: Path) -> pd.DataFrame:
    df = identify_nature(parse_transactions(import_statement(statement)))
    return df[df["tratamento_financeiro"] == TratamentoFinanceiro.DESPESA].copy()


def build_holdout(
    statements: list[Path], labels: dict[str, tuple[str, str | None]]
) -> pd.DataFrame:
    """Rotula as despesas (as que chegam à Etapa 2) de cada extrato."""
    norm_keys = [(_norm(k), k) for k in labels]
    rows: list[dict] = []
    unlabeled: list[str] = []
    for st in statements:
        for _, r in _stage1(Path(st)).iterrows():
            desc = r["descricao_original"]
            nd = _norm(desc)
            key = next((orig for nk, orig in norm_keys if nk in nd), None)
            if key is None:
                unlabeled.append(f"{Path(st).name}:{r['identificador']}:{desc}")
                continue
            cat, sub = labels[key]
            rows.append({
                "arquivo": Path(st).name,
                "identificador": r["identificador"],
                "descricao": desc,
                "chave": key,
                "categoria_esperada": cat,
                "subcategoria_esperada": sub,
            })
    if unlabeled:
        raise ValueError(
            "Linhas da Etapa 2 sem rótulo:\n  " + "\n  ".join(unlabeled)
        )
    return pd.DataFrame(
        rows,
        columns=["arquivo", "identificador", "descricao", "chave",
                 "categoria_esperada", "subcategoria_esperada"],
    )


def missing_label_keys(
    statements: list[Path], labels: dict[str, tuple[str, str | None]]
) -> list[str]:
    """Uma chave por contraparte das despesas (Etapa 2) que nenhum rótulo cobre."""
    cobertas = [_norm(k) for k in labels]
    faltando: list[str] = []
    for st in statements:
        for _, r in _stage1(Path(st)).iterrows():
            desc = r["descricao_original"]
            nd = _norm(desc)
            if any(k in nd for k in cobertas):
                continue
            chave = extract_merchant_name(desc) or str(desc).strip()
            faltando.append(chave)
            cobertas.append(_norm(chave))
    return faltando


def _is_correct(row: pd.Series) -> bool:
    if row["categoria_esperada"] == DESCONHECIDO:
        return False  # classificar sem evidência é anti-objetivo
    return row["categoria_prevista"] == row["categoria_esperada"]


def score(pred: pd.DataFrame) -> dict:
    """Métricas do holdout. `pred` precisa de: chave, categoria_esperada,
    categoria_prevista, status_classificacao, fonte (dictionary|person_rule|ml)."""
    is_person = pred["categoria_esperada"] == PESSOAS
    ml = pred[(pred["fonte"] == "ml") & ~is_person]
    auto = ml[ml["status_classificacao"] == StatusClassificacao.CLASSIFICADA]
    correct = auto.apply(_is_correct, axis=1) if len(auto) else pd.Series([], dtype=bool)

    precision_rows = float(correct.mean()) if len(auto) else None
    if len(auto):
        by_key = correct.groupby(auto["chave"]).all()
        precision_cp = float(by_key.mean())
    else:
        precision_cp = None

    person = pred[is_person]
    desc = pred[pred["categoria_esperada"] == DESCONHECIDO]
    return {
        "ml_rows": int(len(ml)),
        "ml_auto": int(len(auto)),
        "ml_precision_rows": precision_rows,
        "ml_precision_counterparty": precision_cp,
        "ml_review_rate": float((len(ml) - len(auto)) / len(ml)) if len(ml) else None,
        "desconhecido_to_review": int(
            (desc["status_classificacao"] == StatusClassificacao.REVISAO_NECESSARIA).sum()
        ),
        "person_expected": int(len(person)),
        "person_hits": int(
            ((person["fonte"] == "person_rule")
             & (person["categoria_prevista"] == PESSOAS)).sum()
        ),
        "person_leaked_to_ml": int((person["fonte"] == "ml").sum()),
    }


def _source(obs) -> str:
    obs = "" if pd.isna(obs) else str(obs)
    if obs.startswith("Classificado por dicionário de estabelecimentos"):
        return "dictionary"
    if obs.startswith("Transferência para pessoa física"):
        return "person_rule"
    return "ml"


def predict(holdout: pd.DataFrame, merchants_path: Path) -> pd.DataFrame:
    """Roda o pipeline completo em cada extrato e junta com os rótulos."""
    from classify_statement import run_pipeline

    parts = []
    for arquivo in holdout["arquivo"].unique():
        enriched, _, _ = run_pipeline(
            TESTS_DIR / arquivo,
            output_dir=None,
            model_path=MODEL_PATH,
            merchants_path=merchants_path,
        )
        enriched = enriched[
            ["identificador", "categoria_prevista", "subcategoria", "confianca",
             "status_classificacao", "observacao"]
        ].copy()
        enriched["arquivo"] = arquivo
        parts.append(enriched)
    preds = pd.concat(parts, ignore_index=True)
    out = holdout.merge(preds, on=["arquivo", "identificador"], how="left")
    out["fonte"] = out["observacao"].map(_source)
    return out


def _table(pred: pd.DataFrame) -> str:
    cols = ["chave", "categoria_esperada", "categoria_prevista", "confianca",
            "status_classificacao", "fonte"]
    t = pred[cols].copy()
    t["confianca"] = t["confianca"].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}")
    return t.to_string(index=False)


def scores_by_group(pred: pd.DataFrame) -> dict[str, dict]:
    """Métricas do total e de cada grupo de extratos (originais/novos)."""
    out = {"total": score(pred)}
    for grupo, sub in pred.groupby(pred["arquivo"].map(group_of)):
        out[grupo] = score(sub.reset_index(drop=True))
    return out


def main() -> None:
    statements = discover_statements()
    if not statements:
        sys.exit(f"Nenhum extrato encontrado em {TESTS_DIR} (extrato_*.csv).")
    labels = load_labels()
    faltando = missing_label_keys(statements, labels)
    if faltando:
        novas = append_missing_labels(LABELS_PATH, faltando)
        sys.exit(
            f"{len(faltando)} contrapartes de despesas ainda sem rótulo "
            f"({novas} acrescentadas agora ao fim de {LABELS_PATH}, com a categoria em branco).\n"
            "Preencha a coluna categoria e rode de novo. Categorias válidas:\n  "
            + "\n  ".join(sorted(CATEGORIAS_VALIDAS))
            + f"\nUse {DESCONHECIDO} quando não houver como saber o tipo do gasto."
        )

    holdout = build_holdout(statements, labels)
    LABELED_PATH.parent.mkdir(parents=True, exist_ok=True)
    holdout[LABELED_COLUMNS].to_csv(
        LABELED_PATH, sep=";", index=False, encoding="utf-8"
    )

    with tempfile.TemporaryDirectory() as tmp:
        empty = Path(tmp) / "empty_merchants.csv"
        empty.write_text("nome;aliases;categoria;subcategoria;origem\n", encoding="utf-8")
        off = predict(holdout, empty)
    on = predict(holdout, MERCHANTS_PATH)

    s_off, s_on = scores_by_group(off), score(on)
    arquivos = ", ".join(f"{p.name} ({group_of(p.name)})" for p in statements)
    linhas = [f"Extratos: {arquivos}", "", "=== Pipeline sem dicionário (resultado principal) ==="]
    for grupo, sc in s_off.items():
        linhas.append(f"[{grupo}] {sc}")
    text = "\n".join(linhas + [
        "",
        _table(off),
        "",
        "=== Pipeline (dictionary leaks the holdout) ===",
        str(s_on),
        "",
        _table(on),
        "",
    ])
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text, encoding="utf-8")
    for grupo, sc in s_off.items():
        print(f"dictionary off [{grupo}]:", sc)
    print("dictionary on (leaks the holdout):", s_on)
    print(f"Relatório: {REPORT_PATH}")


if __name__ == "__main__":
    main()
