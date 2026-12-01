"""Exporta o modelo treinado e dados "golden" sintéticos para o app Android (MotApp).

Uso, a partir da raiz do projeto:
    python export_android.py \
        --out-model ../MotApp/app/src/main/assets/ia/extrato/modelo_extrato.json \
        --out-test-dir ../MotApp/app/src/test/resources/ia/extrato

Somente dados sintéticos são usados: descrições do CSV de treino (origem
simulacao/amostragem) e casos escritos à mão com nomes/CPF/CNPJ fictícios.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from csv_classifier.constants import (  # noqa: E402
    CATEGORIA_TRANSFERENCIA_PESSOAS,
    LIMIAR_CONFIANCA_PADRAO,
    LIMIAR_MARGEM_PADRAO,
    Direcao,
    StatusClassificacao,
)
from csv_classifier.description_normalizer import (  # noqa: E402
    extract_merchant_name,
    model_text,
    normalize_description,
)
from csv_classifier.nature_rules import identify_nature  # noqa: E402
from csv_classifier.person_transfer import is_person_transfer  # noqa: E402
from dataset_generator.descriptions import is_blocked  # noqa: E402

MODEL_PATH = ROOT / "artifacts" / "classifier" / "financial_transaction_classifier.joblib"
TRAINING_CSV = ROOT / "datasets" / "training" / "transactions_labeled.csv"
VERSAO = 2  # v2: entrada do modelo = model_text (sem banco recebedor em Pix/TED)
N_AMOSTRAS = 280
SEED = 42

_BANCO = "NU PAGAMENTOS - IP (0260) Agência: 1 Conta: 1234567-8"

# (descrição, valor_centavos) escritos à mão, todos fictícios.
CASOS_MANUAIS: list[tuple[str, int]] = [
    (f"Transferência enviada pelo Pix - Fulano de Tal - •••.123.456-•• - {_BANCO}", -15000),
    (f"Transferência enviada pelo Pix - Beltrano Souza Lima - 123.456.789-00 - {_BANCO}", -2500),
    ("Transferência enviada pelo Pix - Joao Souza (Transferência enviada)", -8000),
    (f"Transferência enviada pelo Pix - Maria de Sá - •••.456.789-•• - {_BANCO}", -4200),
    (f"Transferência enviada pelo Pix - Maria de Sa - •••.456.789-•• - {_BANCO}", -4200),
    (f"Transferência enviada pelo Pix - PADARIA FICTICIA LTDA - 11.222.333/0001-81 - {_BANCO}", -3590),
    (f"Transferência enviada pelo Pix - MERCEARIA EXEMPLO ME - 11.222.333/0001-81 - {_BANCO}", -1250),
    (f"Transferência Recebida - Fulano de Tal - •••.123.456-•• - {_BANCO}", 20000),
    (f"Transferência recebida pelo Pix - Maria de Sá - •••.456.789-•• - {_BANCO}", 5000),
    ("Aplicação RDB", -100000),
    ("Resgate RDB", 100000),
    ("Pagamento de fatura", -154321),
    ("Estorno de compra no débito - LOJA FICTICIA", 2990),
    ("Cashback Nubank - Programa Exemplo", 350),
    (f"Reembolso recebido pelo Pix - Fulano de Tal - •••.123.456-•• - {_BANCO}", 1800),
    ("Débito em conta", -999),
    ("Débito em conta", 999),
    ("", -1000),
    ("Compra no débito - MP *LOJA EXEMPLO", -4590),
    ("Compra no débito - PAG*RESTAURANTE FICTICIO", -6700),
    ("Compra no débito - LOJA FICTICIA - FILIAL CENTRO", -1990),
    ("Compra no débito - CAFÉ DA PRAÇA", -1350),
    ("Compra no débito - PADARIA FICTICIA", 1500),
    ("Compra no débito - PADARIA FICTICIA", -1500),
    ("Salário - EMPRESA FICTICIA S.A", 450000),
    ("Crédito recebido - EMPRESA FICTICIA S.A", 120000),
    ("Salário - EMPRESA FICTICIA S.A", -450000),
    ("Pagamento de boleto efetuado - CONCESSIONARIA EXEMPLO S.A", -18990),
    ("Pagamento de fatura", 154321),
    ("Aplicação RDB", 100000),
    ("Débito automático - ACADEMIA EXEMPLO", -12990),
    (f"Transferência enviada pelo Pix - Ana Paula Ferreira - •••.987.654-•• - {_BANCO}", -30000),
]


def load_model():
    return joblib.load(MODEL_PATH)


def _g(x: float) -> float:
    return float(f"{x:.7g}")


def build_model_json(model) -> dict:
    features = model.named_steps["features"]
    clf = model.named_steps["classifier"]
    vetorizadores = []
    for nome, vec in features.transformer_list:
        assert vec.norm == "l2" and vec.use_idf and vec.lowercase
        vocab = {t: int(i) for t, i in sorted(vec.vocabulary_.items())}
        vetorizadores.append(
            {
                "nome": nome,
                "analyzer": vec.analyzer,
                "ngram": list(vec.ngram_range),
                "vocabulario": vocab,
                "idf": [_g(v) for v in vec.idf_],
                "sublinear_tf": bool(vec.sublinear_tf),
            }
        )
    return {
        "versao": VERSAO,
        "classes": [str(c) for c in clf.classes_],
        "limiar_confianca": LIMIAR_CONFIANCA_PADRAO,
        "limiar_margem": LIMIAR_MARGEM_PADRAO,
        "categoria_pessoas": CATEGORIA_TRANSFERENCIA_PESSOAS,
        "vetorizadores": vetorizadores,
        "coef": [[_g(v) for v in linha] for linha in clf.coef_],
        "intercept": [_g(v) for v in clf.intercept_],
    }


def _natureza(descricao: str, normalizada: str, centavos: int) -> dict:
    direcao = Direcao.ENTRADA if centavos > 0 else Direcao.SAIDA
    df = pd.DataFrame(
        [
            {
                "descricao_original": descricao,
                "descricao_normalizada": normalizada,
                "valor_original": centavos / 100,
                "direcao": direcao,
                "status_classificacao": None,
            }
        ]
    )
    r = identify_nature(df).iloc[0]
    return {
        "natureza": str(r["natureza"]),
        "tratamento": str(r["tratamento_financeiro"]),
        "sinal_inconsistente": r["status_classificacao"] == StatusClassificacao.REVISAO_NECESSARIA,
    }


def _caso(model, descricao: str, centavos: int) -> dict:
    normalizada = normalize_description(descricao)
    caso = {
        "descricao": descricao,
        "valor_centavos": centavos,
        "normalizada": normalizada,
        "texto_modelo": model_text(descricao),
        "estabelecimento": extract_merchant_name(descricao),
    }
    caso.update(_natureza(descricao, normalizada, centavos))
    caso["pessoa"] = bool(is_person_transfer(descricao))
    # O pipeline normaliza internamente; o app normaliza uma vez e infere.
    caso["probabilidades"] = [_g(p) for p in model.predict_proba([descricao])[0]]
    return caso


def build_golden(model) -> dict:
    df = pd.read_csv(TRAINING_CSV, sep=";", encoding="utf-8-sig")
    assert set(df["origem"].unique()) <= {"simulacao", "amostragem"}, "CSV de treino não sintético"
    df = df.dropna(subset=["descricao"]).drop_duplicates("descricao")
    seguro = ~df["descricao"].map(is_blocked)
    seguro &= ~df["estabelecimento"].fillna("").map(is_blocked)
    amostra = df[seguro].sample(N_AMOSTRAS, random_state=SEED)

    rng = random.Random(SEED)
    casos = []
    for i, desc in enumerate(amostra["descricao"].tolist()):
        centavos = -rng.randint(500, 50000)
        base = _natureza(desc, normalize_description(desc), centavos)
        if base["sinal_inconsistente"]:
            centavos = -centavos  # sinal coerente com a natureza
        if i % 25 == 24:  # alguns com sinal trocado de propósito
            centavos = -centavos
        casos.append(_caso(model, desc, centavos))
    for desc, centavos in CASOS_MANUAIS:
        casos.append(_caso(model, desc, centavos))
    return {"casos": casos}


# --- extratos sintéticos para o teste do leitor --------------------------------

_LINHAS_VIRGULA = [
    ("2026-11-03", -4590, "00000000-0000-4000-8000-000000000001", "Compra no débito - CAFÉ DA PRAÇA"),
    ("2026-11-04", 450000, "00000000-0000-4000-8000-000000000002", "Salário - EMPRESA FICTICIA S.A"),
    ("2026-11-05", -15000, "00000000-0000-4000-8000-000000000003",
     "Transferência enviada pelo Pix - Fulano de Tal - •••.123.456-•• - NU PAGAMENTOS - IP (0260) Agência: 1 Conta: 1234567-8"),
    ("2026-11-06", 20000, "00000000-0000-4000-8000-000000000004",
     "Transferência Recebida - Maria de Sá - •••.456.789-•• - NU PAGAMENTOS - IP (0260) Agência: 1 Conta: 1234567-8"),
    ("2026-11-07", -100000, "00000000-0000-4000-8000-000000000005", "Aplicação RDB"),
    ("2026-11-08", 100000, "00000000-0000-4000-8000-000000000006", "Resgate RDB"),
    ("2026-11-09", -154321, "00000000-0000-4000-8000-000000000007", "Pagamento de fatura"),
    ("2026-11-10", -1990, "00000000-0000-4000-8000-000000000008", "Compra no débito - LOJA FICTICIA, FILIAL CENTRO"),
]

_LINHAS_PONTO_E_VIRGULA = [
    ("2026-10-01", -123456, "00000000-0000-4000-8000-000000000011", "Pagamento de boleto efetuado - CONCESSIONARIA EXEMPLO S.A"),
    ("2026-10-02", 2990, "00000000-0000-4000-8000-000000000012", "Estorno de compra no débito - LOJA FICTICIA"),
    ("2026-10-03", 350, "00000000-0000-4000-8000-000000000013", "Cashback Nubank - Programa Exemplo"),
    ("2026-10-04", -999, "00000000-0000-4000-8000-000000000014", "Débito em conta"),
    ("2026-10-05", -6700, "00000000-0000-4000-8000-000000000015", "Compra no débito - MP *LOJA EXEMPLO; FILIAL; NORTE"),
    ("2026-10-06", -12990, "00000000-0000-4000-8000-000000000016", "Débito automático - ACADEMIA EXEMPLO"),
    ("2026-10-07", -8000, "00000000-0000-4000-8000-000000000017", "Transferência enviada pelo Pix - Joao Souza (Transferência enviada)"),
    ("2026-10-08", 120000, "00000000-0000-4000-8000-000000000018", "Crédito recebido - EMPRESA FICTICIA S.A"),
]


def _data_br(iso: str) -> str:
    a, m, d = iso.split("-")
    return f"{d}/{m}/{a}"


def _valor(centavos: int, decimal: str, milhar: str) -> str:
    sinal = "-" if centavos < 0 else ""
    inteiro, frac = divmod(abs(centavos), 100)
    return f"{sinal}{inteiro:,}".replace(",", milhar) + f"{decimal}{frac:02d}"


def _render(linhas, delim: str, decimal: str, milhar: str) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=delim, lineterminator="\n")
    w.writerow(["Data", "Valor", "Identificador", "Descrição"])
    for iso, cent, ident, desc in linhas:
        w.writerow([_data_br(iso), _valor(cent, decimal, milhar), ident, desc])
    return buf.getvalue()


def build_statement_samples() -> dict:
    n1, n2 = "extrato_virgula.csv", "extrato_ponto_e_virgula_cp1252.csv"
    arquivos = {
        n1: _render(_LINHAS_VIRGULA, ",", ".", "").encode("utf-8-sig"),
        n2: _render(_LINHAS_PONTO_E_VIRGULA, ";", ",", ".").encode("cp1252"),
    }
    esperado = {
        n: [
            {"data": iso, "valor_centavos": cent, "identificador": ident, "descricao": desc}
            for iso, cent, ident, desc in linhas
        ]
        for n, linhas in ((n1, _LINHAS_VIRGULA), (n2, _LINHAS_PONTO_E_VIRGULA))
    }
    return {"arquivos": arquivos, "esperado": esperado}


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-model", type=Path, required=True)
    p.add_argument("--out-test-dir", type=Path, required=True)
    a = p.parse_args()

    model = load_model()
    _dump(a.out_model, build_model_json(model))
    golden = build_golden(model)
    a.out_test_dir.mkdir(parents=True, exist_ok=True)
    (a.out_test_dir / "golden_extrato.json").write_text(
        json.dumps(golden, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    amostras = build_statement_samples()
    for nome, dados in amostras["arquivos"].items():
        (a.out_test_dir / nome).write_bytes(dados)
    (a.out_test_dir / "extrato_esperado.json").write_text(
        json.dumps(amostras["esperado"], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"modelo: {a.out_model.stat().st_size} bytes; golden: {len(golden['casos'])} casos")


if __name__ == "__main__":
    main()
