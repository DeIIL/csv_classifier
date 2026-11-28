"""CSV Classifier — Pipeline Integrado de Classificação Financeira (v1.1).

Orquestra todo o fluxo de classificação de extratos do Nubank:
1. Importação e validação estrutural do CSV (delimitador e encoding automáticos).
2. Parsing de datas e valores monetários com preservação dos dados originais.
3. Normalização textual e extração de estabelecimentos comerciais.
4. Etapa 1: Identificação determinística de natureza contábil e tratamento financeiro.
5. Etapa 2: Classificação supervisionada de despesas (dicionário auxiliar + ML TF-IDF).
6. Cálculo de saldo acumulado da conta corrente e indicadores financeiros.
7. Auditoria e validação de consistência do DataFrame final.
8. Exportação do extrato enriquecido, pendências de revisão e resumo financeiro.

"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Garantir que a pasta 'src' esteja acessível no path de importação
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd

from csv_classifier import (
    ExpenseClassifier,
    MerchantDictionary,
    StatusClassificacao,
    calculate_balance,
    calculate_indicators,
    export_enriched_statement,
    export_financial_summary,
    export_pending_review,
    generate_validation_report,
    identify_nature,
    import_statement,
    parse_transactions,
)
from csv_classifier.constants import (
    LIMIAR_CONFIANCA_PADRAO,
    LIMIAR_MARGEM_PADRAO,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Processa e classifica extratos de conta corrente do Nubank (Arquitetura v1.1)."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Caminho para o arquivo CSV do extrato bancário Nubank.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=Path("output"),
        help="Diretório onde serão salvos os arquivos exportados (padrão: output/).",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=Path,
        default=Path("artifacts/classifier/financial_transaction_classifier.joblib"),
        help="Caminho para o modelo treinado .joblib.",
    )
    parser.add_argument(
        "--merchants",
        type=Path,
        default=Path("datasets/reference/merchant_aliases.csv"),
        help="Caminho para o CSV do dicionário de estabelecimentos.",
    )
    parser.add_argument(
        "--initial-balance",
        "-b",
        type=float,
        default=0.0,
        help="Saldo inicial da conta corrente para cálculo do saldo acumulado (padrão: 0.00).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=LIMIAR_CONFIANCA_PADRAO,
        help=f"Limiar mínimo de confiança para classificação automática (padrão: {LIMIAR_CONFIANCA_PADRAO}).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=LIMIAR_MARGEM_PADRAO,
        help=f"Margem mínima entre 1º e 2º scores para aceitar classificação (padrão: {LIMIAR_MARGEM_PADRAO}).",
    )
    return parser.parse_args()


def run_pipeline(
    statement_path: Path,
    output_dir: Path | None = None,
    model_path: Path | None = None,
    merchants_path: Path | None = None,
    initial_balance: float = 0.0,
    confidence_threshold: float = LIMIAR_CONFIANCA_PADRAO,
    margin_threshold: float = LIMIAR_MARGEM_PADRAO,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, any]]:
    """Executa o pipeline completo de processamento e classificação de extrato.

    Retorna:
        Tupla contendo:
        - DataFrame enriquecido completo
        - Dicionário de indicadores financeiros
        - Dicionário com relatório de validação/auditoria
    """
    # 1. Importação
    raw_df = import_statement(statement_path)

    # 2. Parsing e normalização
    parsed_df = parse_transactions(raw_df)

    # 3. Etapa 1: Identificação de natureza
    nature_df = identify_nature(parsed_df)

    # 4. Etapa 2: Classificação de despesas
    merchant_dict = None
    if merchants_path is not None and merchants_path.is_file():
        merchant_dict = MerchantDictionary(merchants_path)

    classifier = ExpenseClassifier(
        model_path=model_path,
        merchant_dict=merchant_dict,
        confidence_threshold=confidence_threshold,
        margin_threshold=margin_threshold,
    )
    classified_df = classifier.classify(nature_df)

    # 5. Cálculo de saldo e indicadores financeiros
    enriched_df = calculate_balance(classified_df, saldo_inicial=initial_balance)
    indicators = calculate_indicators(enriched_df)

    # 6. Relatório de validação
    validation_report = generate_validation_report(enriched_df)

    # 7. Exportação de resultados (se diretório informado)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        export_enriched_statement(enriched_df, output_dir / "extrato_enriquecido.csv")
        export_pending_review(enriched_df, output_dir / "registros_para_revisao.csv")
        export_financial_summary(indicators, output_dir / "resumo_financeiro.txt")

    return enriched_df, indicators, validation_report


def main() -> None:
    args = parse_args()

    print("=" * 65)
    print("  CSV Classifier — Pipeline de Classificação Financeira (v1.1)")
    print("=" * 65)
    print(f"Arquivo de entrada:    {args.input}")
    print(f"Diretório de saída:    {args.output_dir}")
    print(f"Saldo inicial:         R$ {args.initial_balance:,.2f}")
    print(f"Limiares:              confiança >= {args.confidence:.2f}, margem >= {args.margin:.2f}")
    print("-" * 65)

    try:
        enriched_df, indicators, val_report = run_pipeline(
            statement_path=args.input,
            output_dir=args.output_dir,
            model_path=args.model,
            merchants_path=args.merchants,
            initial_balance=args.initial_balance,
            confidence_threshold=args.confidence,
            margin_threshold=args.margin,
        )
    except Exception as exc:
        print(f"\n[ERRO] Falha no processamento: {exc}", file=sys.stderr)
        sys.exit(1)

    # Exibição do resumo de execução no terminal
    print("\n[OK] Processamento concluído com sucesso!")
    print(f"\nTotal de registros processados: {len(enriched_df)}")

    # Distribuição por natureza (Etapa 1)
    print("\n--- Etapa 1: Naturezas Identificadas ---")
    nature_counts = enriched_df["natureza"].value_counts()
    for nat, count in nature_counts.items():
        print(f"  {nat:<26} {count:>3} transações")

    # Status de classificação
    print("\n--- Status de Classificação ---")
    status_counts = enriched_df["status_classificacao"].value_counts()
    for st, count in status_counts.items():
        print(f"  {st:<26} {count:>3} transações")

    # Distribuição das categorias (Etapa 2)
    cat_counts = enriched_df["categoria_prevista"].dropna().value_counts()
    if not cat_counts.empty:
        print("\n--- Etapa 2: Categorias de Despesas Previstas ---")
        for cat, count in cat_counts.items():
            print(f"  {cat:<26} {count:>3} despesas")

    # Amostra das transações
    print("\n--- Amostra das Transações (primeiras 10 linhas) ---")
    sample_cols = [
        c
        for c in [
            "data",
            "valor_original",
            "nome_estabelecimento",
            "natureza",
            "categoria_prevista",
            "confianca",
            "status_classificacao",
        ]
        if c in enriched_df.columns
    ]
    sample_df = enriched_df[sample_cols].head(10).copy()
    if "data" in sample_df.columns:
        sample_df["data"] = pd.to_datetime(sample_df["data"]).dt.strftime("%d/%m/%Y")
    if "confianca" in sample_df.columns:
        sample_df["confianca"] = sample_df["confianca"].apply(
            lambda v: f"{v*100:.1f}%" if pd.notna(v) else "-"
        )
    print(sample_df.to_string(index=False))

    # Resumo financeiro consolidado
    print("\n--- Resumo Financeiro ---")
    summary_path = args.output_dir / "resumo_financeiro.txt"
    if summary_path.is_file():
        print(summary_path.read_text(encoding="utf-8"))

    # Arquivos exportados
    print("--- Arquivos Gerados ---")
    print(f"  [1] Extrato enriquecido:    {args.output_dir / 'extrato_enriquecido.csv'}")
    print(f"  [2] Pendências de revisão:  {args.output_dir / 'registros_para_revisao.csv'}")
    print(f"  [3] Resumo financeiro:      {args.output_dir / 'resumo_financeiro.txt'}")

    # Avisos de validação (se houver)
    if not val_report["valido"]:
        print("\n[AVISO] Auditoria identificou os seguintes pontos:")
        for err in val_report["erros_validacao"]:
            print(f"  - {err}")

    print("\n" + "=" * 65)


if __name__ == "__main__":
    main()
