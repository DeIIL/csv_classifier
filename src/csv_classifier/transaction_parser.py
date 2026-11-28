"""Parser e enriquecedor de dados de transações financeiras.

Este módulo recebe o DataFrame bruto importado do extrato Nubank e realiza:
- Validação e enriquecimento inicial dos campos
- Parsing de datas e valores monetários (suportando notações Nubank real e sintética)
- Determinação do sentido/direção da movimentação (ENTRADA ou SAIDA)
- Normalização textual da descrição e extração do nome do estabelecimento
- Marcação de inconsistências (data inválida ou valor igual a zero) para revisão
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .constants import Direcao, StatusClassificacao
from .description_normalizer import extract_merchant_name, normalize_description

# Colunas obrigatórias esperadas no DataFrame de entrada
_REQUIRED_INPUT_COLUMNS = ("Identificador", "Data", "Descrição", "Valor")

# Colunas do DataFrame enriquecido resultante
_OUTPUT_COLUMNS = [
    "identificador",
    "data",
    "descricao_original",
    "descricao_normalizada",
    "nome_estabelecimento",
    "valor_original",
    "valor_absoluto",
    "direcao",
    "natureza",
    "tratamento_financeiro",
    "categoria_prevista",
    "subcategoria",
    "confianca",
    "status_classificacao",
    "observacao",
]


def _parse_value(val: Any) -> float | None:
    """Converte o valor original para float.

    Primeiro tenta conversão direta (padrão real Nubank: -25.00).
    Em caso de falha, tenta o formato brasileiro (ex.: -1.119,92),
    removendo pontos separadores de milhar e substituindo a vírgula decimal por ponto.

    Args:
        val: Valor em formato numérico ou string.

    Returns:
        Float com o valor com sinal ou None se não for conversível.
    """
    if val is None or pd.isna(val):
        return None

    if isinstance(val, (int, float)):
        return float(val)

    text = str(val).strip()
    if not text:
        return None

    # Tenta conversão direta (formato Nubank real: -25.00, 1759.50)
    try:
        return float(text)
    except ValueError:
        pass

    # Tenta formato brasileiro (ex.: -1.119,92, 54,00)
    try:
        cleaned = text.replace(".", "").replace(",", ".")
        return float(cleaned)
    except ValueError:
        return None


def parse_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Analisa e enriquece os registros de transações importados do extrato.

    Estrutura do DataFrame retornado:
    - identificador: ID único da transação
    - data: Data convertida em datetime
    - descricao_original: Descrição textual original preservada
    - descricao_normalizada: Descrição limpa para NLP / regras
    - nome_estabelecimento: Estabelecimento ou contraparte extraído
    - valor_original: Valor decimal com sinal
    - valor_absoluto: Valor absoluto |valor_original|
    - direcao: 'ENTRADA' se valor > 0, 'SAIDA' se valor < 0
    - Colunas vazias inicializadas: natureza, tratamento_financeiro, categoria_prevista,
      subcategoria, confianca, status_classificacao, observacao

    Transações com valor igual a zero, valor não conversível ou data inválida são
    automaticamente marcadas com status_classificacao = 'REVISAO_NECESSARIA'.

    Args:
        df: DataFrame com as colunas originais do extrato Nubank.

    Returns:
        DataFrame enriquecido com as colunas padronizadas do pipeline.

    Raises:
        ValueError: Se alguma das colunas obrigatórias estiver ausente.
    """
    missing_cols = [col for col in _REQUIRED_INPUT_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"O DataFrame informado não contém as colunas obrigatórias: {missing_cols}."
        )

    if df.empty:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    # Cria cópia para evitar SettingWithCopyWarning
    raw = df.copy()

    # 1. Identificador
    identificador = raw["Identificador"].astype(str)

    # 2. Data (DD/MM/YYYY com fallback)
    data_series = pd.to_datetime(raw["Data"], format="%d/%m/%Y", errors="coerce")
    if data_series.isna().any():
        fallback_mask = data_series.isna()
        fallback_dates = pd.to_datetime(
            raw.loc[fallback_mask, "Data"],
            dayfirst=True,
            errors="coerce",
        )
        data_series.update(fallback_dates)

    # 3. Descrição original e processadas
    descricao_original = raw["Descrição"].fillna("").astype(str)
    descricao_normalizada = descricao_original.apply(normalize_description)
    nome_estabelecimento = descricao_original.apply(extract_merchant_name)

    # 4. Valor original, absoluto e direção
    valores_parsed = raw["Valor"].apply(_parse_value)
    valores_originais: list[float | None] = []
    valores_absolutos: list[float | None] = []
    direcoes: list[str | None] = []
    status_list: list[str | None] = []
    observacoes: list[str | None] = []

    for idx, val in enumerate(valores_parsed):
        is_date_invalid = pd.isna(data_series.iloc[idx])
        is_val_invalid = val is None or pd.isna(val)
        is_zero = val == 0.0 if not is_val_invalid else False

        # Determina direção
        if not is_val_invalid and not is_zero:
            if val > 0:
                direcao = Direcao.ENTRADA
            else:
                direcao = Direcao.SAIDA
            val_abs = abs(val)
        else:
            direcao = None
            val_abs = 0.0 if is_zero else None

        valores_originais.append(val)
        valores_absolutos.append(val_abs)
        direcoes.append(direcao)

        # Validação de regras para revisão
        reasons: list[str] = []
        if is_date_invalid:
            reasons.append("Data inválida")
        if is_val_invalid:
            reasons.append("Valor inválido")
        elif is_zero:
            reasons.append("Valor igual a zero")

        if reasons:
            status_list.append(StatusClassificacao.REVISAO_NECESSARIA)
            observacoes.append("; ".join(reasons))
        else:
            status_list.append(None)
            observacoes.append(None)

    result = pd.DataFrame(
        {
            "identificador": identificador,
            "data": data_series,
            "descricao_original": descricao_original,
            "descricao_normalizada": descricao_normalizada,
            "nome_estabelecimento": nome_estabelecimento,
            "valor_original": pd.Series(valores_originais, dtype="float64"),
            "valor_absoluto": pd.Series(valores_absolutos, dtype="float64"),
            "direcao": pd.Series(direcoes, dtype="object"),
            "natureza": None,
            "tratamento_financeiro": None,
            "categoria_prevista": None,
            "subcategoria": None,
            "confianca": None,
            "status_classificacao": pd.Series(status_list, dtype="object"),
            "observacao": pd.Series(observacoes, dtype="object"),
        },
        columns=_OUTPUT_COLUMNS,
    )

    return result
