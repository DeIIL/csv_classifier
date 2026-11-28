"""Módulo de importação de extratos bancários no formato CSV do Nubank.

Oferece suporte à detecção automática de codificação de caracteres (UTF-8, Latin-1, CP1252)
e separador de campos (vírgula e ponto-e-vírgula), validando a estrutura de colunas
obrigatórias do extrato.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

from .constants import COLUNAS_CSV_NUBANK

# Codificações tentadas em ordem de prioridade
_SUPPORTED_ENCODINGS: Sequence[str] = (
    "utf-8",
    "utf-8-sig",
    "latin1",
    "cp1252",
)


def import_statement(path: Path | str) -> pd.DataFrame:
    """Importa um extrato CSV de conta corrente no formato Nubank.

    Tenta carregar o arquivo testando codificações suportadas (UTF-8, Latin-1, CP1252)
    e separadores comuns (detecção automática por engine='python', seguido por vírgula
    e ponto-e-vírgula).

    Valida a presença das colunas obrigatórias:
    - 'Data'
    - 'Valor'
    - 'Identificador'
    - 'Descrição'

    Args:
        path: Caminho (Path ou str) para o arquivo CSV de extrato.

    Returns:
        DataFrame bruto com as colunas originais do extrato.

    Raises:
        FileNotFoundError: Se o arquivo especificado não for encontrado.
        ValueError: Se o arquivo estiver corrompido, vazio, não for um arquivo válido
            ou não contiver as colunas obrigatórias esperadas.
    """
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Arquivo de extrato não encontrado: '{file_path}'."
        )

    if not file_path.is_file():
        raise ValueError(
            f"O caminho informado não aponta para um arquivo válido: '{file_path}'."
        )

    # Verifica se o arquivo está completamente vazio antes de tentar leitura
    if file_path.stat().st_size == 0:
        raise ValueError(
            f"O arquivo de extrato '{file_path.name}' está vazio."
        )

    last_error: Exception | None = None
    last_df: pd.DataFrame | None = None

    # Estratégias de separador: 1) auto-detect, 2) vírgula, 3) ponto e vírgula
    separator_attempts = [
        (None, "python"),
        (",", "c"),
        (";", "python"),
    ]

    for encoding in _SUPPORTED_ENCODINGS:
        for sep, engine in separator_attempts:
            try:
                df = pd.read_csv(
                    file_path,
                    sep=sep,
                    engine=engine,
                    encoding=encoding,
                )

                # Limpa eventuais caracteres de BOM ou espaços extras nos nomes das colunas
                df.columns = [
                    str(c).strip().replace("\ufeff", "") for c in df.columns
                ]

                # Verifica se todas as colunas obrigatórias estão presentes
                missing = [
                    col for col in COLUNAS_CSV_NUBANK if col not in df.columns
                ]

                if not missing:
                    return df

                # Guarda o último DataFrame lido com sucesso para detalhar erro se necessário
                last_df = df

            except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
                last_error = exc
                continue

    # Se nenhum formato atendeu aos requisitos de colunas obrigatórias
    if last_df is not None:
        missing_columns = [
            col for col in COLUNAS_CSV_NUBANK if col not in last_df.columns
        ]
        found_columns = list(last_df.columns)
        raise ValueError(
            f"O arquivo '{file_path.name}' não possui o formato esperado do extrato Nubank. "
            f"Colunas obrigatórias ausentes: {', '.join(missing_columns)}. "
            f"Colunas encontradas: {found_columns}."
        )

    raise ValueError(
        f"Não foi possível ler o arquivo '{file_path.name}' com as codificações "
        f"e separadores suportados (UTF-8, Latin-1, CP1252 / vírgula e ponto-e-vírgula). "
        f"Erro original: {last_error}"
    )
