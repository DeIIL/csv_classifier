"""CSV Classifier — Pipeline de classificação de movimentações financeiras.

Versão 1.1: identifica a natureza de cada movimentação, encaminha despesas para
classificação por categoria e mantém os valores financeiros para análises.
"""

from __future__ import annotations

from .constants import (
    CATEGORIA_TRANSFERENCIA_PESSOAS,
    CATEGORIAS_DESPESA,
    COLUNAS_CSV_NUBANK,
    COLUNAS_RESULTADO,
    Direcao,
    Natureza,
    StatusClassificacao,
    TratamentoFinanceiro,
)
from .balance_calculator import calculate_balance, calculate_indicators
from .description_normalizer import extract_merchant_name, normalize_description
from .expense_classifier import ExpenseClassifier
from .export_results import (
    export_enriched_statement,
    export_financial_summary,
    export_pending_review,
)
from .classification_validator import generate_validation_report, validate_enriched_dataframe
from .merchant_dictionary import MerchantDictionary
from .nature_rules import identify_nature
from .person_transfer import is_person_transfer
from .statement_importer import import_statement
from .transaction_parser import parse_transactions

__version__ = "1.2.0"

__all__ = [
    "CATEGORIA_TRANSFERENCIA_PESSOAS",
    "CATEGORIAS_DESPESA",
    "COLUNAS_CSV_NUBANK",
    "COLUNAS_RESULTADO",
    "Direcao",
    "ExpenseClassifier",
    "MerchantDictionary",
    "Natureza",
    "StatusClassificacao",
    "TratamentoFinanceiro",
    "calculate_balance",
    "calculate_indicators",
    "export_enriched_statement",
    "export_financial_summary",
    "export_pending_review",
    "extract_merchant_name",
    "generate_validation_report",
    "identify_nature",
    "import_statement",
    "is_person_transfer",
    "normalize_description",
    "parse_transactions",
    "validate_enriched_dataframe",
]

