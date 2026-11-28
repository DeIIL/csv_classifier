"""Constantes compartilhadas entre os módulos do pipeline de classificação."""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Naturezas de movimentação (Etapa 1)
# ---------------------------------------------------------------------------

class Natureza:
    """Tipos de natureza identificados pela Etapa 1."""
    DESPESA = "DESPESA"
    PAGAMENTO_BOLETO = "PAGAMENTO_BOLETO"
    TRANSFERENCIA_SAIDA = "TRANSFERENCIA_SAIDA"
    TRANSFERENCIA_ENTRADA = "TRANSFERENCIA_ENTRADA"
    TRANSFERENCIA_INTERNA = "TRANSFERENCIA_INTERNA"
    RENDA = "RENDA"
    INVESTIMENTO_APLICACAO = "INVESTIMENTO_APLICACAO"
    INVESTIMENTO_RESGATE = "INVESTIMENTO_RESGATE"
    PAGAMENTO_FATURA = "PAGAMENTO_FATURA"
    ESTORNO = "ESTORNO"
    BENEFICIO = "BENEFICIO"
    NAO_IDENTIFICADA = "NAO_IDENTIFICADA"


# ---------------------------------------------------------------------------
# Tratamento financeiro
# ---------------------------------------------------------------------------

class TratamentoFinanceiro:
    """Tratamento que a movimentação recebe no fluxo financeiro."""
    DESPESA = "DESPESA"
    ENTRADA = "ENTRADA"
    INVESTIMENTO = "INVESTIMENTO"
    TRANSFERENCIA_INTERNA = "TRANSFERENCIA_INTERNA"
    FATURA = "FATURA"
    REVISAO = "REVISAO"


# ---------------------------------------------------------------------------
# Status de classificação
# ---------------------------------------------------------------------------

class StatusClassificacao:
    """Estado da classificação/revisão do registro."""
    CLASSIFICADA = "CLASSIFICADA"
    REVISAO_NECESSARIA = "REVISAO_NECESSARIA"
    NAO_APLICAVEL = "NAO_APLICAVEL"
    AGUARDANDO_CONFIRMACAO = "AGUARDANDO_CONFIRMACAO"


# ---------------------------------------------------------------------------
# Direção da movimentação
# ---------------------------------------------------------------------------

class Direcao:
    """Sentido da movimentação pelo sinal do valor."""
    ENTRADA = "ENTRADA"
    SAIDA = "SAIDA"


# ---------------------------------------------------------------------------
# Categorias oficiais de despesas (10: 9 do modelo + transferências para pessoas)
# ---------------------------------------------------------------------------

CATEGORIA_TRANSFERENCIA_PESSOAS = "Transferências para pessoas"

CATEGORIAS_DESPESA = [
    "Alimentação",
    "Habitação",
    "Contas e serviços",
    "Despesas médicas",
    "Lazer",
    "Vestuário",
    "Assinaturas",
    "Transporte",
    "Outros",
    CATEGORIA_TRANSFERENCIA_PESSOAS,
]


# ---------------------------------------------------------------------------
# Colunas esperadas no CSV Nubank
# ---------------------------------------------------------------------------

COLUNAS_CSV_NUBANK = ["Data", "Valor", "Identificador", "Descrição"]


# ---------------------------------------------------------------------------
# Colunas do DataFrame enriquecido (após processamento completo)
# ---------------------------------------------------------------------------

COLUNAS_RESULTADO = [
    "identificador",
    "data",
    "descricao_original",
    "descricao_normalizada",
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


# ---------------------------------------------------------------------------
# Configurações padrão
# ---------------------------------------------------------------------------

# Limiar mínimo de confiança para classificação automática.
LIMIAR_CONFIANCA_PADRAO = 0.30

# Diferença mínima entre o top-1 e top-2 scores para aceitar a classificação.
LIMIAR_MARGEM_PADRAO = 0.10
