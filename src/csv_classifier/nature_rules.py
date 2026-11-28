"""Regras determinísticas para identificação da natureza de movimentações financeiras (Etapa 1).

Analisa a descrição e o sinal/direção de cada transação de extrato bancário
para determinar a natureza contábil, o tratamento financeiro, o status de
classificação e eventuais observações de inconsistência.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import pandas as pd

from .constants import Direcao, Natureza, StatusClassificacao, TratamentoFinanceiro


# ---------------------------------------------------------------------------
# Expressões regulares compiladas (executadas em texto normalizado e original)
# ---------------------------------------------------------------------------

# 1. Aplicação RDB
_REGEX_APLICACAO_RDB = re.compile(r"\baplica[cç][aã]o\s+rdb\b", re.IGNORECASE)

# 2. Resgate RDB
_REGEX_RESGATE_RDB = re.compile(r"\bresgate\s+rdb\b", re.IGNORECASE)

# 3. Pagamento de fatura
_REGEX_PAGAMENTO_FATURA = re.compile(r"\bpagamento\s+de\s+fatura\b", re.IGNORECASE)

# 4. Estorno
_REGEX_ESTORNO = re.compile(r"\bestorno\b", re.IGNORECASE)

# 5. Benefício / cashback / reembolso recebido
_REGEX_BENEFICIO = re.compile(r"\b(cashback|reembolso\s+recebido)\b", re.IGNORECASE)

# 6. Transferência recebida (Pix ou TED/DOC)
_REGEX_TRANSF_ENTRADA = re.compile(
    r"\b(transfer[eê]ncia\s+recebida|pix\s+recebido)\b", re.IGNORECASE
)

# 7. Transferência enviada (Pix ou TED/DOC)
_REGEX_TRANSF_SAIDA = re.compile(
    r"\b(transfer[eê]ncia\s+enviada|pix\s+enviado)\b", re.IGNORECASE
)

# 8. Renda / salário / crédito recebido
_REGEX_RENDA = re.compile(
    r"\b(sal[aá]rio|cr[eé]dito\s+recebido)\b", re.IGNORECASE
)

# 9. Pagamento de boleto
_REGEX_PAGAMENTO_BOLETO = re.compile(
    r"\b(pagamento\s+de\s+boleto|boleto\s+pago)\b", re.IGNORECASE
)

# 10. Despesa no débito / débito automático
_REGEX_DESPESA = re.compile(
    r"\b(compra\s+(no\s+)?d[eé]bito|d[eé]bito\s+autom[aá]tico)\b", re.IGNORECASE
)


def _strip_accents(text: str) -> str:
    """Remove marcas diacríticas/acentos de uma string."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _normalize_text(val: Any) -> str:
    """Normaliza o texto para comparação: string limpa, minúscula e sem acentos."""
    if val is None or pd.isna(val):
        return ""
    text_str = str(val).strip()
    no_accents = _strip_accents(text_str)
    # Colapsa múltiplos espaços em branco
    cleaned = re.sub(r"\s+", " ", no_accents)
    return cleaned.lower()


def _matches_pattern(pattern: re.Pattern[str], text_norm: str, text_orig: str) -> bool:
    """Verifica correspondência do padrão regex tanto no texto normalizado quanto no original."""
    if text_norm and pattern.search(text_norm):
        return True
    if text_orig and pattern.search(text_orig):
        return True
    return False


def _resolve_direcao(row: pd.Series | dict[str, Any]) -> str:
    """Obtém ou infere a direção da movimentação a partir do valor ou coluna existente."""
    direcao_val = row.get("direcao")
    if pd.notna(direcao_val) and str(direcao_val).strip():
        return str(direcao_val).strip().upper()

    # Inclusão defensiva: deduz do valor_original se disponível
    valor = row.get("valor_original")
    if pd.notna(valor):
        try:
            val_float = float(valor)
            if val_float > 0:
                return Direcao.ENTRADA
            if val_float < 0:
                return Direcao.SAIDA
        except (ValueError, TypeError):
            pass

    return ""


def classify_nature_row(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    """Determina natureza, tratamento financeiro, status e observação para uma única linha.

    Parâmetros:
        row: Registro contendo 'descricao_original', 'descricao_normalizada',
             'valor_original', 'direcao' e 'status_classificacao'.

    Retorno:
        Dicionário com as chaves:
        - 'natureza'
        - 'tratamento_financeiro'
        - 'status_classificacao'
        - 'observacao'
    """
    # Se a movimentação já veio marcada como REVISAO_NECESSARIA (ex.: valor zerado do parser),
    # pula a identificação da natureza conforme especificação da Etapa 1.
    current_status = row.get("status_classificacao")
    if pd.notna(current_status) and str(current_status).strip() == StatusClassificacao.REVISAO_NECESSARIA:
        existing_obs = str(row.get("observacao", "") or "").strip()
        obs = existing_obs if existing_obs and existing_obs != "nan" else "Registro prévio marcado para revisão necessária"
        return {
            "natureza": Natureza.NAO_IDENTIFICADA,
            "tratamento_financeiro": TratamentoFinanceiro.REVISAO,
            "status_classificacao": StatusClassificacao.REVISAO_NECESSARIA,
            "observacao": obs,
        }

    raw_norm = str(row.get("descricao_normalizada", "") or "")
    raw_orig = str(row.get("descricao_original", "") or "")

    norm_text = _normalize_text(raw_norm)
    orig_text = _normalize_text(raw_orig)
    # Se uma estiver vazia, utiliza a outra como base
    if not norm_text:
        norm_text = orig_text
    if not orig_text:
        orig_text = norm_text

    actual_direcao = _resolve_direcao(row)

    natureza: str
    tratamento: str
    expected_direcao: str | None
    rule_obs: str

    # Aplicação estrita de prioridade conforme Seção 3.4 da arquitetura:
    # 1. INVESTIMENTO_APLICACAO
    if _matches_pattern(_REGEX_APLICACAO_RDB, norm_text, orig_text):
        natureza = Natureza.INVESTIMENTO_APLICACAO
        tratamento = TratamentoFinanceiro.INVESTIMENTO
        expected_direcao = Direcao.SAIDA
        rule_obs = "Aplicação em investimento (RDB)"

    # 2. INVESTIMENTO_RESGATE
    elif _matches_pattern(_REGEX_RESGATE_RDB, norm_text, orig_text):
        natureza = Natureza.INVESTIMENTO_RESGATE
        tratamento = TratamentoFinanceiro.INVESTIMENTO
        expected_direcao = Direcao.ENTRADA
        rule_obs = "Resgate de investimento (RDB)"

    # 3. PAGAMENTO_FATURA
    elif _matches_pattern(_REGEX_PAGAMENTO_FATURA, norm_text, orig_text):
        natureza = Natureza.PAGAMENTO_FATURA
        tratamento = TratamentoFinanceiro.FATURA
        expected_direcao = Direcao.SAIDA
        rule_obs = "Pagamento de fatura de cartão de crédito"

    # 4. ESTORNO
    elif _matches_pattern(_REGEX_ESTORNO, norm_text, orig_text):
        natureza = Natureza.ESTORNO
        tratamento = TratamentoFinanceiro.ENTRADA
        expected_direcao = Direcao.ENTRADA
        rule_obs = "Estorno de transação / devolução de valor"

    # 5. BENEFICIO
    elif _matches_pattern(_REGEX_BENEFICIO, norm_text, orig_text):
        natureza = Natureza.BENEFICIO
        tratamento = TratamentoFinanceiro.ENTRADA
        expected_direcao = Direcao.ENTRADA
        rule_obs = "Benefício ou reembolso recebido (cashback)"

    # 6. TRANSFERENCIA_ENTRADA
    elif _matches_pattern(_REGEX_TRANSF_ENTRADA, norm_text, orig_text):
        natureza = Natureza.TRANSFERENCIA_ENTRADA
        tratamento = TratamentoFinanceiro.ENTRADA
        expected_direcao = Direcao.ENTRADA
        rule_obs = "Transferência recebida (entrada de recursos)"

    # 7. TRANSFERENCIA_SAIDA
    elif _matches_pattern(_REGEX_TRANSF_SAIDA, norm_text, orig_text):
        natureza = Natureza.TRANSFERENCIA_SAIDA
        tratamento = TratamentoFinanceiro.DESPESA
        expected_direcao = Direcao.SAIDA
        rule_obs = "Transferência enviada (tratada como despesa na PoC)"

    # 8. RENDA
    elif _matches_pattern(_REGEX_RENDA, norm_text, orig_text):
        natureza = Natureza.RENDA
        tratamento = TratamentoFinanceiro.ENTRADA
        expected_direcao = Direcao.ENTRADA
        rule_obs = "Rendimento ou salário recebido"

    # 9. PAGAMENTO_BOLETO
    elif _matches_pattern(_REGEX_PAGAMENTO_BOLETO, norm_text, orig_text):
        natureza = Natureza.PAGAMENTO_BOLETO
        tratamento = TratamentoFinanceiro.DESPESA
        expected_direcao = Direcao.SAIDA
        rule_obs = "Pagamento de boleto efetuado"

    # 10. DESPESA
    elif _matches_pattern(_REGEX_DESPESA, norm_text, orig_text):
        natureza = Natureza.DESPESA
        tratamento = TratamentoFinanceiro.DESPESA
        expected_direcao = Direcao.SAIDA
        rule_obs = "Compra no débito / despesa de consumo"

    # 11. NAO_IDENTIFICADA
    else:
        natureza = Natureza.NAO_IDENTIFICADA
        tratamento = TratamentoFinanceiro.REVISAO
        expected_direcao = None
        rule_obs = "Natureza não identificada por regras determinísticas"

    # Validação de coerência entre texto e direção real do valor
    if expected_direcao is not None and actual_direcao != expected_direcao:
        status_final = StatusClassificacao.REVISAO_NECESSARIA
        obs_final = (
            f"Inconsistência entre descrição ({natureza}, esperada {expected_direcao}) "
            f"e direção real ({actual_direcao or 'INDEFINIDA'})"
        )
    elif natureza == Natureza.NAO_IDENTIFICADA:
        status_final = StatusClassificacao.AGUARDANDO_CONFIRMACAO
        obs_final = rule_obs
    elif tratamento == TratamentoFinanceiro.DESPESA:
        # Movimentação direcionada à Etapa 2: mantém status anterior se houver ou aguarda classificação
        prev_status = row.get("status_classificacao")
        if pd.notna(prev_status) and str(prev_status).strip():
            status_final = str(prev_status).strip()
        else:
            status_final = None
        obs_final = rule_obs
    else:
        # Não é despesa de consumo (investimentos, fatura, rendas, benefícios)
        status_final = StatusClassificacao.NAO_APLICAVEL
        obs_final = rule_obs

    return {
        "natureza": natureza,
        "tratamento_financeiro": tratamento,
        "status_classificacao": status_final,
        "observacao": obs_final,
    }


def identify_nature(df: pd.DataFrame) -> pd.DataFrame:
    """Identifica a natureza de cada movimentação financeira por regras determinísticas.

    Aplica as 11 regras em estrita ordem de prioridade sobre as descrições e valida
    a consistência entre o sentido textual e a direção indicada pelo valor.

    Parâmetros:
        df: DataFrame contendo as colunas 'descricao_original', 'descricao_normalizada',
            'valor_original', 'direcao' e 'status_classificacao'.

    Retorno:
        DataFrame com as colunas 'natureza', 'tratamento_financeiro',
        'status_classificacao' e 'observacao' atualizadas.
    """
    df = df.copy()

    if df.empty:
        for col in ["natureza", "tratamento_financeiro", "status_classificacao", "observacao"]:
            if col not in df.columns:
                df[col] = pd.Series(dtype="object")
        return df

    results = [classify_nature_row(row) for _, row in df.iterrows()]
    results_df = pd.DataFrame(results, index=df.index)

    df["natureza"] = results_df["natureza"]
    df["tratamento_financeiro"] = results_df["tratamento_financeiro"]
    df["status_classificacao"] = results_df["status_classificacao"]
    df["observacao"] = results_df["observacao"]

    return df
