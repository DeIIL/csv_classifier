from __future__ import annotations

import re
import unicodedata

# UUID v4 ou padrão: 8-4-4-4-12 caracteres hexadecimais
_UUID_REGEX = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    flags=re.IGNORECASE,
)

# CNPJ mascarado ou normal: XX.XXX.XXX/XXXX-XX (suporta • e *)
_CNPJ_REGEX = re.compile(
    r"[•*\d]{2}\.[•*\d]{3}\.[•*\d]{3}/[•*\d]{4}-[•*\d]{2}"
)

# CPF mascarado ou normal: •••.XXX.XXX-•• ou XXX.XXX.XXX-XX (suporta • e *)
_CPF_REGEX = re.compile(
    r"(?:[•*\d]{3}\.){2}[•*\d]{3}-[•*\d]{2}"
)

# Códigos bancários numéricos entre parênteses: (0260), (0237), (0001), (0341) etc.
_BANK_CODE_REGEX = re.compile(
    r"\(\s*\d{3,5}\s*\)"
)

# Padrão de agência e conta (texto sem acento em minúsculas: 'agencia: XXX conta: XXX-X')
_AGENCY_ACCOUNT_REGEX = re.compile(
    r"ag[eê]ncia:?\s*[\w\d]+\s+conta:?\s*[\w\d-]+",
    flags=re.IGNORECASE,
)

# Múltiplos separadores de traço consecutivos gerados pela remoção de campos intermediários
_MULTIPLE_DASHES_REGEX = re.compile(
    r"(?:\s*-\s*){2,}"
)

# Múltiplos espaços em branco
_MULTIPLE_SPACES_REGEX = re.compile(
    r"\s+"
)

# Sufixos comuns em transferências Pix no extrato Nubank: (Transferência enviada), etc.
_PIX_TRANSFER_SUFFIX_REGEX = re.compile(
    r"\s*\((?:transfer[eê]ncia\s+(?:enviada|recebida))\)\s*$",
    flags=re.IGNORECASE,
)

# Prefixos de operações conhecidas que não possuem estabelecimento comercial/contraparte
_NON_MERCHANT_PREFIXES = (
    "debito em conta",
    "pagamento de fatura",
    "fatura",
    "aplicacao rdb",
    "aplicacao em rdb",
    "aplicacao financeira",
    "aplicacao",
    "resgate rdb",
    "resgate de rdb",
    "resgate",
    "estorno",
    "rendimento",
)

# Prefixos cujo estabelecimento é tudo o que vem após o primeiro ' - '
_FULL_TAIL_PREFIXES = (
    "compra no debito",
    "compra debito",
    "pagamento de boleto efetuado",
    "pagamento de boleto",
    "boleto pago",
    "debito automatico",
)

# Termos que não representam estabelecimentos quando encontrados isoladamente
_NON_MERCHANT_TERMS = {
    "RDB",
    "FATURA",
    "CONTA",
    "SALDO",
}


def _strip_accents(text: str) -> str:
    """Remove caracteres diacríticos (acentos) da string."""
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(c for c in normalized if not unicodedata.combining(c))


def normalize_description(text: str) -> str:
    """Normaliza o texto descritivo de uma transação financeira.

    Etapas executadas:
    1. Conversão para minúsculas.
    2. Remoção de acentuação (NFKD).
    3. Remoção de UUIDs.
    4. Remoção de padrões de CPF e CNPJ (mascarados ou completos).
    5. Remoção de códigos de banco entre parênteses, ex.: (0260), (0237).
    6. Remoção de informações de agência e conta'.
    7. Limpeza de traços residuais e colapso de espaços múltiplos.
    8. Preservação dos nomes de estabelecimentos e contrapartes.

    Args:
        text: Descrição textual original da transação.

    Returns:
        String limpa e normalizada.
    """
    if not text or not isinstance(text, str):
        return ""

    # 1. Lowercase
    cleaned = text.lower()

    # 2. Strip accents
    cleaned = _strip_accents(cleaned)

    # 3. Remove UUIDs
    cleaned = _UUID_REGEX.sub(" ", cleaned)

    # 4. Remove CNPJ and CPF patterns (masked or standard)
    cleaned = _CNPJ_REGEX.sub(" ", cleaned)
    cleaned = _CPF_REGEX.sub(" ", cleaned)

    # 5. Remove bank codes like (0260), (0237), (0001)
    cleaned = _BANK_CODE_REGEX.sub(" ", cleaned)

    # 6. Remove agency and account patterns
    cleaned = _AGENCY_ACCOUNT_REGEX.sub(" ", cleaned)

    # 7. Normalize duplicate dashes resulting from removed intermediate tokens
    cleaned = _MULTIPLE_DASHES_REGEX.sub(" - ", cleaned)

    # 8. Collapse whitespace and strip leading/trailing characters
    cleaned = _MULTIPLE_SPACES_REGEX.sub(" ", cleaned).strip(" -")

    return cleaned.strip()


def model_text(text: str) -> str:
    """Texto de entrada do classificador: normalize_description sem o banco recebedor.

    Em transferências (Pix/TED), o que vem depois da contraparte é o banco do
    favorecido, que não diz nada sobre o tipo de gasto. Mantém só
    'prefixo - contraparte'. Prefixos cujo estabelecimento ocupa o resto da
    descrição (compra no débito, boleto, débito automático) ficam inteiros.
    Dá o mesmo resultado para o texto bruto e para o já normalizado.
    """
    cleaned = normalize_description(text)
    parts = cleaned.split(" - ")
    if len(parts) > 2 and not parts[0].startswith(_FULL_TAIL_PREFIXES):
        cleaned = " - ".join(parts[:2])
    return cleaned


def normalize_texts(texts) -> list[str]:
    """Aplica model_text a uma coleção (lista, Series ou ndarray).

    Valores ausentes (None, NaN) viram string vazia. Função de nível de módulo
    para ser serializável (pickle) como primeira etapa de um Pipeline sklearn.
    """
    return [model_text(t if isinstance(t, str) else "") for t in texts]


def extract_merchant_name(description: str) -> str | None:
    """Extrai o nome do estabelecimento ou contraparte a partir da descrição.

    No padrão de extratos do Nubank, as movimentações contêm o estabelecimento
    após o primeiro separador ' - ' e antes do segundo ' - ' (geralmente CPF/CNPJ
    ou dados bancários adicionais).

    Casos específicos tratados:
    - 'Compra no débito - MERCHANT_NAME' -> 'MERCHANT_NAME'
    - 'Transferência enviada pelo Pix - MERCHANT_NAME - CPF - BANK' -> 'MERCHANT_NAME'
    - 'Transferência Recebida - PERSON_NAME - CPF' -> 'PERSON_NAME'
    - 'Reembolso recebido pelo Pix - MERCHANT ...' -> 'MERCHANT'
    - Remoção do sufixo '(Transferência enviada)' quando presente no nome
    - Retorna None para operações sem favorecido: 'Débito em conta', 'Pagamento de fatura',
      'Aplicação RDB', 'Resgate RDB', etc.

    Args:
        description: Descrição da transação bancária.

    Returns:
        Nome do estabelecimento em maiúsculas e sem espaços extras, ou None.
    """
    if not description or not isinstance(description, str):
        return None

    stripped = description.strip()
    if not stripped:
        return None

    # Se não houver o delimitador ' - ', operações não possuem estabelecimento estruturado
    if " - " not in stripped:
        return None

    parts = stripped.split(" - ")
    if len(parts) < 2:
        return None

    prefix = parts[0].strip()
    prefix_normalized = _strip_accents(prefix.lower()).strip()

    # Verifica se o prefixo é uma operação sem contraparte
    for non_merchant_prefix in _NON_MERCHANT_PREFIXES:
        if prefix_normalized.startswith(non_merchant_prefix):
            return None

    # O estabelecimento fica após o primeiro ' - ' e antes do segundo ' - ' (se houver)
    if prefix_normalized.startswith(_FULL_TAIL_PREFIXES):
        candidate = " - ".join(parts[1:]).strip()
    else:
        candidate = parts[1].strip()

    # Remove sufixos como '(Transferência enviada)' ou '(Transferência recebida)'
    candidate = _PIX_TRANSFER_SUFFIX_REGEX.sub("", candidate).strip()

    if not candidate:
        return None

    # Verifica se o candidato é um termo genérico sem comerciante
    if candidate.upper() in _NON_MERCHANT_TERMS:
        return None

    # Se o candidato for apenas um CPF ou CNPJ mascarado/completo, não é um estabelecimento
    if _CPF_REGEX.fullmatch(candidate) or _CNPJ_REGEX.fullmatch(candidate):
        return None

    # Se o candidato não possuir caracteres alfanuméricos válidos
    if not re.search(r"[\w\d]", candidate):
        return None

    return candidate.strip().upper()
