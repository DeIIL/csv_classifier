"""Regra determinística para transferências a pessoas físicas (Etapa 2)."""

from __future__ import annotations

import re
import unicodedata

from .description_normalizer import extract_merchant_name

_MASK = r"[\d•*]"
_CPF_REGEX = re.compile(rf"(?<![\d•*]){_MASK}{{3}}\.{_MASK}{{3}}\.{_MASK}{{3}}-{_MASK}{{2}}(?![\d•*])")
_CNPJ_REGEX = re.compile(
    rf"{_MASK}{{2}}\.{_MASK}{{3}}\.{_MASK}{{3}}/{_MASK}{{4}}-{_MASK}{{2}}"
)
_SENT_SUFFIX_REGEX = re.compile(r"\(\s*transferencia enviada\s*\)\s*$", re.IGNORECASE)
_OUTGOING_PREFIXES = ("transferencia enviada", "pix enviado")
_BUSINESS_MARKERS = ("LTDA", "ME", "EIRELI", "MEI", "S.A", "S/A", "EPP")
_BUSINESS_REGEX = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(m) for m in _BUSINESS_MARKERS) + r")(?!\w)"
)


def _strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )


def is_person_transfer(descricao_original: str | None) -> bool:
    """Indica se a descrição é uma transferência enviada a uma pessoa física."""
    if not descricao_original or not isinstance(descricao_original, str):
        return False

    text = descricao_original.strip()
    prefix = _strip_accents(text.split(" - ")[0]).lower().strip()
    if not prefix.startswith(_OUTGOING_PREFIXES):
        return False

    if _CNPJ_REGEX.search(text):
        return False

    has_cpf = _CPF_REGEX.search(text) is not None
    ends_sent = _SENT_SUFFIX_REGEX.search(_strip_accents(text)) is not None
    if not (has_cpf or ends_sent):
        return False

    name = extract_merchant_name(text)
    if not name:
        return False
    if _BUSINESS_REGEX.search(name.upper()):
        return False
    return True
