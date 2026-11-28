"""Geração de descrições sintéticas inspiradas em extratos de conta Nubank.

Os nomes e dados bancários gerados são fictícios. Os estabelecimentos são
compartilhados entre perfis para reduzir vazamento de informação do perfil.
"""

from __future__ import annotations

import random
import re
import unicodedata

from .merchant_vocab import BRANDS, HEADS, MODIFIERS

FIRST_NAMES = ["Gabriel", "Mariana", "Lucas", "Beatriz", "Pedro", "Julia", "Rafael", "Camila", "Joao", "Larissa", "Mateus", "Isabela", "Bruno", "Amanda", "Felipe", "Leticia", "Gustavo", "Ana", "Henrique", "Sofia"]
LAST_NAMES = ["Silva", "Santos", "Oliveira", "Souza", "Costa", "Pereira", "Almeida", "Ferreira", "Rodrigues", "Carvalho", "Gomes", "Ribeiro", "Martins", "Lima", "Araujo"]
COMPANIES = ["EMPRESA XYZ LTDA", "COMERCIO MINAS LTDA", "SERVICOS DIGITAIS SA", "GRUPO ALVORADA", "CONSULTORIA BRASIL", "INSTITUTO DE ENSINO", "CLIENTE PARTICULAR"]
BANKS = ["NU PAGAMENTOS - IP (0260)", "BANCO DO BRASIL (0001)", "ITAU UNIBANCO (0341)", "CAIXA ECONOMICA (0104)", "BANCO INTER (0077)", "PAGBANK (0290)"]


def fictitious_person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)} {rng.choice(LAST_NAMES)}"


def fictitious_bank_details(rng: random.Random) -> str:
    cpf = f"•••.{rng.randint(100, 999)}.{rng.randint(100, 999)}-••"
    bank = rng.choice(BANKS)
    agency = rng.choice(["1", "0001", "0123", "0007"])
    account = f"{rng.randint(10000000, 999999999)}-{rng.randint(0, 9)}"
    return f"{cpf} - {bank} Agência: {agency} Conta: {account}"


_BLOCKLIST_NAMES = [
    # merchant_aliases.csv (nome e aliases)
    "QUERO2INGRESSOS", "PAO FRANCES DO RIO", "CEMIG", "CEMIG DISTRIBUICAO S.A", "CEMIG DISTRIBUICAO",
    "COPASA", "COPASA MINAS GERAIS", "COPASA MG", "GOLD TELECOM", "GOLD TELECOM LTDA", "PRIMUS ARENA BAR",
    "MAISSABOR", "MP *MAISSABOR", "PHARMA VIDA", "SUPERMERCADO SAO FRAN", "FUNDACAO ARTHUR BERNARDES",
    "COFFEE PAO DE QUEIJA", "COFFEE - PAO DE QUEIJA", "FC DELIVERY PADARIA", "FC DELIVERY PADARIA E",
    # contrapartes rotuladas na avaliação real (spec 6.4)
    "MUNICIPIO DE RIO PARANAIBA", "LEANDRA PARQUE", "MP *JONASELETRICI", "JONASELETRICI",
]
REAL_MERCHANT_BLOCKLIST: frozenset[str] = frozenset(_BLOCKLIST_NAMES)

PROCESSOR_PREFIXES = ["MP *", "PAG*", "SUMUP *", "IFD*"]
SUFFIXES = ["LTDA", "ME", "EIRELI"]


def _ascii_upper(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).upper()


_PREFIX_RE = re.compile(r"^(?:MP \*|PAG\*|SUMUP \*|IFD\*)")
_SUFFIX_RE = re.compile(r" (?:LTDA|ME|EIRELI)$")
_MIN_PREFIX_MATCH = 12


def _core(name: str) -> str:
    text = _ascii_upper(name).strip()
    text = _PREFIX_RE.sub("", text)
    return _SUFFIX_RE.sub("", text).strip()


_BLOCKED_CORES = frozenset(_core(n) for n in _BLOCKLIST_NAMES)


def is_blocked(name: str) -> bool:
    """True se o nome é (ou contém, ou é truncamento de) um estabelecimento real."""
    core = _core(name)
    for entry in _BLOCKED_CORES:
        if entry in core:
            return True
        if len(core) >= _MIN_PREFIX_MATCH and entry.startswith(core):
            return True
    return False


def build_merchant(category: str, subcategory: str, rng: random.Random) -> str:
    """Nome canônico (sem truncar) de um estabelecimento fictício da subcategoria."""
    key = (category, subcategory)
    heads = HEADS[key]
    brands = BRANDS.get(key, [])
    for _ in range(200):
        if brands and rng.random() < 0.25:
            name = rng.choice(brands)
        else:
            head = rng.choice(heads)
            modifier = rng.choice(MODIFIERS)
            name = f"{head} {modifier}" if rng.random() < 0.65 else f"{modifier} {head}"
            if rng.random() < 0.15:
                name = f"{name} {rng.choice(SUFFIXES)}"
        name = _ascii_upper(name).strip()
        if not is_blocked(name):
            return name
    raise RuntimeError(f"build_merchant: nenhum nome válido para {key}")


def render_merchant(canonical: str, rng: random.Random) -> str:
    """Forma impressa no extrato: prefixo de processadora e truncamento opcionais."""
    for _ in range(20):
        text = canonical
        if rng.random() < 0.15:
            text = rng.choice(PROCESSOR_PREFIXES) + text
        if rng.random() < 0.35:
            text = text[: rng.randint(18, 24)]
        text = _ascii_upper(text).rstrip()
        if not is_blocked(text):
            return text
    return _ascii_upper(canonical)


def fictitious_cnpj(rng: random.Random) -> str:
    return (
        f"{rng.randint(10, 99)}.{rng.randint(100, 999)}.{rng.randint(100, 999)}/"
        f"{rng.choice(['0001', '0001', '0001', '0002', '0003'])}-{rng.randint(10, 99)}"
    )


def _bank_tail(rng: random.Random) -> str:
    agency = rng.choice(["1", "0001", "0123", "0007", "3421"])
    account = f"{rng.randint(10000000, 999999999)}-{rng.randint(0, 9)}"
    return f"{rng.choice(BANKS)} Agência: {agency} Conta: {account}"


def expense_description(category: str, subcategory: str, payment_method: str, rng: random.Random, merchant: str | None = None) -> str:
    canonical = merchant or build_merchant(category, subcategory, rng)
    rendered = render_merchant(canonical, rng)
    if payment_method == "Cartão de Débito":
        return f"Compra no débito - {rendered}"
    if payment_method == "Boleto":
        return f"Pagamento de boleto efetuado - {rendered}"
    if payment_method == "Débito Automático":
        return f"Débito automático - {rendered}"
    description = f"Transferência enviada pelo Pix - {rendered}"
    if rng.random() < 0.70:
        description += f" - {fictitious_cnpj(rng)} - {_bank_tail(rng)}"
    return description


def person_transfer_description(rng: random.Random, name: str | None = None) -> str:
    person = name or fictitious_person(rng)
    if rng.random() < 0.65:
        return f"Transferência enviada pelo Pix - {person} - {fictitious_bank_details(rng)}"
    return f"Transferência enviada pelo Pix - {person} (Transferência enviada)"


def income_description(source_label: str, payment_method: str, rng: random.Random) -> str:
    payer = rng.choice(COMPANIES) if any(token in source_label.lower() for token in ["salário", "salario", "cliente", "plataforma", "pró-labore", "pro-labore"]) else fictitious_person(rng)
    if source_label.lower().startswith("salário") or "salario" in source_label.lower() or "bolsa" in source_label.lower():
        prefix = "Transferência Recebida" if payment_method == "TED / Transferência" else "Pix recebido"
    else:
        prefix = "Transferência Recebida" if payment_method == "TED / Transferência" else "Pix recebido"
    description = f"{prefix} - {payer}"
    if rng.random() < 0.30:
        description += f" - {fictitious_bank_details(rng)}"
    return description


def transfer_description(direction: str, rng: random.Random, counterparty_name: str | None = None) -> str:
    if direction == "SAIDA":
        return person_transfer_description(rng, counterparty_name)
    person = counterparty_name or fictitious_person(rng)
    prefix = "Transferência Enviada" if direction == "SAIDA" else "Transferência Recebida"
    description = f"{prefix} - {person}"
    if rng.random() < 0.35:
        description += f" - {fictitious_bank_details(rng)}"
    return description


def non_expense_description(nature: str, subcategory: str, rng: random.Random) -> str:
    if nature == "INVESTIMENTO":
        return rng.choice(["Aplicação RDB", "Aplicação em RDB", "Aplicação financeira - RDB"])
    if nature == "BENEFICIO":
        return rng.choice(["Cashback recebido", "Crédito de cashback", "Benefício recebido - Cashback"])
    if nature == "ESTORNO":
        return "Estorno"
    if nature == "TRANSFERENCIA":
        return transfer_description("SAIDA", rng)
    if nature == "RENDA":
        return income_description(subcategory, "Pix", rng)
    return subcategory
