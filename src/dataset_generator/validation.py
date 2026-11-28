"""Valida consistência estrutural e relações entre as movimentações geradas."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

from .config import CATEGORIES, END_DATE, PROFILE_COUNTS, START_DATE
from .generator import TRANSACTION_COLUMNS, STATEMENT_COLUMNS

ALLOWED_PAYMENTS = {
    "Pix", "Cartão de Débito", "Boleto", "Débito Automático", "TED / Transferência"
}
NON_EXPENSE_CATEGORIES = {
    "RENDA": "Renda",
    "INVESTIMENTO": "Investimentos",
    "BENEFICIO": "Cashback",
    "TRANSFERENCIA": "Transferência",
}


def validate_frames(transactions: pd.DataFrame, users: pd.DataFrame) -> list[str]:
    errors: list[str] = []
    missing = [col for col in TRANSACTION_COLUMNS if col not in transactions.columns]
    if missing:
        errors.append(f"Colunas ausentes em transactions: {missing}")
        return errors

    if len(users) != 20:
        errors.append(f"Esperados 20 usuários; encontrados {len(users)}.")
    actual_counts = Counter(users["perfil"].tolist())
    if dict(actual_counts) != PROFILE_COUNTS:
        errors.append(f"Distribuição de perfis incorreta: {dict(actual_counts)}")

    if transactions["transaction_id"].duplicated().any():
        errors.append("Existem transaction_id duplicados.")
    if transactions["valor"].isna().any() or (transactions["valor"] <= 0).any():
        errors.append("Todos os valores devem ser positivos e não nulos.")
    if not transactions["direcao"].isin(["ENTRADA", "SAIDA"]).all():
        errors.append("Direção deve ser ENTRADA ou SAIDA.")
    if not transactions["natureza"].isin(["RENDA", "DESPESA", "INVESTIMENTO", "ESTORNO", "BENEFICIO", "TRANSFERENCIA"]).all():
        errors.append("Natureza fora do domínio especificado.")
    if not transactions["meio_pagamento"].isin(ALLOWED_PAYMENTS).all():
        errors.append("Meio de pagamento fora do domínio de conta corrente v1.0.")

    allowed_expenses = set(CATEGORIES)
    for _, tx in transactions.iterrows():
        nature = tx["natureza"]
        category = tx["categoria"]
        direction = tx["direcao"]
        if nature in {"DESPESA", "ESTORNO"} and category not in allowed_expenses:
            errors.append(f"Categoria inválida para {nature}: {category} ({tx['transaction_id']}).")
            break
        if nature in {"DESPESA", "ESTORNO"} and tx["subcategoria"] not in CATEGORIES.get(category, []):
            errors.append(f"Subcategoria incompatível com {category}: {tx['subcategoria']} ({tx['transaction_id']}).")
            break
        if nature in NON_EXPENSE_CATEGORIES and category != NON_EXPENSE_CATEGORIES[nature]:
            errors.append(f"Categoria incompatível com {nature}: {category} ({tx['transaction_id']}).")
            break
        if nature in {"RENDA", "BENEFICIO", "ESTORNO"} and direction != "ENTRADA":
            errors.append(f"Direção incompatível com {nature} ({tx['transaction_id']}).")
            break
        if nature in {"DESPESA", "INVESTIMENTO"} and direction != "SAIDA":
            errors.append(f"Direção incompatível com {nature} ({tx['transaction_id']}).")
            break

    dates = pd.to_datetime(transactions["data"], errors="coerce")
    if dates.isna().any():
        errors.append("Há datas inválidas.")
    elif (dates.min().date() < START_DATE or dates.max().date() > END_DATE):
        errors.append("Existem transações fora do período configurado.")

    tx_by_id = transactions.set_index("transaction_id", drop=False)
    for _, tx in transactions.loc[transactions["related_transaction_id"].fillna("") != ""].iterrows():
        related_id = tx["related_transaction_id"]
        if related_id not in tx_by_id.index:
            errors.append(f"Referência relacionada inexistente: {tx['transaction_id']} -> {related_id}.")
            continue
        related = tx_by_id.loc[related_id]
        if tx["natureza"] == "ESTORNO":
            if related["natureza"] != "DESPESA" or related["user_id"] != tx["user_id"]:
                errors.append(f"Estorno não aponta para despesa do mesmo usuário: {tx['transaction_id']}.")
            if tx["categoria"] != related["categoria"] or tx["subcategoria"] != related["subcategoria"]:
                errors.append(f"Categoria do estorno diverge da compra original: {tx['transaction_id']}.")
            if float(tx["valor"]) > float(related["valor"]) + 0.01:
                errors.append(f"Estorno supera o valor da compra original: {tx['transaction_id']}.")
        elif tx["natureza"] == "TRANSFERENCIA":
            if related["natureza"] != "TRANSFERENCIA":
                errors.append(f"Par de transferência aponta para outra natureza: {tx['transaction_id']}.")
            if related["valor"] != tx["valor"] or related["direcao"] == tx["direcao"]:
                errors.append(f"Par de transferência inconsistente: {tx['transaction_id']}.")
            if related["user_id"] == tx["user_id"]:
                errors.append(f"Transferência pareada entre a mesma conta/usuário: {tx['transaction_id']}.")
            if related["related_transaction_id"] != tx["transaction_id"]:
                errors.append(f"Relacionamento de transferência não é bidirecional: {tx['transaction_id']}.")

    # Verifica se o saldo acumulado corresponde ao saldo inicial mais as movimentações.
    initial = users.set_index("user_id")["saldo_inicial"].to_dict()
    running = dict(initial)
    for _, tx in transactions.sort_values(["data", "hora", "transaction_id"]).iterrows():
        delta = float(tx["valor"]) if tx["direcao"] == "ENTRADA" else -float(tx["valor"])
        running[tx["user_id"]] = round(running[tx["user_id"]] + delta, 2)
        if abs(running[tx["user_id"]] - float(tx["saldo_pos_transacao"])) > 0.011:
            errors.append(f"Saldo pós-transação inconsistente em {tx['transaction_id']}.")
            break

    # Recorrências devem ter um identificador estável e aparecer em mais de um mês.
    recurring = transactions.loc[transactions["recurrence_id"].fillna("") != ""]
    for recurrence_id, group in recurring.groupby("recurrence_id"):
        if group["user_id"].nunique() != 1:
            errors.append(f"Recorrência compartilhada por usuários distintos: {recurrence_id}.")
            break
        distinct_months = pd.to_datetime(group["data"]).dt.to_period("M").nunique()
        if distinct_months != 6:
            errors.append(f"Recorrência não cobre os seis meses do histórico: {recurrence_id} ({distinct_months} meses).")
            break

    return errors


def validate_outputs(output_dir: Path) -> tuple[list[str], dict[str, int]]:
    tx_path = output_dir / "transactions.csv"
    users_path = output_dir / "reference" / "users.csv"
    if not tx_path.exists() or not users_path.exists():
        return ["Arquivos principais não encontrados para validação."], {}
    transactions = pd.read_csv(tx_path, sep=";", encoding="utf-8-sig")
    users = pd.read_csv(users_path, sep=";", encoding="utf-8-sig")
    errors = validate_frames(transactions, users)

    statement_dir = output_dir / "synthetic_statements"
    statement_files = sorted(statement_dir.glob("*.csv")) if statement_dir.exists() else []
    if len(statement_files) != 20:
        errors.append(f"Esperados 20 extratos sintéticos; encontrados {len(statement_files)}.")
    for path in statement_files:
        statement = pd.read_csv(path, sep=";", encoding="utf-8-sig")
        if list(statement.columns) != STATEMENT_COLUMNS:
            errors.append(f"Colunas incorretas no extrato {path.name}.")
        expected_user = path.stem.replace("nubank_", "").upper()
        expected_count = int((transactions["user_id"] == expected_user).sum())
        if len(statement) != expected_count:
            errors.append(f"Quantidade de linhas divergente no extrato {path.name}.")

    training_path = output_dir / "training" / "transactions_labeled.csv"
    if training_path.exists():
        training = pd.read_csv(training_path, sep=";", encoding="utf-8-sig")
        if not training["categoria"].isin(CATEGORIES).all():
            errors.append("Dataset de treinamento contém categoria fora das nove oficiais.")
        expected_cols = ["transaction_id", "descricao", "categoria", "subcategoria", "estabelecimento", "user_id", "origem"]
        if list(training.columns) != expected_cols:
            errors.append(f"Colunas do dataset de treinamento incorretas: {list(training.columns)}")
        else:
            if not training["origem"].isin(["simulacao", "amostragem"]).all():
                errors.append("Coluna origem deve ser simulacao ou amostragem.")
            if training["estabelecimento"].isna().any() or (training["estabelecimento"].astype(str).str.strip() == "").any():
                errors.append("Dataset de treinamento contém estabelecimento vazio.")
            if training["transaction_id"].duplicated().any():
                errors.append("Dataset de treinamento contém transaction_id duplicados.")
            simulated = training.loc[training["origem"] == "simulacao", "transaction_id"]
            if set(simulated) & set(transactions.loc[transactions["natureza"] != "DESPESA", "transaction_id"]):
                errors.append("Dataset de treinamento contém transações que não são DESPESA.")

    summary = {
        "transactions": len(transactions),
        "users": len(users),
        "training_rows": len(pd.read_csv(training_path, sep=";", encoding="utf-8-sig")) if training_path.exists() else 0,
        "training_sampled_rows": int((pd.read_csv(training_path, sep=";", encoding="utf-8-sig")["origem"] == "amostragem").sum()) if training_path.exists() else 0,
        "statement_files": len(statement_files),
        "refunds": int((transactions["natureza"] == "ESTORNO").sum()),
        "transfer_rows": int((transactions["natureza"] == "TRANSFERENCIA").sum()),
        "recurring_rows": int((transactions["recurrence_id"].fillna("") != "").sum()),
    }
    return errors, summary
