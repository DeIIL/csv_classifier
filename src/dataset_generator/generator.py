"""Gerador do dataset sintético CSV Classifier.

Gera um histórico rotulado (para análise e treinamento) e extratos Nubank-like
sem categorias (para simular a importação feita pelo usuário).
"""

from __future__ import annotations

import calendar
import csv
import random
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import truncnorm

from .config import (
    CATEGORIES,
    END_DATE,
    EXPENSE_RULES,
    INCOME_REFERENCE_RANGES,
    INCOME_PAYMENT_PROBABILITIES,
    PAYMENT_PROBABILITIES,
    PROFILE_COUNTS,
    RECURRING_RULES,
    SALDO_INICIAL_RANGES,
    SEED,
    START_DATE,
    HOUSING_BILLS_PAYMENT_PROBABILITIES,
    SUBSCRIPTION_PAYMENT_PROBABILITIES,
    TAX_PAYMENT_PROBABILITIES,
)
from .descriptions import (
    COMPANIES,
    expense_description,
    fictitious_person,
    income_description,
    build_merchant,
    transfer_description,
)

TRANSACTION_COLUMNS = [
    "transaction_id", "user_id", "perfil", "data", "hora", "direcao",
    "natureza", "categoria", "subcategoria", "meio_pagamento",
    "recurrence_id", "related_transaction_id", "descricao", "valor",
    "saldo_pos_transacao", "estabelecimento",
]
STATEMENT_COLUMNS = ["Data", "Valor", "Identificador", "Descrição"]


class DatasetGenerator:
    def __init__(self, seed: int = SEED) -> None:
        # Atende à especificação de reprodutibilidade e mantém RNGs locais.
        random.seed(seed)
        np.random.seed(seed)
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.seed = seed
        self.transactions: list[dict[str, Any]] = []
        self.users: list[dict[str, Any]] = []
        self._tx_counter = 1
        self._user_state: dict[str, dict[str, Any]] = {}
        self._habits: dict[tuple[str, str, str], list[str]] = {}

    def truncated_normal(self, mean: float, std: float, low: float, high: float) -> float:
        if high <= low:
            return round(float(low), 2)
        if std <= 0:
            return round(min(max(mean, low), high), 2)
        a = (low - mean) / std
        b = (high - mean) / std
        value = truncnorm.rvs(a, b, loc=mean, scale=std, random_state=self.np_rng)
        return round(float(value), 2)

    def random_amount(self, mean: float, std: float, low: float, high: float) -> float:
        return self.truncated_normal(mean, std, low, high)

    @staticmethod
    def month_starts() -> list[date]:
        result = []
        year, month = START_DATE.year, START_DATE.month
        while (year, month) <= (END_DATE.year, END_DATE.month):
            result.append(date(year, month, 1))
            if month == 12:
                year, month = year + 1, 1
            else:
                month += 1
        return result

    def month_last_day(self, month_start: date) -> date:
        return date(month_start.year, month_start.month, calendar.monthrange(month_start.year, month_start.month)[1])

    def make_date(self, month_start: date, timing: str = "uniform", fixed_day: int | None = None) -> date:
        last_day = calendar.monthrange(month_start.year, month_start.month)[1]
        if fixed_day is not None:
            day = min(max(1, fixed_day), last_day)
            return date(month_start.year, month_start.month, day)
        if timing == "inicio_mes":
            day = self.rng.randint(1, min(10, last_day))
        elif timing == "dia_fixo_20":
            day = min(20, last_day)
        elif timing == "fim_de_semana":
            all_days = [date(month_start.year, month_start.month, d) for d in range(1, last_day + 1)]
            weekend_days = [d for d in all_days if d.weekday() in (4, 5, 6)]
            weekday_days = [d for d in all_days if d.weekday() in (0, 1, 2, 3)]
            pool = weekend_days if self.rng.random() < 0.65 else weekday_days
            chosen = self.rng.choice(pool or all_days)
            return chosen
        else:
            day = self.rng.randint(1, last_day)
        return date(month_start.year, month_start.month, day)

    def make_datetime(self, month_start: date, timing: str = "uniform", fixed_day: int | None = None) -> datetime:
        day = self.make_date(month_start, timing, fixed_day)
        hour = self.rng.randint(7, 22)
        minute = self.rng.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55])
        second = self.rng.randint(0, 59)
        return datetime.combine(day, time(hour, minute, second))

    def choose_weighted(self, weights: dict[str, float]) -> str:
        labels = list(weights.keys())
        probabilities = np.array(list(weights.values()), dtype=float)
        total = probabilities.sum()
        if total <= 0:
            raise ValueError("Distribuição de probabilidades vazia ou inválida.")
        probabilities = probabilities / total
        return str(self.np_rng.choice(labels, p=probabilities))

    def choose_payment(self, profile: str, category: str, subcategory: str, nature: str = "DESPESA") -> str:
        if nature in {"RENDA", "TRANSFERENCIA"}:
            return self.choose_weighted(INCOME_PAYMENT_PROBABILITIES)
        if nature in {"INVESTIMENTO", "BENEFICIO", "ESTORNO"}:
            return "Pix"
        if category in {"Habitação", "Contas e serviços"} or (category == "Outros" and subcategory == "Educação"):
            return self.choose_weighted(HOUSING_BILLS_PAYMENT_PROBABILITIES)
        if category == "Assinaturas":
            return self.choose_weighted(SUBSCRIPTION_PAYMENT_PROBABILITIES)
        if category == "Outros" and subcategory == "Impostos":
            return self.choose_weighted(TAX_PAYMENT_PROBABILITIES)
        return self.choose_weighted(PAYMENT_PROBABILITIES[profile])

    def add_transaction(
        self,
        *,
        user_id: str,
        perfil: str,
        event_dt: datetime,
        direction: str,
        nature: str,
        category: str,
        subcategory: str,
        amount: float,
        payment_method: str,
        description: str,
        recurrence_id: str | None = None,
        related_transaction_id: str | None = None,
        estabelecimento: str = "",
    ) -> str:
        amount = round(float(amount), 2)
        if amount <= 0:
            raise ValueError(f"Valor inválido para transação: {amount}")
        tx_id = f"TXN_{self._tx_counter:06d}"
        self._tx_counter += 1
        self.transactions.append({
            "transaction_id": tx_id,
            "user_id": user_id,
            "perfil": perfil,
            "data": event_dt.strftime("%Y-%m-%d"),
            "hora": event_dt.strftime("%H:%M:%S"),
            "direcao": direction,
            "natureza": nature,
            "categoria": category,
            "subcategoria": subcategory,
            "meio_pagamento": payment_method,
            "recurrence_id": recurrence_id or "",
            "related_transaction_id": related_transaction_id or "",
            "descricao": description,
            "valor": amount,
            "saldo_pos_transacao": 0.0,
            "estabelecimento": estabelecimento,
        })
        return tx_id

    def add_expense(
        self,
        user: dict[str, Any],
        event_dt: datetime,
        category: str,
        subcategory: str,
        amount: float,
        recurrence_id: str | None = None,
        merchant: str | None = None,
        payment_method_override: str | None = None,
        description_override: str | None = None,
    ) -> str:
        payment = payment_method_override or self.choose_payment(user["perfil"], category, subcategory)
        if merchant is None:
            merchant = self.merchant_for_user(user, category, subcategory)
        description = description_override or expense_description(category, subcategory, payment, self.rng, merchant)
        return self.add_transaction(
            user_id=user["user_id"], perfil=user["perfil"], event_dt=event_dt,
            direction="SAIDA", nature="DESPESA", category=category,
            subcategory=subcategory, amount=amount, payment_method=payment,
            description=description, recurrence_id=recurrence_id,
            estabelecimento=merchant,
        )

    def merchant_for_user(self, user: dict[str, Any], category: str, subcategory: str) -> str:
        """Estabelecimento canônico habitual do usuário (2 a 6 por subcategoria)."""
        key = (user["user_id"], category, subcategory)
        habits = self._habits.get(key)
        if habits is None:
            habits = []
            target = self.rng.randint(2, 6)
            while len(habits) < target:
                name = build_merchant(category, subcategory, self.rng)
                if name not in habits:
                    habits.append(name)
            self._habits[key] = habits
        weights = [1.0 / (i + 1) ** 1.5 for i in range(len(habits))]
        return self.rng.choices(habits, weights=weights, k=1)[0]

    def add_income(
        self,
        user: dict[str, Any],
        event_dt: datetime,
        subcategory: str,
        amount: float,
        recurrence_id: str | None = None,
        payment_method: str | None = None,
    ) -> str:
        payment = payment_method or self.choose_payment(user["perfil"], "Renda", subcategory, "RENDA")
        description = income_description(subcategory, payment, self.rng)
        return self.add_transaction(
            user_id=user["user_id"], perfil=user["perfil"], event_dt=event_dt,
            direction="ENTRADA", nature="RENDA", category="Renda",
            subcategory=subcategory, amount=amount, payment_method=payment,
            description=description, recurrence_id=recurrence_id,
        )

    def add_non_expense(
        self,
        user: dict[str, Any],
        event_dt: datetime,
        nature: str,
        category: str,
        subcategory: str,
        amount: float,
        direction: str,
        payment_method: str,
        recurrence_id: str | None = None,
        related_transaction_id: str | None = None,
        description: str | None = None,
    ) -> str:
        if description is None:
            if nature == "TRANSFERENCIA":
                description = "Transferência"
            elif nature == "INVESTIMENTO":
                description = self.rng.choice(["Aplicação RDB", "Aplicação em RDB", "Aplicação financeira - RDB"])
            elif nature == "BENEFICIO":
                description = self.rng.choice(["Cashback recebido", "Crédito de cashback", "Benefício recebido - Cashback"])
            else:
                description = subcategory
        return self.add_transaction(
            user_id=user["user_id"], perfil=user["perfil"], event_dt=event_dt,
            direction=direction, nature=nature, category=category,
            subcategory=subcategory, amount=amount, payment_method=payment_method,
            description=description, recurrence_id=recurrence_id,
            related_transaction_id=related_transaction_id,
        )

    def create_users(self) -> None:
        profiles: list[str] = []
        for profile, quantity in PROFILE_COUNTS.items():
            profiles.extend([profile] * quantity)
        self.rng.shuffle(profiles)

        for index, profile in enumerate(profiles, start=1):
            user_id = f"USR_{index:02d}"
            saldo_min, saldo_max = SALDO_INICIAL_RANGES[profile]
            income_min, income_max = INCOME_REFERENCE_RANGES[profile]
            saldo_inicial = round(self.rng.uniform(saldo_min, saldo_max), 2)
            income_reference = round(self.rng.uniform(income_min, income_max), 2)
            income_type = "variable" if profile == "Autônomo" else "fixed"
            household_size = {
                "Estudante": self.rng.choice([1, 1, 2]),
                "Assalariado": 1,
                "Autônomo": 1,
                "Consumidor frequente": 1,
                "Orçamento familiar": self.rng.randint(3, 5),
                "Serviços digitais": 1,
            }[profile]
            user = {
                "user_id": user_id,
                "perfil": profile,
                "nome_ficticio": fictitious_person(self.rng),
                "saldo_inicial": saldo_inicial,
                "renda_mensal_referencia": income_reference,
                "tipo_renda": income_type,
                "qtd_moradores": household_size,
            }
            self.users.append(user)
            self._user_state[user_id] = {**user, "profile_state": {}}

    def _add_student_income(self, user: dict[str, Any]) -> None:
        target = float(user["renda_mensal_referencia"])
        # Bolsa é definida por usuário e permanece ativa nos seis meses.
        has_scholarship = self.rng.random() < 0.60 and target >= 1150
        scholarship_amount = 0.0
        if has_scholarship:
            max_scholarship = min(1100.0, target - 550.0)
            scholarship_amount = self.random_amount(850, 120, 600, max_scholarship)
        scholarship_day = self.rng.randint(5, 10)

        for month in self.month_starts():
            # Pix avulsos são gerados primeiro; a mesada completa o orçamento,
            # respeitando a faixa de R$ 400 a R$ 1.100.
            pix_count = self.rng.randint(1, 3)
            raw_pix = [self.random_amount(65, 25, 20, 130) for _ in range(pix_count)]
            available_after_scholarship = max(0.0, target - scholarship_amount)
            min_pix_total = max(pix_count * 20.0, available_after_scholarship - 1100.0)
            max_pix_total = min(pix_count * 130.0, available_after_scholarship - 400.0)

            if min_pix_total <= max_pix_total:
                desired_pix_total = min(max(sum(raw_pix), min_pix_total), max_pix_total)
                pix_amounts = self._rescale_bounded(
                    raw_pix, desired_pix_total, [20.0] * pix_count, [130.0] * pix_count
                )
                mesada_amount = round(available_after_scholarship - sum(pix_amounts), 2)
            else:
                # Para metas altas sem bolsa, a mesada atinge o teto e os Pix
                # complementam o orçamento até o máximo permitido por 1–3 recebimentos.
                pix_amounts = raw_pix
                mesada_amount = min(1100.0, max(400.0, available_after_scholarship - sum(pix_amounts)))
                if mesada_amount >= 1099.99 and target - scholarship_amount - mesada_amount > sum(pix_amounts):
                    pix_amounts = [130.0, 130.0, 130.0]

            # Divide a mesada em 1 ou 2 transferências no início do mês.
            mesada_count = self.rng.randint(1, 2)
            if mesada_count == 1:
                mesada_parts = [mesada_amount]
            else:
                mesada_parts = [round(mesada_amount * 0.60, 2), round(mesada_amount * 0.40, 2)]
            for part_index, part in enumerate(mesada_parts):
                day = self.rng.randint(1, 5) if len(mesada_parts) == 1 else (1 if part_index == 0 else 5)
                self.add_income(
                    user, self.make_datetime(month, fixed_day=day),
                    "Mesada/Auxílio familiar", part, f"REC_{user['user_id']}_MESADA"
                )

            if has_scholarship:
                self.add_income(
                    user, self.make_datetime(month, fixed_day=scholarship_day),
                    "Bolsa/Estágio", scholarship_amount, f"REC_{user['user_id']}_BOLSA"
                )

            for amount in pix_amounts:
                if amount >= 20.0:
                    self.add_income(
                        user, self.make_datetime(month, "uniforme"),
                        "Pix recebido avulso", amount
                    )

    def _add_salaried_income(self, user: dict[str, Any]) -> None:
        salary = self.random_amount(4400, 750, 3200, 6500)
        user["renda_mensal_referencia"] = salary
        two_parts = self.rng.random() >= 0.65
        fixed_day = self.rng.randint(1, 5)
        advance_day = self.rng.choice([15, 20])
        for month in self.month_starts():
            if two_parts:
                # 40% como complemento no dia 5 e 60% como adiantamento no dia 15 ou 20.
                self.add_income(user, self.make_datetime(month, fixed_day=5), "Salário complementar", round(salary * 0.40, 2), f"REC_{user['user_id']}_SALARIO_40")
                self.add_income(user, self.make_datetime(month, fixed_day=advance_day), "Adiantamento salarial", round(salary * 0.60, 2), f"REC_{user['user_id']}_SALARIO_60")
            else:
                self.add_income(user, self.make_datetime(month, fixed_day=fixed_day), "Salário CLT", salary, f"REC_{user['user_id']}_SALARIO")
            if self.rng.random() < 0.25:
                amount = self.random_amount(220, 90, 80, 450)
                self.add_income(user, self.make_datetime(month, "uniforme"), "Rendimento/Reembolso", amount)

    @staticmethod
    def _rescale_bounded(raw_values: list[float], target: float, lows: list[float], highs: list[float]) -> list[float]:
        """Redistribui valores para somarem target respeitando limites individuais."""
        if not raw_values:
            return []
        min_total, max_total = sum(lows), sum(highs)
        target = min(max(target, min_total), max_total)
        values = [min(max(v, lo), hi) for v, lo, hi in zip(raw_values, lows, highs)]
        for _ in range(200):
            diff = target - sum(values)
            if abs(diff) < 0.01:
                break
            if diff > 0:
                free = [i for i, v in enumerate(values) if v < highs[i] - 0.001]
            else:
                free = [i for i, v in enumerate(values) if v > lows[i] + 0.001]
            if not free:
                break
            weight_sum = sum(max(values[i], 1.0) for i in free)
            for i in free:
                share = max(values[i], 1.0) / weight_sum
                values[i] = min(highs[i], max(lows[i], values[i] + diff * share))
        # Corrige centavos em um elemento que ainda tenha espaço.
        residual = round(target - sum(values), 2)
        for i in range(len(values)):
            candidate = round(values[i] + residual, 2)
            if lows[i] <= candidate <= highs[i]:
                values[i] = candidate
                break
        return [round(v, 2) for v in values]

    def _add_autonomous_income(self, user: dict[str, Any]) -> None:
        base_income = self.random_amount(5500, 1200, 3500, 7500)
        user["renda_mensal_referencia"] = base_income
        for month in self.month_starts():
            client_count = self.rng.randint(5, 14)
            platform_count = self.rng.randint(2, 6) if self.rng.random() < 0.85 else 0
            rows: list[tuple[str, float, float, float, float]] = []
            for _ in range(client_count):
                raw = self.random_amount(420, 310, 80, 2200)
                rows.append(("Pagamento de cliente", raw, 80, 2200, 0))
            for _ in range(platform_count):
                raw = self.random_amount(380, 240, 90, 1500)
                rows.append(("Liquidação de maquininha/plataforma", raw, 90, 1500, 1))
            shock = self.rng.uniform(0.60, 1.45)
            target = min(9500.0, max(2500.0, base_income * shock))
            # A renda-alvo mensal deriva da renda-base do usuário e do choque de demanda.
            # Os recebimentos individuais são redistribuídos sem violar seus limites.
            amounts = self._rescale_bounded([r[1] for r in rows], target, [r[2] for r in rows], [r[3] for r in rows])
            for (label, _, _, _, _), amount in zip(rows, amounts):
                self.add_income(user, self.make_datetime(month, "uniforme"), label, amount)

    def _draw_family_income_pair(self) -> tuple[float, float]:
        # Amostra os dois titulares até que a renda familiar fique na faixa definida.
        for _ in range(500):
            first = self.random_amount(6200, 1100, 4500, 9000)
            second = self.random_amount(4400, 950, 3000, 6500)
            total = first + second
            if 8000 <= total <= 15500:
                return first, second
        # Fallback determinístico e dentro dos limites.
        return 6200.0, 4400.0

    def _add_family_income(self, user: dict[str, Any]) -> None:
        first, second = self._draw_family_income_pair()
        user["renda_mensal_referencia"] = round(first + second, 2)
        day_first = self.rng.randint(1, 5)
        day_second = self.rng.randint(5, 10)
        for month in self.month_starts():
            self.add_income(user, self.make_datetime(month, fixed_day=day_first), "Renda do titular 1", first, f"REC_{user['user_id']}_RENDA_1")
            self.add_income(user, self.make_datetime(month, fixed_day=day_second), "Renda do titular 2", second, f"REC_{user['user_id']}_RENDA_2")
            if self.rng.random() < 0.35:
                amount = self.random_amount(320, 140, 120, 650)
                self.add_income(user, self.make_datetime(month, "uniforme"), "Reembolso médico", amount)

    def _add_consumer_income(self, user: dict[str, Any]) -> None:
        total_income = self.random_amount(6500, 1100, 4800, 9500)
        user["renda_mensal_referencia"] = total_income
        split = self.rng.random() < 0.30
        fixed_day = self.rng.randint(1, 5)
        for month in self.month_starts():
            if split:
                self.add_income(user, self.make_datetime(month, fixed_day=fixed_day), "Salário", round(total_income * 0.70, 2), f"REC_{user['user_id']}_RENDA_70")
                self.add_income(user, self.make_datetime(month, fixed_day=15), "Pró-labore", round(total_income * 0.30, 2), f"REC_{user['user_id']}_RENDA_30")
            else:
                self.add_income(user, self.make_datetime(month, fixed_day=fixed_day), "Salário", total_income, f"REC_{user['user_id']}_SALARIO")
            cashback_count = self.rng.randint(1, 3)
            for _ in range(cashback_count):
                amount = self.random_amount(45, 25, 15, 120)
                self.add_non_expense(
                    user, self.make_datetime(month, "uniforme"), "BENEFICIO", "Cashback",
                    "Cashback de compra", amount, "ENTRADA", "Pix",
                )

    def _add_digital_income(self, user: dict[str, Any]) -> None:
        income = self.random_amount(3500, 650, 2300, 5000)
        user["renda_mensal_referencia"] = income
        fixed_day = self.rng.randint(1, 5)
        for month in self.month_starts():
            self.add_income(user, self.make_datetime(month, fixed_day=fixed_day), "Salário/Renda regular", income, f"REC_{user['user_id']}_RENDA")

    def _add_profile_income(self, user: dict[str, Any]) -> None:
        profile = user["perfil"]
        if profile == "Estudante":
            self._add_student_income(user)
        elif profile == "Assalariado":
            self._add_salaried_income(user)
        elif profile == "Autônomo":
            self._add_autonomous_income(user)
        elif profile == "Consumidor frequente":
            self._add_consumer_income(user)
        elif profile == "Orçamento familiar":
            self._add_family_income(user)
        elif profile == "Serviços digitais":
            self._add_digital_income(user)

    def _generate_recurring_series(self, user: dict[str, Any]) -> None:
        profile = user["perfil"]
        series_specs = list(RECURRING_RULES.get(profile, []))
        if profile == "Estudante":
            series_specs.append({"category": "Assinaturas", "subcategory": ["Streaming"], "prob": 1.0, "count": (1, 2), "fixed": True, "mu": 17.90, "sigma": 5.00, "min": 10.90, "max": 34.90, "timing": "dia_fixo"})
        if profile == "Serviços digitais":
            # Número de assinaturas ativas é definido uma única vez por usuário.
            n_subscriptions = self.rng.randint(8, 14)
            series_specs.append({"category": "Assinaturas", "subcategory": ["Streaming", "Software", "Jogos/Clubes", "Nuvem/IA"], "prob": 1.0, "count": (n_subscriptions, n_subscriptions), "fixed": True, "mu": 42, "sigma": 24, "min": 9.90, "max": 119.90, "timing": "dia_fixo"})

        for spec in series_specs:
            if self.rng.random() > float(spec.get("prob", 1.0)):
                continue
            count_min, count_max = spec.get("count", (1, 1))
            count = self.rng.randint(count_min, count_max)
            for series_index in range(count):
                category = spec["category"]
                subcat_options = spec["subcategory"]
                subcategory = self.rng.choice(subcat_options) if isinstance(subcat_options, list) else subcat_options
                recurrence_id = f"REC_{user['user_id']}_{len(self.transactions):06d}_{series_index:02d}"
                fixed = bool(spec.get("fixed", True))
                base_amount = self.random_amount(spec["mu"], spec["sigma"], spec["min"], spec["max"])
                day = 20 if spec.get("timing") == "dia_fixo_20" else self.rng.randint(1, 28)
                if spec.get("timing") == "inicio_mes":
                    day = self.rng.randint(1, 10)
                merchant = self.merchant_for_user(user, category, subcategory)
                payment_method = self.choose_payment(profile, category, subcategory)
                series_description = expense_description(category, subcategory, payment_method, self.rng, merchant)
                for month in self.month_starts():
                    amount = base_amount if fixed else self.random_amount(spec["mu"], spec["sigma"], spec["min"], spec["max"])
                    event_dt = self.make_datetime(month, fixed_day=day)
                    self.add_expense(
                        user, event_dt, category, subcategory, amount, recurrence_id, merchant,
                        payment_method_override=payment_method, description_override=series_description,
                    )

    def _generate_salary_investment(self, user: dict[str, Any]) -> None:
        if user["perfil"] != "Assalariado" or self.rng.random() >= 0.70:
            return
        recurrence_id = f"REC_{user['user_id']}_APLICACAO_RDB"
        for month in self.month_starts():
            amount = self.random_amount(400, 150, 150, 900)
            day = self.rng.randint(6, 10)
            self.add_non_expense(
                user, self.make_datetime(month, fixed_day=day), "INVESTIMENTO", "Investimentos",
                "Aplicação RDB", amount, "SAIDA", "Pix", recurrence_id,
            )

    def _generate_variable_expenses(self, user: dict[str, Any]) -> None:
        profile = user["perfil"]
        for month in self.month_starts():
            for rule in EXPENSE_RULES[profile]:
                count = self.rng.randint(rule.q_min, rule.q_max)
                for _ in range(count):
                    subcategory = self.rng.choice(rule.subcategories)
                    amount = self.random_amount(rule.mean, rule.std, rule.v_min, rule.v_max)
                    event_dt = self.make_datetime(month, rule.timing)
                    self.add_expense(user, event_dt, rule.category, subcategory, amount)

    def _generate_transfers_between_users(self) -> None:
        """Gera transferências Pix pareadas entre dois usuários simulados."""
        by_id = {u["user_id"]: u for u in self.users}
        user_ids = list(by_id)
        for month in self.month_starts():
            pair_count = self.rng.randint(3, 5)
            used_pairs: set[tuple[str, str]] = set()
            for _ in range(pair_count):
                sender_id, receiver_id = self.rng.sample(user_ids, 2)
                if (sender_id, receiver_id) in used_pairs or (receiver_id, sender_id) in used_pairs:
                    continue
                used_pairs.add((sender_id, receiver_id))
                sender, receiver = by_id[sender_id], by_id[receiver_id]
                amount = self.random_amount(120, 70, 20, 450)
                event_dt = self.make_datetime(month, "uniforme")
                sender_name = receiver["nome_ficticio"]
                receiver_name = sender["nome_ficticio"]
                out_id = self.add_transaction(
                    user_id=sender_id, perfil=sender["perfil"], event_dt=event_dt,
                    direction="SAIDA", nature="TRANSFERENCIA", category="Transferência",
                    subcategory="Transferência entre usuários", amount=amount,
                    payment_method="Pix", description=transfer_description("SAIDA", self.rng, sender_name),
                )
                in_id = self.add_transaction(
                    user_id=receiver_id, perfil=receiver["perfil"], event_dt=event_dt,
                    direction="ENTRADA", nature="TRANSFERENCIA", category="Transferência",
                    subcategory="Transferência entre usuários", amount=amount,
                    payment_method="Pix", description=transfer_description("ENTRADA", self.rng, receiver_name),
                    related_transaction_id=out_id,
                )
                # Relacionamento bidirecional entre as duas linhas do mesmo Pix.
                for tx in reversed(self.transactions):
                    if tx["transaction_id"] == out_id:
                        tx["related_transaction_id"] = in_id
                        break

    def _generate_refunds(self) -> None:
        for user in self.users:
            if user["perfil"] != "Consumidor frequente":
                continue
            for month in self.month_starts():
                if self.rng.random() >= 0.45:
                    continue
                month_end = self.month_last_day(month)
                candidates = []
                for tx in self.transactions:
                    if tx["user_id"] != user["user_id"] or tx["natureza"] != "DESPESA":
                        continue
                    if tx["categoria"] not in {"Vestuário", "Outros"}:
                        continue
                    original_date = date.fromisoformat(tx["data"])
                    if original_date.month == month.month and original_date.year == month.year and original_date <= month_end - timedelta(days=1):
                        candidates.append(tx)
                self.rng.shuffle(candidates)
                refunds_created = 0
                target_refunds = self.rng.randint(1, 2)
                for original in candidates:
                    if refunds_created >= target_refunds:
                        break
                    original_date = date.fromisoformat(original["data"])
                    max_refund_day = min(month_end, original_date + timedelta(days=15))
                    if max_refund_day <= original_date:
                        continue
                    refund_date = original_date + timedelta(days=self.rng.randint(1, (max_refund_day - original_date).days))
                    fraction = self.rng.choice([0.50, 0.75, 1.00])
                    refund_amount = round(original["valor"] * fraction, 2)
                    description = f"Estorno - {original['descricao']}"
                    self.add_transaction(
                        user_id=user["user_id"], perfil=user["perfil"],
                        event_dt=datetime.combine(refund_date, time(self.rng.randint(8, 20), self.rng.randint(0, 59), 0)),
                        direction="ENTRADA", nature="ESTORNO", category=original["categoria"],
                        subcategory=original["subcategoria"], amount=refund_amount,
                        payment_method="Pix", description=description,
                        related_transaction_id=original["transaction_id"],
                    )
                    refunds_created += 1
                    if self.rng.random() < 0.55:
                        break

    def _apply_running_balances(self) -> None:
        initial_balances = {u["user_id"]: u["saldo_inicial"] for u in self.users}
        current_balances = dict(initial_balances)
        self.transactions.sort(key=lambda x: (x["data"], x["hora"], x["transaction_id"]))
        for tx in self.transactions:
            signed = tx["valor"] if tx["direcao"] == "ENTRADA" else -tx["valor"]
            current_balances[tx["user_id"]] = round(current_balances[tx["user_id"]] + signed, 2)
            tx["saldo_pos_transacao"] = current_balances[tx["user_id"]]

    def generate(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        self.create_users()
        for user in self.users:
            self._add_profile_income(user)
            self._generate_recurring_series(user)
            self._generate_salary_investment(user)
            self._generate_variable_expenses(user)
        self._generate_transfers_between_users()
        self._generate_refunds()
        self._apply_running_balances()

        transactions_df = pd.DataFrame(self.transactions, columns=TRANSACTION_COLUMNS)
        users_df = pd.DataFrame(self.users)
        category_rows = []
        for category, subcategories in CATEGORIES.items():
            for subcategory in subcategories:
                category_rows.append({"categoria": category, "subcategoria": subcategory})
        categories_df = pd.DataFrame(category_rows)
        return transactions_df, users_df, categories_df

    def sample_labeled_descriptions(self, per_subcategory: int = 120) -> pd.DataFrame:
        """Linhas extras de treino com estabelecimentos novos (não ligados a usuário).

        Usa RNGs próprios (seed + 1); o fluxo da simulação não é afetado.
        """
        rng = random.Random(self.seed + 1)
        saved_rng, saved_np = self.rng, self.np_rng
        self.np_rng = np.random.default_rng(self.seed + 1)
        profiles = list(PROFILE_COUNTS)
        rows = []
        try:
            for category, subcategories in CATEGORIES.items():
                for subcategory in subcategories:
                    for _ in range(per_subcategory):
                        profile = rng.choice(profiles)
                        payment = self.choose_payment(profile, category, subcategory)
                        merchant = build_merchant(category, subcategory, rng)
                        rows.append({
                            "descricao": expense_description(category, subcategory, payment, rng, merchant),
                            "categoria": category,
                            "subcategoria": subcategory,
                            "estabelecimento": merchant,
                        })
        finally:
            self.rng, self.np_rng = saved_rng, saved_np
        rng.shuffle(rows)
        df = pd.DataFrame(rows, columns=["descricao", "categoria", "subcategoria", "estabelecimento"])
        df.insert(0, "transaction_id", [f"AMS_{i:06d}" for i in range(1, len(df) + 1)])
        df["user_id"] = "AMOSTRA"
        df["origem"] = "amostragem"
        return df


def _format_brl_signed(value: float, direction: str) -> str:
    signed = value if direction == "ENTRADA" else -value
    text = f"{abs(signed):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{'-' if signed < 0 else ''}{text}"


def write_csv(df: pd.DataFrame, path: Path, columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, sep=";", encoding="utf-8-sig", columns=columns)


def export_dataset(
    transactions: pd.DataFrame,
    users: pd.DataFrame,
    categories: pd.DataFrame,
    output_dir: Path,
    sampled: pd.DataFrame | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    p_transactions = output_dir / "transactions.csv"
    write_csv(transactions, p_transactions)
    paths["transactions"] = p_transactions

    p_users = output_dir / "reference" / "users.csv"
    write_csv(users, p_users)
    paths["users"] = p_users

    p_categories = output_dir / "reference" / "categories.csv"
    write_csv(categories, p_categories)
    paths["categories"] = p_categories

    # Dataset supervisionado: somente despesas de consumo. Estornos, investimentos,
    # cashback e transferências não entram no treinamento do primeiro classificador.
    labeled = transactions.loc[transactions["natureza"] == "DESPESA", [
        "transaction_id", "descricao", "categoria", "subcategoria", "estabelecimento", "user_id"
    ]].copy()
    labeled["origem"] = "simulacao"
    if sampled is not None and len(sampled):
        labeled = pd.concat([labeled, sampled[list(labeled.columns)]], ignore_index=True)
    p_training = output_dir / "training" / "transactions_labeled.csv"
    write_csv(labeled, p_training)
    paths["training"] = p_training

    # Gera um extrato Nubank-like por usuário, sem categorias e sem campos internos.
    statement_dir = output_dir / "synthetic_statements"
    statement_dir.mkdir(parents=True, exist_ok=True)
    for user_id, group in transactions.groupby("user_id", sort=True):
        records = []
        for _, tx in group.sort_values(["data", "hora", "transaction_id"]).iterrows():
            records.append({
                "Data": datetime.strptime(tx["data"], "%Y-%m-%d").strftime("%d/%m/%Y"),
                "Valor": _format_brl_signed(float(tx["valor"]), str(tx["direcao"])),
                "Identificador": tx["transaction_id"],
                "Descrição": tx["descricao"],
            })
        statement_path = statement_dir / f"nubank_{user_id.lower()}.csv"
        with statement_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=STATEMENT_COLUMNS, delimiter=";", quoting=csv.QUOTE_MINIMAL)
            writer.writeheader()
            writer.writerows(records)
    paths["statements"] = statement_dir

    # Extrato de demonstração: primeiro usuário em ordem alfabética de ID.
    demo_user = sorted(transactions["user_id"].unique())[0]
    demo_path = output_dir / "test" / "nubank_extrato_demo.csv"
    demo_path.parent.mkdir(parents=True, exist_ok=True)
    demo_source = statement_dir / f"nubank_{demo_user.lower()}.csv"
    demo_path.write_bytes(demo_source.read_bytes())
    paths["demo_statement"] = demo_path

    return paths
