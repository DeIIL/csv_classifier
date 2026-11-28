"""Configurações do dataset sintético CSV Classifier (v1.0)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

SEED = 42
START_DATE = date(2026, 6, 1)
END_DATE = date(2026, 11, 30)

PROFILE_COUNTS = {
    "Assalariado": 5,
    "Estudante": 4,
    "Autônomo": 3,
    "Consumidor frequente": 3,
    "Orçamento familiar": 3,
    "Serviços digitais": 2,
}

CATEGORIES = {
    "Alimentação": ["Supermercado", "Delivery", "Restaurante", "Padaria/Lanche"],
    "Habitação": ["Aluguel", "Condomínio", "Manutenção"],
    "Contas e serviços": ["Energia", "Água", "Internet", "Telefonia"],
    "Despesas médicas": ["Farmácia", "Consultas", "Exames", "Plano de saúde"],
    "Lazer": ["Cinema", "Jogos", "Bares/Eventos", "Viagens"],
    "Vestuário": ["Roupas", "Calçados", "Acessórios"],
    "Assinaturas": ["Streaming", "Software", "Jogos/Clubes", "Nuvem/IA"],
    "Transporte": ["Transporte Público", "Apps de Mobilidade", "Combustível", "Pedágio/Estacionamento"],
    "Outros": ["Educação", "Impostos", "Insumos profissionais", "Compras online"],
}

# Todos os meios representam movimentações identificáveis em um extrato de conta corrente.
PAYMENT_PROBABILITIES = {
    "Estudante": {
        "Pix": 0.60, "Cartão de Débito": 0.36, "Boleto": 0.03,
        "Débito Automático": 0.00, "TED / Transferência": 0.01,
    },
    "Assalariado": {
        "Pix": 0.38, "Cartão de Débito": 0.31, "Boleto": 0.15,
        "Débito Automático": 0.13, "TED / Transferência": 0.03,
    },
    "Autônomo": {
        "Pix": 0.58, "Cartão de Débito": 0.23, "Boleto": 0.10,
        "Débito Automático": 0.03, "TED / Transferência": 0.06,
    },
    "Consumidor frequente": {
        "Pix": 0.55, "Cartão de Débito": 0.28, "Boleto": 0.07,
        "Débito Automático": 0.07, "TED / Transferência": 0.03,
    },
    "Orçamento familiar": {
        "Pix": 0.33, "Cartão de Débito": 0.25, "Boleto": 0.20,
        "Débito Automático": 0.19, "TED / Transferência": 0.03,
    },
    "Serviços digitais": {
        "Pix": 0.62, "Cartão de Débito": 0.26, "Boleto": 0.06,
        "Débito Automático": 0.06, "TED / Transferência": 0.00,
    },
}

INCOME_PAYMENT_PROBABILITIES = {"Pix": 0.55, "TED / Transferência": 0.45}
HOUSING_BILLS_PAYMENT_PROBABILITIES = {
    "Boleto": 0.45, "Débito Automático": 0.35, "Pix": 0.20
}
SUBSCRIPTION_PAYMENT_PROBABILITIES = {"Pix": 0.70, "Débito Automático": 0.30}
TAX_PAYMENT_PROBABILITIES = {"Pix": 0.60, "Boleto": 0.40}

@dataclass(frozen=True)
class ExpenseRule:
    category: str
    subcategories: tuple[str, ...]
    q_min: int
    q_max: int
    mean: float
    std: float
    v_min: float
    v_max: float
    timing: str = "uniform"


EXPENSE_RULES: dict[str, list[ExpenseRule]] = {
    "Estudante": [
        ExpenseRule("Alimentação", ("Padaria/Lanche", "Restaurante", "Supermercado", "Delivery"), 18, 28, 18.50, 8.00, 6.00, 48.00),
        ExpenseRule("Transporte", ("Transporte Público", "Apps de Mobilidade"), 10, 18, 14.00, 7.50, 4.50, 38.00),
        ExpenseRule("Lazer", ("Bares/Eventos", "Cinema", "Jogos"), 4, 8, 45.00, 22.00, 15.00, 115.00, "fim_de_semana"),
        ExpenseRule("Outros", ("Educação",), 1, 3, 28.00, 18.00, 5.00, 85.00),
        ExpenseRule("Vestuário", ("Roupas", "Calçados"), 0, 2, 85.00, 35.00, 39.90, 180.00),
    ],
    "Assalariado": [
        ExpenseRule("Alimentação", ("Supermercado", "Restaurante", "Delivery"), 12, 18, 68.00, 75.00, 18.00, 390.00),
        ExpenseRule("Transporte", ("Combustível", "Apps de Mobilidade", "Transporte Público"), 6, 12, 48.00, 35.00, 10.00, 180.00),
        ExpenseRule("Lazer", ("Cinema", "Bares/Eventos", "Viagens"), 3, 6, 85.00, 40.00, 30.00, 210.00, "fim_de_semana"),
        ExpenseRule("Despesas médicas", ("Farmácia", "Consultas"), 1, 3, 85.00, 45.00, 25.00, 220.00),
        ExpenseRule("Vestuário", ("Roupas", "Calçados"), 1, 2, 145.00, 65.00, 50.00, 350.00),
    ],
    "Autônomo": [
        ExpenseRule("Outros", ("Insumos profissionais",), 2, 6, 190.00, 140.00, 35.00, 850.00),
        ExpenseRule("Alimentação", ("Supermercado", "Restaurante", "Delivery"), 14, 22, 52.00, 45.00, 15.00, 310.00),
        ExpenseRule("Transporte", ("Combustível", "Apps de Mobilidade"), 6, 12, 50.00, 35.00, 12.00, 170.00),
        ExpenseRule("Lazer", ("Bares/Eventos", "Cinema"), 2, 4, 95.00, 50.00, 30.00, 240.00, "fim_de_semana"),
        ExpenseRule("Despesas médicas", ("Farmácia", "Consultas"), 1, 2, 95.00, 55.00, 25.00, 260.00),
    ],
    "Consumidor frequente": [
        ExpenseRule("Vestuário", ("Roupas", "Calçados", "Acessórios"), 3, 7, 220.00, 130.00, 59.90, 750.00, "fim_de_semana"),
        ExpenseRule("Outros", ("Compras online",), 3, 5, 210.00, 140.00, 49.90, 780.00, "fim_de_semana"),
        ExpenseRule("Alimentação", ("Delivery", "Restaurante", "Supermercado"), 18, 28, 68.00, 38.00, 24.00, 240.00, "fim_de_semana"),
        ExpenseRule("Lazer", ("Bares/Eventos", "Cinema", "Viagens"), 6, 10, 140.00, 85.00, 40.00, 450.00, "fim_de_semana"),
        ExpenseRule("Transporte", ("Apps de Mobilidade",), 8, 15, 32.00, 16.00, 12.00, 95.00, "fim_de_semana"),
    ],
    "Orçamento familiar": [
        ExpenseRule("Alimentação", ("Supermercado", "Restaurante", "Padaria/Lanche"), 10, 16, 235.00, 175.00, 45.00, 880.00, "fim_de_semana"),
        ExpenseRule("Despesas médicas", ("Farmácia", "Consultas", "Exames"), 2, 5, 180.00, 120.00, 40.00, 650.00),
        ExpenseRule("Transporte", ("Combustível", "Pedágio/Estacionamento"), 5, 9, 150.00, 75.00, 25.00, 380.00),
        ExpenseRule("Lazer", ("Viagens", "Cinema", "Bares/Eventos"), 1, 2, 190.00, 95.00, 60.00, 460.00, "fim_de_semana"),
        ExpenseRule("Vestuário", ("Roupas", "Calçados"), 1, 2, 180.00, 85.00, 60.00, 420.00, "fim_de_semana"),
    ],
    "Serviços digitais": [
        ExpenseRule("Alimentação", ("Delivery", "Supermercado", "Restaurante"), 12, 18, 48.00, 25.00, 16.00, 145.00, "fim_de_semana"),
        ExpenseRule("Lazer", ("Jogos", "Cinema"), 1, 3, 115.00, 75.00, 24.90, 350.00),
        ExpenseRule("Outros", ("Compras online",), 1, 2, 145.00, 90.00, 35.00, 420.00),
        ExpenseRule("Transporte", ("Apps de Mobilidade",), 4, 8, 26.00, 12.00, 10.00, 65.00),
    ],
}

# Regras recorrentes: cada item é configurado como uma série individual por usuário.
# fixed=True conserva o valor-base por 6 meses; fixed=False varia a cada cobrança.
RECURRING_RULES = {
    "Assalariado": [
        {"category": "Habitação", "subcategory": "Aluguel", "prob": 0.80, "count": (1, 1), "fixed": True, "mu": 1150, "sigma": 250, "min": 750, "max": 1650, "timing": "inicio_mes"},
        {"category": "Habitação", "subcategory": "Condomínio", "prob": 0.50, "count": (1, 1), "fixed": True, "mu": 320, "sigma": 90, "min": 180, "max": 550, "timing": "inicio_mes"},
        {"category": "Contas e serviços", "subcategory": "Energia", "prob": 1.00, "count": (1, 1), "fixed": False, "mu": 175, "sigma": 35, "min": 110, "max": 260, "timing": "inicio_mes"},
        {"category": "Contas e serviços", "subcategory": "Água", "prob": 0.90, "count": (1, 1), "fixed": False, "mu": 75, "sigma": 18, "min": 50, "max": 120, "timing": "inicio_mes"},
        {"category": "Contas e serviços", "subcategory": "Internet", "prob": 1.00, "count": (1, 1), "fixed": True, "mu": 109.90, "sigma": 15, "min": 89.90, "max": 149.90, "timing": "inicio_mes"},
        {"category": "Assinaturas", "subcategory": ["Streaming", "Software"], "prob": 1.00, "count": (2, 3), "fixed": True, "mu": 42, "sigma": 15, "min": 19.90, "max": 79.90, "timing": "dia_fixo"},
    ],
    "Autônomo": [
        {"category": "Habitação", "subcategory": "Aluguel", "prob": 1.00, "count": (1, 1), "fixed": True, "mu": 1150, "sigma": 250, "min": 800, "max": 1500, "timing": "inicio_mes"},
        {"category": "Habitação", "subcategory": "Condomínio", "prob": 1.00, "count": (1, 1), "fixed": True, "mu": 320, "sigma": 80, "min": 200, "max": 450, "timing": "inicio_mes"},
        {"category": "Contas e serviços", "subcategory": "Energia", "prob": 1.00, "count": (1, 1), "fixed": False, "mu": 175, "sigma": 35, "min": 110, "max": 250, "timing": "inicio_mes"},
        {"category": "Contas e serviços", "subcategory": "Água", "prob": 1.00, "count": (1, 1), "fixed": False, "mu": 75, "sigma": 18, "min": 50, "max": 110, "timing": "inicio_mes"},
        {"category": "Contas e serviços", "subcategory": "Internet", "prob": 1.00, "count": (1, 1), "fixed": True, "mu": 129.90, "sigma": 15, "min": 99.90, "max": 159.90, "timing": "inicio_mes"},
        {"category": "Outros", "subcategory": "Impostos", "prob": 1.00, "count": (1, 2), "fixed": True, "mu": 145, "sigma": 95, "min": 75, "max": 480, "timing": "dia_fixo_20"},
    ],
    "Consumidor frequente": [
        {"category": "Habitação", "subcategory": "Aluguel", "prob": 1.00, "count": (1, 1), "fixed": True, "mu": 1150, "sigma": 200, "min": 900, "max": 1400, "timing": "inicio_mes"},
        {"category": "Contas e serviços", "subcategory": "Energia", "prob": 1.00, "count": (1, 1), "fixed": False, "mu": 165, "sigma": 30, "min": 110, "max": 230, "timing": "inicio_mes"},
        {"category": "Contas e serviços", "subcategory": "Internet", "prob": 1.00, "count": (1, 1), "fixed": True, "mu": 119.90, "sigma": 12, "min": 99.90, "max": 149.90, "timing": "inicio_mes"},
        {"category": "Assinaturas", "subcategory": ["Streaming", "Jogos/Clubes", "Software"], "prob": 1.00, "count": (3, 5), "fixed": True, "mu": 45, "sigma": 20, "min": 19.90, "max": 89.90, "timing": "dia_fixo"},
    ],
    "Orçamento familiar": [
        {"category": "Habitação", "subcategory": "Aluguel", "prob": 1.00, "count": (1, 1), "fixed": True, "mu": 2200, "sigma": 500, "min": 1600, "max": 2850, "timing": "inicio_mes"},
        {"category": "Habitação", "subcategory": "Condomínio", "prob": 1.00, "count": (1, 1), "fixed": True, "mu": 650, "sigma": 150, "min": 450, "max": 950, "timing": "inicio_mes"},
        {"category": "Contas e serviços", "subcategory": "Energia", "prob": 1.00, "count": (1, 1), "fixed": False, "mu": 350, "sigma": 70, "min": 220, "max": 480, "timing": "inicio_mes"},
        {"category": "Contas e serviços", "subcategory": "Água", "prob": 1.00, "count": (1, 1), "fixed": False, "mu": 145, "sigma": 35, "min": 95, "max": 210, "timing": "inicio_mes"},
        {"category": "Contas e serviços", "subcategory": "Internet", "prob": 1.00, "count": (1, 1), "fixed": True, "mu": 165, "sigma": 20, "min": 129.90, "max": 199.90, "timing": "inicio_mes"},
        {"category": "Despesas médicas", "subcategory": "Plano de saúde", "prob": 1.00, "count": (1, 1), "fixed": True, "mu": 700, "sigma": 150, "min": 480, "max": 980, "timing": "inicio_mes"},
        {"category": "Outros", "subcategory": "Educação", "prob": 1.00, "count": (1, 2), "fixed": True, "mu": 650, "sigma": 340, "min": 280, "max": 1600, "timing": "inicio_mes"},
    ],
    "Serviços digitais": [
        {"category": "Habitação", "subcategory": "Aluguel", "prob": 1.00, "count": (1, 1), "fixed": True, "mu": 1000, "sigma": 200, "min": 750, "max": 1250, "timing": "inicio_mes"},
        {"category": "Contas e serviços", "subcategory": "Internet", "prob": 1.00, "count": (1, 1), "fixed": True, "mu": 160, "sigma": 20, "min": 119.90, "max": 199.90, "timing": "inicio_mes"},
        {"category": "Contas e serviços", "subcategory": "Energia", "prob": 1.00, "count": (1, 1), "fixed": False, "mu": 150, "sigma": 25, "min": 95, "max": 210, "timing": "inicio_mes"},
    ],
}

SALDO_INICIAL_RANGES = {
    "Estudante": (150, 800),
    "Assalariado": (800, 3500),
    "Autônomo": (1000, 5000),
    "Consumidor frequente": (600, 2800),
    "Orçamento familiar": (2000, 8000),
    "Serviços digitais": (500, 2200),
}

INCOME_REFERENCE_RANGES = {
    "Estudante": (900, 1800),
    "Assalariado": (3200, 6500),
    "Autônomo": (2500, 9500),
    "Consumidor frequente": (4800, 9500),
    "Orçamento familiar": (8000, 15500),
    "Serviços digitais": (2300, 5000),
}
