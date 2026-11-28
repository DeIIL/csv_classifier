## 1. Arquitetura Revisada do Dataset (Especificação v1.0)

### 1.1. Parâmetros Globais e Reprodutibilidade

* **Período de Geração:** Seis meses completos de histórico, de **junho a novembro de 2026** (`2026-06-01` a `2026-11-30`), sem amarração fixa a 180 dias.
* **Reprodutibilidade (`Seed`):** Inicialização obrigatória de `SEED = 42` tanto no módulo nativo (`random.seed(SEED)`) quanto no NumPy/SciPy (`np.random.seed(SEED)`).
* **Distribuição dos 20 Usuários:** `Assalariado` (5), `Estudante` (4), `Autônomo` (3), `Consumidor frequente` (3), `Orçamento familiar` (3) e `Serviços digitais` (2).
* **Amostragem de Valores (`Truncated Normal`):** Substituição de `np.clip` por normal truncada (`scipy.stats.truncnorm`), eliminando picos artificiais nas extremidades $V_{\min}$ e $V_{\max}$:

$$a = \frac{V_{\min} - \mu}{\sigma}, \quad b = \frac{V_{\max} - \mu}{\sigma}, \quad V \sim \mathcal{N}_{\text{trunc}}(\mu, \sigma, a, b)$$






### 1.2. Esquema do Extrato de Conta Corrente (`v1.0`)

Cada linha representa uma movimentação bancária de conta corrente (padrão extrato Nubank), separando a **natureza contábil** da **categoria de despesa** para não contaminar o classificador com investimentos, estornos ou cashback:

| Coluna | Tipo | Descrição / Domínio |
| --- | --- | --- |
| `transaction_id` | `str` | Identificador único da transação (`TXN_000001`). |
| `user_id` | `str` | Identificador do usuário (`USR_01` a `USR_20`). |
| `perfil` | `str` | Perfil comportamental do usuário (6 perfis). |
| `data` / `hora` | `str` | `YYYY-MM-DD` (`2026-06-01` a `2026-11-30`) e `HH:MM:SS`. |
| `direcao` | `str` | `ENTRADA` ou `SAIDA`. |
| `natureza` | `str` | `RENDA`, `DESPESA`, `INVESTIMENTO`, `ESTORNO`, `BENEFICIO` ou `TRANSFERENCIA`. |
| `categoria` | `str` | Para `DESPESA` e `ESTORNO`: estritamente uma das **9 categorias oficiais**. Para demais naturezas: `Renda`, `Investimentos`, `Cashback` ou `Transferência`. |
| `subcategoria` | `str` | Detalhamento granular (ex.: `Supermercado`, `Delivery`, `Aluguel`, `Energia`, `Educação`, `Impostos`). |
| `meio_pagamento` | `str` | `Pix`, `Cartão de Débito`, `Boleto`, `Débito Automático` ou `TED / Transferência`. |
| `recurrence_id` | `str | None` | Identificador da série recorrente (ex.: `REC_USR01_ALUGUEL`), permitindo rastrear a série nos 6 meses. |
| `related_transaction_id` | `str | None` | Vincula um `ESTORNO` à compra original ou identifica pares de `TRANSFERENCIA`. |
| `descricao` | `str` | Descrição sorteada do pool compartilhado entre todos os perfis. |
| `valor` / `saldo_pos_transacao` | `float` | Valor monetário positivo (`2` casas decimais) e saldo resultante em conta. |

### 1.3. Taxonomia Oficial (9 Categorias Principais + Subcategorias)

Para manter a precisão do classificador e preservar a granularidade analítica dos perfis, todas as despesas e estornos são mapeados exclusivamente nas **9 categorias oficiais** abaixo:

| # | Categoria Principal | Subcategorias Mapeadas |
| --- | --- | --- |
| 1 | **Alimentação** | `Supermercado`, `Delivery`, `Restaurante`, `Padaria/Lanche` |
| 2 | **Habitação** | `Aluguel`, `Condomínio`, `Manutenção` |
| 3 | **Contas e serviços** | `Energia`, `Água`, `Internet`, `Telefonia` |
| 4 | **Despesas médicas** | `Farmácia`, `Consultas`, `Exames`, `Plano de saúde` |
| 5 | **Lazer** | `Cinema`, `Jogos`, `Bares/Eventos`, `Viagens` |
| 6 | **Vestuário** | `Roupas`, `Calçados`, `Acessórios` |
| 7 | **Assinaturas** | `Streaming`, `Software`, `Jogos/Clubes`, `Nuvem/IA` |
| 8 | **Transporte** | `Transporte Público`, `Apps de Mobilidade`, `Combustível`, `Pedágio/Estacionamento` |
| 9 | **Outros** | `Educação`, `Impostos`, `Insumos profissionais`, `Compras online` |

### 1.4. Regras de Meios de Pagamento (Conta Corrente v1.0 vs. Fatura Futura)

Na versão 1.0 (extrato de conta corrente), compras individuais no **Cartão de Crédito** não são emitidas para evitar inconsistência com extratos bancários reais e duplicação de gastos. As probabilidades variáveis foram renormalizadas sobre os cinco meios de conta corrente, mantendo as regras de crédito isoladas para uma futura importação de fatura:

| Perfil | Pix | Cartão de Débito | Boleto | Débito Automático | TED / Transferência |
| --- | --- | --- | --- | --- | --- |
| **Estudante** | `0.60` | `0.36` | `0.03` | `0.00` | `0.01` |
| **Assalariado** | `0.38` | `0.31` | `0.15` | `0.13` | `0.03` |
| **Autônomo** | `0.58` | `0.23` | `0.10` | `0.03` | `0.06` |
| **Consumidor frequente** | `0.55` | `0.28` | `0.07` | `0.07` | `0.03` |
| **Orçamento familiar** | `0.33` | `0.25` | `0.20` | `0.19` | `0.03` |
| **Serviços digitais** | `0.62` | `0.26` | `0.06` | `0.06` | `0.00` |

* **Overrides Estruturais (Conta Corrente v1.0):**
* `RENDA` / `TRANSFERENCIA`: `Pix` (`0.55`) ou `TED / Transferência` (`0.45`).
* `Habitação` / `Contas e serviços` / `Outros (Educação)`: `Boleto` (`0.45`), `Débito Automático` (`0.35`) ou `Pix` (`0.20`).
* `Assinaturas` (débito em conta v1.0): `Pix` (`0.70`) ou `Débito Automático` (`0.30`).
* `Outros (Impostos)`: `Pix` (`0.60`) ou `Boleto` (`0.40`).


* **Política Anti-Vazamento (De-biasing):** Nenhum estabelecimento ou padrão textual é exclusivo de um perfil. Todos os perfis compartilham o mesmo pool de descrições por `(categoria, subcategoria)`; a distinção comportamental ocorre exclusivamente por frequência, ticket médio, recorrência e distribuição temporal.



---

## 2. Especificação Quantitativa Revisada por Perfil

### 2.1. Estudante (4 usuários)

* **Saldo Inicial:** `R$ 150,00` a `R$ 800,00`
* **Restrição de Renda Mensal:** Sorteia-se uma `renda_mensal_alvo` por usuário em `[R$ 900,00, R$ 1.800,00]`. As fontes são geradas respeitando esse teto mensal total (evitando soma irreal de mesada máxima + bolsa máxima).
* **Entradas e Séries Recorrentes:**
* *Mesada / Auxílio* (`natureza: RENDA`, fixa, `inicio_mes`): `1–2/mês`, completa o orçamento até `renda_mensal_alvo` (`R$ 400,00 – R$ 1.100,00`).
* *Bolsa / Estágio* (`natureza: RENDA`, `prob_usuario: 0.60`, fixa, `dia_fixo`): `1/mês`, `R$ 600,00 – R$ 1.100,00` (quando ativo, reduz proporcionalmente a mesada).
* *Pix Recebido Avulso* (`natureza: RENDA`, variável): `1–3/mês`, $\mu = 65,00$, $\sigma = 25,00$ (`R$ 20,00 – R$ 130,00`), limitado ao teto mensal.
* *Assinaturas* (`Streaming`, `1–2` séries com `recurrence_id` próprio, valor fixo): $\mu = 17,90$, $\sigma = 5,00$ (`R$ 10,90 – R$ 34,90`).



| Categoria | Subcategorias | Qtd/Mês | $\mu$ (`R$`) | $\sigma$ (`R$`) | Faixa (`R$`) | Regra Temporal |
| --- | --- | --- | --- | --- | --- | --- |
| **Alimentação** | `Padaria/Lanche`, `Restaurante`, `Supermercado`, `Delivery` | `18–28` | 18,50 | 8,00 | 6,00 – 48,00 | `uniforme` |
| **Transporte** | `Transporte Público`, `Apps de Mobilidade` | `10–18` | 14,00 | 7,50 | 4,50 – 38,00 | `uniforme` |
| **Lazer** | `Bares/Eventos`, `Cinema`, `Jogos` | `4–8` | 45,00 | 22,00 | 15,00 – 115,00 | `fim_de_semana` |
| **Outros** | `Educação` (Papelaria/Livros/Cópias) | `1–3` | 28,00 | 18,00 | 5,00 – 85,00 | `uniforme` |
| **Vestuário** | `Roupas`, `Calçados` | `0–2` | 85,00 | 35,00 | 39,90 – 180,00 | `uniforme` |

---

### 2.2. Assalariado (5 usuários)

* **Saldo Inicial:** `R$ 800,00` a `R$ 3.500,00`
* **Renda Mensal Total:** Sorteada por usuário em `[R$ 3.200,00, R$ 6.500,00]` ($\mu = 4.400,00$, $\sigma = 750,00$).
* **Regra de Pagamento:** `65%` dos usuários recebem `100%` em parcela única (`dia_fixo` entre 1 e 5); `35%` recebem em **2 parcelas que somam exatamente o salário mensal**: `60%` como *Adiantamento* (dia 15 ou 20) e `40%` como *Salário complementar* (dia 5).


* **Movimentações Não-Despesa:**
* *Investimentos / Reserva* (`natureza: INVESTIMENTO`, `prob_usuario: 0.70`, `recurrence_id` próprio, `inicio_mes` dias 6–10): `1/mês`, $\mu = 400,00$, $\sigma = 150,00$ (`R$ 150,00 – R$ 900,00`).
* *Rendimento / Reembolso* (`natureza: RENDA`, `prob_mes: 0.25`): `1/mês`, $\mu = 220,00$, $\sigma = 90,00$ (`R$ 80,00 – R$ 450,00`).


* **Séries Recorrentes Individuais (`recurrence_id` próprio):**

| Categoria | Subcategoria | Prob. Ter Série | Valor Fixo? | $\mu$ (`R$`) | $\sigma$ (`R$`) | Faixa (`R$`) |
| --- | --- | --- | --- | --- | --- | --- |
| **Habitação** | `Aluguel` | `0.80` | Sim | 1.150,00 | 250,00 | 750,00 – 1.650,00 |
| **Habitação** | `Condomínio` | `0.50` | Sim | 320,00 | 90,00 | 180,00 – 550,00 |
| **Contas e serviços** | `Energia` | `1.00` | Não (varia/mês) | 175,00 | 35,00 | 110,00 – 260,00 |
| **Contas e serviços** | `Água` | `0.90` | Não (varia/mês) | 75,00 | 18,00 | 50,00 – 120,00 |
| **Contas e serviços** | `Internet` | `1.00` | Sim | 109,90 | 15,00 | 89,90 – 149,90 |
| **Assinaturas** | `Streaming`, `Software` (`2–3` séries) | `1.00` | Sim | 42,00 | 15,00 | 19,90 – 79,90 |

* **Despesas Variáveis Mensais:**

| Categoria | Subcategorias | Qtd/Mês | $\mu$ (`R$`) | $\sigma$ (`R$`) | Faixa (`R$`) | Regra Temporal |
| --- | --- | --- | --- | --- | --- | --- |
| **Alimentação** | `Supermercado`, `Restaurante`, `Delivery` | `12–18` | 68,00 | 75,00 | 18,00 – 390,00 | `uniforme` |
| **Transporte** | `Combustível`, `Apps de Mobilidade`, `Transporte Público` | `6–12` | 48,00 | 35,00 | 10,00 – 180,00 | `uniforme` |
| **Lazer** | `Cinema`, `Bares/Eventos`, `Viagens` | `3–6` | 85,00 | 40,00 | 30,00 – 210,00 | `fim_de_semana` |
| **Despesas médicas** | `Farmácia`, `Consultas` | `1–3` | 85,00 | 45,00 | 25,00 – 220,00 | `uniforme` |
| **Vestuário** | `Roupas`, `Calçados` | `1–2` | 145,00 | 65,00 | 50,00 – 350,00 | `uniforme` |

---

### 2.3. Autônomo (3 usuários)

* **Saldo Inicial:** `R$ 1.000,00` a `R$ 5.000,00`
* **Renda Mensal com Oscilação Intermensal:** Cada usuário possui uma `renda_base` em `[R$ 3.500,00, R$ 7.500,00]`, mas a cada mês $m$ aplica-se um choque de demanda $f_m \sim \text{Uniforme}(0.60, 1.45)$ (limitado a `[R$ 2.500,00, R$ 9.500,00]`), gerando meses fortes e meses fracos ao longo do semestre:
* *Pagamento de Cliente* (`natureza: RENDA`, `5–14/mês`, `uniforme`): $\mu = 420,00$, $\sigma = 310,00$ (`R$ 80,00 – R$ 2.200,00`).
* *Liquidação Maquininha / Plataforma* (`natureza: RENDA`, `2–6/mês`, `prob_mes: 0.85`): $\mu = 380,00$, $\sigma = 240,00$ (`R$ 90,00 – R$ 1.500,00`).


* **Séries Recorrentes Individuais (`recurrence_id` próprio):**
* *Habitação* (`Aluguel` fixo `R$ 800–1.500`; `Condomínio` fixo `R$ 200–450`).
* *Contas e serviços* (`Energia` variável `R$ 110–250`; `Água` variável `R$ 50–110`; `Internet` fixa `R$ 99,90–159,90`).
* *Outros — Impostos* (`DAS / Contador`, fixa no dia 20, `1–2` séries): $\mu = 145,00$, $\sigma = 95,00$ (`R$ 75,00 – R$ 480,00`).


* **Despesas Variáveis Mensais:**

| Categoria | Subcategorias | Qtd/Mês | $\mu$ (`R$`) | $\sigma$ (`R$`) | Faixa (`R$`) | Regra Temporal |
| --- | --- | --- | --- | --- | --- | --- |
| **Outros** | `Insumos profissionais` | `2–6` | 190,00 | 140,00 | 35,00 – 850,00 | `uniforme` |
| **Alimentação** | `Supermercado`, `Restaurante`, `Delivery` | `14–22` | 52,00 | 45,00 | 15,00 – 310,00 | `uniforme` |
| **Transporte** | `Combustível`, `Apps de Mobilidade` | `6–12` | 50,00 | 35,00 | 12,00 – 170,00 | `uniforme` |
| **Lazer** | `Bares/Eventos`, `Cinema` | `2–4` | 95,00 | 50,00 | 30,00 – 240,00 | `fim_de_semana` |
| **Despesas médicas** | `Farmácia`, `Consultas` | `1–2` | 95,00 | 55,00 | 25,00 – 260,00 | `uniforme` |

---

### 2.4. Consumidor Frequente (3 usuários)

* **Saldo Inicial:** `R$ 600,00` a `R$ 2.800,00`
* **Renda Mensal Combinada:** Sorteada por usuário em `[R$ 4.800,00, R$ 9.500,00]` ($\mu = 6.500,00$, $\sigma = 1.100,00$). Caso receba em 2 movimentações (*Salário* + *Pró-labore*, `prob: 0.30`), os valores são divididos em `70%` e `30%` da renda mensal total.
* **Cashback e Estornos (Tratamento Específico):**
* *Cashback* (`natureza: BENEFICIO`, `categoria: Cashback`, `1–3/mês`): $\mu = 45,00$, $\sigma = 25,00$ (`R$ 15,00 – R$ 120,00`).
* *Estorno* (`natureza: ESTORNO`, `prob_mes: 0.45`, `0–2/mês`): vinculado via `related_transaction_id` a uma compra de `Vestuário` ou `Outros (Compras online)` realizada nos 15 dias anteriores, copiando a mesma `categoria`, `subcategoria` e valor (integral ou parcial) para abater o gasto líquido.


* **Séries Recorrentes Individuais (`recurrence_id` próprio):**
* *Habitação* (`Aluguel` fixo `R$ 900–1.400`), *Contas e serviços* (`Energia` variável `R$ 110–230`, `Internet` fixa `R$ 99,90–149,90`) e *Assinaturas* (`3–5` séries fixas de `Streaming`, `Clubes`, `Software`, `R$ 19,90–89,90`).


* **Despesas Variáveis Mensais:**

| Categoria | Subcategorias | Qtd/Mês | $\mu$ (`R$`) | $\sigma$ (`R$`) | Faixa (`R$`) | Regra Temporal |
| --- | --- | --- | --- | --- | --- | --- |
| **Vestuário** | `Roupas`, `Calçados`, `Acessórios` | `3–7` | 220,00 | 130,00 | 59,90 – 750,00 | `fim_de_semana` |
| **Outros** | `Compras online` | `3–5` | 210,00 | 140,00 | 49,90 – 780,00 | `fim_de_semana` |
| **Alimentação** | `Delivery`, `Restaurante`, `Supermercado` | `18–28` | 68,00 | 38,00 | 24,00 – 240,00 | `fim_de_semana` |
| **Lazer** | `Bares/Eventos`, `Cinema`, `Viagens` | `6–10` | 140,00 | 85,00 | 40,00 – 450,00 | `fim_de_semana` |
| **Transporte** | `Apps de Mobilidade` | `8–15` | 32,00 | 16,00 | 12,00 – 95,00 | `fim_de_semana` |

---

### 2.5. Orçamento Familiar (3 usuários)

* **Saldo Inicial:** `R$ 2.000,00` a `R$ 8.000,00`
* **Renda Familiar Composta (`R$ 8.000,00 – R$ 15.500,00`):**
* *Renda Titular 1* (`natureza: RENDA`, fixa, `dia_fixo` 1–5): $\mu = 6.200,00$, $\sigma = 1.100,00$ (`R$ 4.500,00 – R$ 9.000,00`).
* *Renda Titular 2* (`natureza: RENDA`, fixa, `inicio_mes` 5–10): $\mu = 4.400,00$, $\sigma = 950,00$ (`R$ 3.000,00 – R$ 6.500,00`).
* *Reembolso Médico* (`natureza: RENDA`, variável, `prob_mes: 0.35`): $\mu = 320,00$, $\sigma = 140,00$ (`R$ 120,00 – R$ 650,00`).


* **Séries Recorrentes Individuais (`recurrence_id` próprio):**
* *Habitação*: `Aluguel` (`R$ 1.600–2.850`, fixo) e `Condomínio` (`R$ 450–950`, fixo).
* *Contas e serviços*: `Energia` (`R$ 220–480`, variável), `Água` (`R$ 95–210`, variável) e `Internet` (`R$ 129,90–199,90`, fixo).
* *Despesas médicas*: `Plano de saúde` (`R$ 480–980`, fixo).
* *Outros*: `Educação` (`Mensalidade escolar`, `1–2` séries fixas, $\mu = 650,00$, $\sigma = 340,00$, `R$ 280,00 – R$ 1.600,00`).


* **Despesas Variáveis Mensais:**

| Categoria | Subcategorias | Qtd/Mês | $\mu$ (`R$`) | $\sigma$ (`R$`) | Faixa (`R$`) | Regra Temporal |
| --- | --- | --- | --- | --- | --- | --- |
| **Alimentação** | `Supermercado`, `Restaurante`, `Padaria/Lanche` | `10–16` | 235,00 | 175,00 | 45,00 – 880,00 | `fim_de_semana` |
| **Despesas médicas** | `Farmácia`, `Consultas`, `Exames` | `2–5` | 180,00 | 120,00 | 40,00 – 650,00 | `uniforme` |
| **Transporte** | `Combustível`, `Pedágio/Estacionamento` | `5–9` | 150,00 | 75,00 | 25,00 – 380,00 | `uniforme` |
| **Lazer** | `Viagens`, `Cinema`, `Bares/Eventos` | `1–2` | 190,00 | 95,00 | 60,00 – 460,00 | `fim_de_semana` |
| **Vestuário** | `Roupas`, `Calçados` | `1–2` | 180,00 | 85,00 | 60,00 – 420,00 | `fim_de_semana` |

---

### 2.6. Serviços Digitais (2 usuários)

* **Saldo Inicial:** `R$ 500,00` a `R$ 2.200,00`
* **Renda Mensal:** *Salário / Renda Regular* (`natureza: RENDA`, fixa, `dia_fixo` 1–5): $\mu = 3.500,00$, $\sigma = 650,00$ (`R$ 2.300,00 – R$ 5.000,00`).
* **Gestão de Assinaturas Ativas (`recurrence_id` individual):**
* Sorteia-se `N_assinaturas_ativas` uma única vez por usuário (`random.randint(8, 14)`).
* Cada assinatura ativa recebe um `recurrence_id` único (`REC_USRXX_ASSIN_01` a `14`), um dia fixo de cobrança (`1–28`), uma subcategoria (`Streaming`, `Software`, `Jogos/Clubes`, `Nuvem/IA`) e um valor mensal fixo ($\mu = 42,00$, $\sigma = 24,00$, `R$ 9,90 – R$ 119,90`), repetindo-se rigorosamente nos 6 meses.


* **Outras Séries Recorrentes:** *Habitação* (`Aluguel` fixo `R$ 750–1.250`) e *Contas e serviços* (`Internet` fixa `R$ 119,90–199,90`, `Energia` variável `R$ 95–210`).
* **Despesas Variáveis Mensais:**

| Categoria | Subcategorias | Qtd/Mês | $\mu$ (`R$`) | $\sigma$ (`R$`) | Faixa (`R$`) | Regra Temporal |
| --- | --- | --- | --- | --- | --- | --- |
| **Alimentação** | `Delivery`, `Supermercado`, `Restaurante` | `12–18` | 48,00 | 25,00 | 16,00 – 145,00 | `fim_de_semana` |
| **Lazer** | `Jogos`, `Cinema` | `1–3` | 115,00 | 75,00 | 24,90 – 350,00 | `uniforme` |
| **Outros** | `Compras online` | `1–2` | 145,00 | 90,00 | 35,00 – 420,00 | `uniforme` |
| **Transporte** | `Apps de Mobilidade` | `4–8` | 26,00 | 12,00 | 10,00 – 65,00 | `uniforme` |
