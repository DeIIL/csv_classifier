# CSV Classifier — Gerador de Dataset Sintético

Gerador reproduzível de movimentações financeiras fictícias, seguindo a especificação `orientacao_dataset.md` (v1.0) e o formato de extrato de conta corrente inspirado no CSV do Nubank.

> **Aviso:** todos os usuários, nomes, estabelecimentos, identificadores, valores e dados bancários gerados são sintéticos. Os textos imitam formatos de extrato para fins acadêmicos; não são uma cópia oficial dos padrões internos do Nubank.

## 1. O que é gerado

Ao executar o gerador, a pasta `datasets/` conterá:

```text
datasets/
├── training/
│   └── transactions_labeled.csv   # versionado: usado pelo treinamento
├── reference/
│   ├── categories.csv             # versionado
│   └── users.csv                  # recriado, ignorado pelo git
├── transactions.csv               # recriado, ignorado pelo git
├── synthetic_statements/          # recriado, ignorado pelo git
└── test/nubank_extrato_demo.csv   # recriado, ignorado pelo git
```

Somente `training/transactions_labeled.csv` e `reference/categories.csv` são versionados; os demais arquivos são recriados a cada execução de `generate_dataset.py` (e usados pelas suas validações), mas não são necessários para treinar nem para classificar extratos.

### `transactions.csv`

Histórico completo e rotulado. Cada linha contém `transaction_id`, `user_id`, `perfil`, `data`, `hora`, `direcao`, `natureza`, `categoria`, `subcategoria`, `meio_pagamento`, `recurrence_id`, `related_transaction_id`, `descricao`, `valor`, `saldo_pos_transacao` e `estabelecimento` (nome canônico do estabelecimento nas despesas).

O campo `valor` é sempre positivo. O sentido financeiro é representado por `direcao` (`ENTRADA` ou `SAIDA`).

### `training/transactions_labeled.csv`

Amostras supervisionadas do primeiro classificador, com colunas `transaction_id;descricao;categoria;subcategoria;estabelecimento;user_id;origem`. Contém as despesas simuladas (`origem=simulacao`) e linhas extras de amostragem com estabelecimentos novos (`origem=amostragem`, `user_id=AMOSTRA`, ids `AMS_…`). São 9.234 linhas (5.154 de simulação e 4.080 de amostragem) com 3.991 estabelecimentos canônicos distintos; as descrições usam apenas formatos reais do Nubank (Compra no débito, Pagamento de boleto efetuado, Transferência enviada pelo Pix, Débito automático). `estabelecimento` é o nome canônico do comerciante e deve ser usado para agrupar as dobras da validação cruzada. Para treinar o classificador, utilize `descricao` como entrada e `categoria` como rótulo. Não use `user_id` como atributo preditivo; ele existe apenas para rastreabilidade e futuras estratégias de separação por usuário.

### `synthetic_statements/*.csv`

Vinte extratos individuais sem categoria, com quatro colunas no estilo do arquivo de exemplo:

- `Data`: `DD/MM/AAAA`;
- `Valor`: valor assinado e formatado em padrão brasileiro (`-123,45` para saída e `123,45` para entrada);
- `Identificador`: identificador da transação;
- `Descrição`: texto sintético da movimentação.

Esses arquivos simulam a entrada que o usuário importaria na aplicação. A classificação não está incluída no extrato.

## 2. Regras importantes

- Período: 1º de junho a 30 de novembro de 2026.
- 20 usuários: 5 assalariados, 4 estudantes, 3 autônomos, 3 consumidores frequentes, 3 famílias e 2 usuários de serviços digitais.
- Reprodutibilidade padrão: seed `42`, configurável pela linha de comando.
- Valores amostrados com distribuição normal truncada (`scipy.stats.truncnorm`).
- Nove categorias oficiais de despesas, com subcategorias.
- Cinco meios de movimentação de conta corrente: Pix, Cartão de Débito, Boleto, Débito Automático e TED / Transferência.
- Não são geradas compras individuais no cartão de crédito na versão 1.0, para evitar duplicidade com o pagamento da fatura.
- Transferências entre usuários são registradas em pares e relacionadas por `related_transaction_id`.
- Estornos são entradas vinculadas à despesa original e conservam a categoria/subcategoria da compra.
- Cashback é registrado como `BENEFICIO`, investimento como `INVESTIMENTO`; nenhum dos dois é incluído no CSV de treinamento do classificador de despesas.
- A descrição de estabelecimentos é compartilhada entre perfis para reduzir vazamento de informação do perfil.
- As descrições seguem apenas formatos reais de extrato do Nubank; transferências a pessoas físicas (CPF mascarado ou sufixo `(Transferência enviada)`) são tratadas por regra, não pelo modelo (ver seção 8).

**Anomalias controladas:** a especificação v1.0 fornecida não define quais cenários ou quantos usuários devem receber anomalias artificiais. Por isso, o gerador não injeta anomalias propositalmente nesta versão. Os históricos podem ser usados como linha de base; cenários controlados de anomalia devem ser adicionados em uma extensão posterior, com parâmetros documentados.

## 3. Instalação

Requer Python 3.10 ou superior.

```bash
python -m venv .venv
```

Ative o ambiente virtual:

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

## 4. Executar

Na raiz do projeto:

```bash
python generate_dataset.py
```

Para escolher outra seed ou pasta de saída:

```bash
python generate_dataset.py --seed 42 --output datasets
```

O script gera os arquivos e executa validações automáticas. Se encontrar inconsistências estruturais, encerra com código de erro e descreve o problema.

## 5. Validações realizadas

O gerador valida:

- quantidade e distribuição dos 20 usuários;
- identificadores únicos;
- valores positivos e datas dentro do período;
- domínios de direção, natureza, categoria e meio de pagamento;
- referências de estornos e transferências;
- correspondência entre saldo inicial, movimentações e saldo após cada transação;
- integridade dos identificadores de recorrência;
- existência de vinte extratos no formato de quatro colunas;
- correspondência de quantidade de linhas entre o histórico e os extratos individuais.

## 6. Limitações conhecidas da PoC

1. Os dados são artificiais e não representam uma amostra estatística de clientes reais.
2. As descrições sintéticas imitam padrões textuais, mas podem não corresponder exatamente a todas as variações oficiais de exportação do banco.
3. Uma descrição genérica, como `Débito em conta`, não contém informação suficiente para inferir uma categoria de consumo. A aplicação real deverá solicitar confirmação quando não houver evidência textual suficiente.
4. O extrato de conta corrente não contém necessariamente as compras detalhadas do cartão de crédito. O pagamento de fatura não deve ser tratado como uma nova despesa se as compras já tiverem sido importadas de uma fatura.
5. A coluna `saldo_pos_transacao` é calculada a partir do saldo inicial e do fluxo de movimentações. Como o gerador não simula cheque especial ou recusa de pagamentos, alguns usuários podem apresentar saldo negativo; isso representa déficit acumulado na simulação, não uma modelagem completa de crédito/limite bancário.
6. A base é adequada para desenvolver o fluxo da PoC e testar os algoritmos; não comprova, por si só, generalização para extratos reais de diferentes pessoas.
7. A versão 1.0 não gera compras individuais no cartão de crédito nem parcelamentos, conforme a especificação de extrato de conta corrente. Esses dados exigiriam um arquivo de fatura separado.
8. **Viés de vocabulário: "comércio" → Outros.** No vocabulário de estabelecimentos (`merchant_vocab.py`), termos de razão social como `COMERCIO` aparecem só nas listas de Outros (insumos profissionais e compras online): todas as 17 descrições de treino com "comercio" são de Outros. O modelo aprendeu essa associação espúria, e em extratos reais estabelecimentos de outras categorias cujo nome traz "comercio" (ex.: lanchonete ou loja de variedades) foram classificados como Outros com confiança alta, sem ir para revisão. Correção sugerida (não aplicada): distribuir sufixos de razão social (`COMERCIO`, `LTDA`, `EIRELI`, `ME`, `S.A.`) entre todas as categorias no gerador, ou neutralizá-los na normalização da entrada do modelo. A correção só pode ser validada em extratos que não tenham sido usados para encontrar o problema.

## 7. Estrutura do código

```text
src/
├── dataset_generator/              # Gerador de dataset sintético (v1.0)
│   ├── config.py                  # perfis, categorias, frequências e parâmetros
│   ├── descriptions.py            # templates e pools compartilhados de descrições
│   ├── generator.py               # geração dos usuários e transações
│   └── validation.py              # verificações de consistência
└── csv_classifier/              # Pipeline de classificação financeira (v1.2)
    ├── constants.py               # enums de natureza, tratamento, status e constantes
    ├── statement_importer.py      # importação flexível de extratos CSV Nubank
    ├── transaction_parser.py      # parsing de datas/valores e normalização inicial
    ├── description_normalizer.py  # limpeza de metadados bancários e extração de estabelecimentos
    ├── nature_rules.py            # Etapa 1: identificação determinística de natureza contábil
    ├── merchant_dictionary.py     # dicionário auxiliar de estabelecimentos e aliases
    ├── person_transfer.py         # regra determinística "Transferências para pessoas" (Pix/TED a pessoa física)
    ├── expense_classifier.py      # Etapa 2: dicionário → regra de pessoas → modelo ML
    ├── classification_validator.py# auditoria e validação estrutural do resultado
    ├── balance_calculator.py      # cálculo de saldo em conta e indicadores financeiros
    └── export_results.py          # exportação de extratos enriquecidos e resumos

datasets/
├── reference/
│   ├── categories.csv             # 9 categorias oficiais e subcategorias
│   └── merchant_aliases.csv       # catálogo referencial de aliases de estabelecimentos
└── training/
    └── transactions_labeled.csv  # 9.234 linhas rotuladas para treinamento

artifacts/classifier/
├── financial_transaction_classifier.joblib  # modelo usado pelo pipeline
└── metrics.txt                              # métricas do último treinamento

classify_statement.py   # pipeline principal: classifica um extrato
train_classifier.py     # treina o modelo a partir de datasets/training/
generate_dataset.py     # regenera o dataset sintético
evaluate_real.py        # avalia o modelo em extratos reais (arquivos locais, ignorados)
```

## 8. Treinamento e Classificação de Extratos (v1.2)

### Treinar o classificador supervisionado
```bash
python train_classifier.py
```
Gera os artefatos em `artifacts/classifier/`: pipeline com etapa de normalização (`model_text`: `normalize_description` sem o banco recebedor em Pix/TED), `FeatureUnion` de TF-IDF (palavras 1–2-gramas e caracteres `char_wb` 3–5-gramas, `min_df=1`) e `LogisticRegression` (`class_weight=balanced`, `C=8`, escolhido na grade 0,5–8).

### Processar e classificar um extrato bancário
Aplica o pipeline completo de duas etapas (regras de natureza + classificador de despesas + cálculo de saldo e indicadores orçamentários):

```bash
python classify_statement.py --input tests/extrato_out_2026.csv --output-dir output/outubro_2026
```

O comando gera automaticamente:
1. `extrato_enriquecido.csv`: Extrato com todas as movimentações enriquecidas com natureza, tratamento financeiro, categoria prevista, confiança, status e saldo pós-transação.
2. `registros_para_revisao.csv`: Apenas os lançamentos que requerem revisão ou confirmação do usuário (ex.: `Débito em conta`, baixa confiança ou inconsistências de sinal).
3. `resumo_financeiro.txt`: Balanço orçamentário consolidado (rendas, despesas brutas/líquidas, aplicações, resgates, faturas e fluxo líquido).

### Ordem da Etapa 2

1. dicionário de estabelecimentos;
2. regra `Transferências para pessoas` (Pix/TED enviados a pessoa física: CPF mascarado ou sufixo `(Transferência enviada)`, sem CNPJ, sem marcador empresarial no nome; nunca para `Compra no débito`);
3. modelo de ML, com limiar de confiança `LIMIAR_CONFIANCA_PADRAO = 0.30` (margem 0.10).

### Métricas

Validação cruzada de 5 dobras(folds) com `StratifiedGroupKFold` agrupada por `estabelecimento` (nenhum estabelecimento aparece em treino e teste ao mesmo tempo):

| Métrica | Resultado |
|---|---|
| Macro-F1 | 0,8723 ± 0,0114 |
| Acurácia | 0,8784 ± 0,0153 |
| Classe mais fraca | Outros (F1 ≈ 0,82); Assinaturas subiu de 0,72 para 0,84 |
| Cobertura no limiar 0.30 | 92,5% das linhas classificadas automaticamente |
| Precisão no limiar 0.30 | 91,5% (previsões fora da dobra) |

A meta de macro-F1 0,85 **foi atingida**. Antes das duas mudanças (remover o banco recebedor da entrada do modelo e `min_df=1`), o resultado era 0,8427 ± 0,0227, com Assinaturas em 0,72: o nome do banco do favorecido e o prefixo do Pix puxavam comerciantes desconhecidos para Assinaturas. As mudanças foram escolhidas em validação cruzada aninhada (seleção só nos dados internos de cada dobra), que estimou 0,869 ± 0,024 contra 0,843 ± 0,025 do modelo anterior; numa validação repetida 3×5, o ganho foi de +0,023 (IC 95% +0,015 a +0,030), positivo em 14 de 15 dobras. Para referência, a divisão anterior por estabelecimento dava macro-F1 0,69, e o 0,97 reportado antes era inflado por memorização de estabelecimentos repetidos.

**Aviso:** a validação cruzada sintética não equivale ao desempenho em extratos reais.

### Verificação com extratos reais (holdout)

```bash
python evaluate_real.py
```
Avalia todos os extratos reais `tests/extrato_*.csv` (ignorados pelo git), com o dicionário desabilitado. Os rótulos ficam em `datasets/real_holdout/labels.csv` (também ignorado), uma linha por contraparte: `chave;categoria;subcategoria`, onde `chave` é um trecho da descrição (sem distinção de acento/caixa) e a categoria é uma das nove, `Transferências para pessoas` ou `DESCONHECIDO` (sem evidência para saber o tipo do gasto). Para incluir um extrato novo, copie o CSV do Nubank para `tests/` e rode o script: as contrapartes sem rótulo são acrescentadas ao fim de `labels.csv` com a categoria em branco; preencha e rode de novo. O relatório separa os extratos `originais` (out e ago/2026, cujas contrapartes eram conhecidas ao escrever o vocabulário do gerador) dos `novos`, que são a medida menos otimista. `datasets/real_holdout/labeled.csv` é gerado pelo script; não o edite à mão.

Resultado com os rótulos revisados em 01/12/2026 (4 extratos; dicionário desligado):

| Grupo | Linhas no ML | Automáticas | Precisão por linha | Precisão por estabelecimento | Revisão | `DESCONHECIDO` → revisão | Regra de pessoas |
|---|---|---|---|---|---|---|---|
| Originais (out, ago) | 29 | 26 | 84,6% (22/26) | 78,6% (11/14) | 10,3% | 2/3 | 6/6 |
| Novos (jul, nov) | 46 | 37 | 78,4% (29/37) | 71,4% (20/28) | 19,6% | 6/9 | 9/9 |
| Total | 75 | 63 | 81,0% (51/63) | 72,2% (26/36) | 16,0% | 8/12 | 15/15 |

Os extratos novos são a medida menos otimista. Nos novos, 5 dos 8 erros automáticos foram previsões "Outros" com confiança alta (viés "comércio" → Outros e ambiguidades da taxonomia, ver limitação 8) e 3 foram linhas `DESCONHECIDO` classificadas em vez de irem para revisão. Na revisão dos rótulos, compras no débito em estabelecimentos com nome de pessoa receberam a categoria da compra ou `DESCONHECIDO`: `Transferências para pessoas` vale só para Pix/TED a pessoa física. Com o dicionário ativado os números não são significativos, pois ele foi semeado com os extratos originais. O holdout é pequeno: serve como verificação de sanidade, não como benchmark.

### Executar a suíte de testes
```bash
python -m unittest discover -s tests -p "test_*.py"
```

