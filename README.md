# CSV Classifier e Gerador de Dataset Sintético

> Todos os usuários, nomes, estabelecimentos, identificadores, valores e dados bancários gerados são sintéticos. Os textos imitam formatos de extrato para fins acadêmicos; não são uma cópia oficial dos padrões internos do Nubank.

## Estrutura do código

```text
src/
├── dataset_generator/               # Gerador de dataset sintético (v1.0)
│   ├── config.py                    # perfis, categorias, frequências e parâmetros
│   ├── descriptions.py              # templates e pools compartilhados de descrições
│   ├── merchant_vocab.py            # vocabulário para compor nomes sintéticos de estabelecimentos
│   ├── generator.py                 # geração dos usuários, transações e exportação
│   └── validation.py                # verificações de consistência
└── csv_classifier/                  # Pipeline de classificação financeira (v1.2)
    ├── constants.py                 # enums de natureza, tratamento, status e constantes
    ├── statement_importer.py        # importação flexível de extratos CSV Nubank
    ├── transaction_parser.py        # parsing de datas/valores e normalização inicial
    ├── description_normalizer.py    # limpeza de metadados bancários e extração de estabelecimentos
    ├── nature_rules.py              # Etapa 1: identificação determinística de natureza contábil
    ├── merchant_dictionary.py       # dicionário auxiliar de estabelecimentos e aliases
    ├── person_transfer.py           # regra determinística "Transferências para pessoas" (Pix/TED a pessoa física)
    ├── expense_classifier.py        # Etapa 2: dicionário → regra de pessoas → modelo ML
    ├── classification_validator.py  # auditoria e validação estrutural do resultado
    ├── balance_calculator.py        # cálculo de saldo em conta e indicadores financeiros
    └── export_results.py            # exportação de extratos enriquecidos e resumos

datasets/
├── reference/
│   ├── categories.csv               # 9 categorias oficiais e subcategorias
│   ├── merchant_aliases.csv         # catálogo referencial de aliases de estabelecimentos
│   └── users.csv                    # (gerado, não versionado) usuários sintéticos
├── training/
│   └── transactions_labeled.csv     # 9.234 linhas rotuladas para treinamento
├── transactions.csv                 # (gerado, não versionado) histórico completo rotulado
├── synthetic_statements/            # (gerado, não versionado) 20 extratos sem categoria
├── test/nubank_extrato_demo.csv     # (gerado, não versionado) cópia de um extrato para demonstração
└── real_holdout/                    # (local, não versionado) rótulos dos extratos reais

artifacts/
├── classifier/
│   ├── financial_transaction_classifier.joblib  # modelo usado pelo pipeline
│   ├── metrics.txt                              # métricas do último treinamento
│   └── *.csv                                    # (gerados, não versionados) folds, predições OOF, matriz de confusão e tabela de limiares
└── real_holdout_report.txt                      # (gerado, não versionado) relatório do evaluate_real.py

tests/                  # testes unitários e de integração (unittest)

classify_statement.py   # pipeline principal: classifica um extrato
train_classifier.py     # treina o modelo a partir de datasets/training/
generate_dataset.py     # regenera o dataset sintético
evaluate_real.py        # avalia o modelo em extratos reais (arquivos locais, ignorados)
export_android.py       # exporta o modelo (JSON) e dados golden sintéticos para o app Android

arquitetura_classificacao_financeira_v1_1.md  # especificação da arquitetura de classificação
orientacao_dataset.md                         # especificação do dataset sintético
requirements.txt
```

## 1. Arquivos de dados

Apenas `datasets/reference/categories.csv`, `datasets/reference/merchant_aliases.csv` e `datasets/training/transactions_labeled.csv` são versionados. Os demais arquivos abaixo são gerados por `python generate_dataset.py` e ignorados pelo git.

### `datasets/transactions.csv` (gerado)

Histórico completo e rotulado. Cada linha contém `transaction_id`, `user_id`, `perfil`, `data`, `hora`, `direcao`, `natureza`, `categoria`, `subcategoria`, `meio_pagamento`, `recurrence_id`, `related_transaction_id`, `descricao`, `valor`, `saldo_pos_transacao` e `estabelecimento` (nome canônico do estabelecimento nas despesas).

O campo `valor` é sempre positivo. O sentido financeiro é representado por `direcao` (`ENTRADA` ou `SAIDA`).

### `datasets/training/transactions_labeled.csv` (versionado)

Amostras supervisionadas do classificador de despesas, com colunas `transaction_id;descricao;categoria;subcategoria;estabelecimento;user_id;origem`. Contém as despesas simuladas (`origem=simulacao`) e linhas extras de amostragem com estabelecimentos novos (`origem=amostragem`, `user_id=AMOSTRA`, ids `AMS_…`). São 9.234 linhas (5.154 de simulação e 4.080 de amostragem) com 3.991 estabelecimentos canônicos distintos; as descrições usam apenas formatos reais do Nubank (Compra no débito, Pagamento de boleto efetuado, Transferência enviada pelo Pix, Débito automático). `estabelecimento` é o nome canônico do comerciante e deve ser usado para agrupar as dobras da validação cruzada. Para treinar o classificador, utilize `descricao` como entrada e `categoria` como rótulo. Não use `user_id` como atributo preditivo; ele existe apenas para rastreabilidade e futuras estratégias de separação por usuário.

### `datasets/synthetic_statements/nubank_usr_XX.csv` (gerado)

Vinte extratos individuais sem categoria, com quatro colunas no formato do extrato de conta corrente do Nubank:

- `Data`: `DD/MM/AAAA`;
- `Valor`: valor formatado em padrão brasileiro (`-123,45` para saída e `123,45` para entrada);
- `Identificador`: identificador da transação;
- `Descrição`: texto sintético da movimentação.

Esses arquivos simulam a entrada que o usuário importaria na aplicação. A classificação não está incluída no extrato. O primeiro deles também é copiado para `datasets/test/nubank_extrato_demo.csv`.

## 2. Regras para a geração dos dados sintéticos

- Período: 1º de junho a 30 de novembro de 2026.
- 20 usuários: 5 assalariados, 4 estudantes, 3 autônomos, 3 consumidores frequentes, 3 famílias e 2 usuários de serviços digitais.
- Reprodutibilidade padrão: seed `42`, configurável pela linha de comando.
- Valores amostrados com distribuição normal truncada (`scipy.stats.truncnorm`).
- Nove categorias oficiais de despesas, com subcategorias.
- Cinco meios de movimentação de conta corrente: Pix, Cartão de Débito, Boleto, Débito Automático e TED / Transferência.
- Não são geradas compras individuais no cartão de crédito, para evitar duplicidade com o pagamento da fatura.
- Transferências entre usuários são registradas em pares e relacionadas por `related_transaction_id`.
- Estornos são entradas vinculadas à despesa original e conservam a categoria/subcategoria da compra.
- Cashback é registrado como `BENEFICIO`, investimento como `INVESTIMENTO`; nenhum dos dois é incluído no CSV de treinamento do classificador de despesas.
- A descrição de estabelecimentos é compartilhada entre perfis para reduzir vazamento de informação do perfil.
- As descrições seguem apenas formatos reais de extrato do Nubank; transferências a pessoas físicas (CPF mascarado ou sufixo `(Transferência enviada)`) são tratadas por regra, não pelo modelo (ver seção 6, “Ordem da Etapa 2”).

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

## 6. Treinamento e Classificação de Extratos (v1.2)

### Treinar o classificador supervisionado
```bash
python train_classifier.py
```
Gera os artefatos em `artifacts/classifier/`: pipeline com etapa de normalização (`model_text`: `normalize_description` sem o banco recebedor em Pix/TED), `FeatureUnion` de TF-IDF (palavras `ngram_range(1–2)` 1-2-gramas e caracteres `char_wb` `ngram_range(3–5)` 3-5-gramas, `min_df=1`) e `LogisticRegression` (`class_weight=balanced`, `C=8`, escolhido na grade 0,5–8). Também grava `metrics.txt` e, para análise, os CSVs de folds, predições out-of-fold, matriz de confusão e tabela de limiares (não versionados).

### Processar e classificar um extrato bancário
Aplica o pipeline completo de duas etapas (regras de natureza + classificador de despesas + cálculo de saldo e indicadores orçamentários):

```bash
python classify_statement.py --input datasets/test/nubank_extrato_demo.csv --output-dir output/demo
```

O arquivo de demonstração é criado por `python generate_dataset.py`. Opções adicionais: `--model`, `--merchants`, `--initial-balance` (saldo inicial, padrão 0), `--confidence` e `--margin` (limiares de confiança e margem).

O comando gera automaticamente:
1. `extrato_enriquecido.csv`: Extrato com todas as movimentações enriquecidas com natureza, tratamento financeiro, categoria prevista, confiança, status e saldo pós-transação.
2. `registros_para_revisao.csv`: Apenas os lançamentos que requerem revisão ou confirmação do usuário (ex.: `Débito em conta`, baixa confiança ou inconsistências de sinal).
3. `resumo_financeiro.txt`: Balanço orçamentário consolidado (rendas, despesas brutas/líquidas, aplicações, resgates, faturas e fluxo líquido).

### Ordem da Etapa 2

1. dicionário de estabelecimentos;
2. regra `Transferências para pessoas` (Pix/TED enviados a pessoa física: CPF mascarado ou sufixo `(Transferência enviada)`, sem CNPJ, sem marcador empresarial no nome, nunca para `Compra no débito`);
3. modelo de ML, com limiar de confiança `LIMIAR_CONFIANCA_PADRAO = 0.30` (margem 0.10).

### Métricas

Validação cruzada de 5 folds com `StratifiedGroupKFold` agrupada por `estabelecimento` (nenhum estabelecimento aparece em treino e teste ao mesmo tempo):

| Métrica | Resultado |
|---|---|
| Macro-F1 | 0,8723 ± 0,0114 |
| Acurácia | 0,8784 ± 0,0153 |
| Classe mais fraca | Outros (F1 ≈ 0,82); Assinaturas subiu de 0,72 para 0,84 |
| Cobertura no limiar 0.30 | 92,5% das linhas classificadas automaticamente |
| Precisão no limiar 0.30 | 91,5% (previsões fora do fold) |

Antes das duas mudanças (remover o banco recebedor da entrada do modelo e `min_df=1`), o resultado era 0,8427 ± 0,0227, com Assinaturas em 0,72: o nome do banco do favorecido e o prefixo do Pix puxavam comerciantes desconhecidos para Assinaturas. As mudanças foram escolhidas em validação cruzada aninhada (seleção só nos dados internos de cada fold), que estimou 0,869 ± 0,024 contra 0,843 ± 0,025 do modelo anterior. Em uma validação repetida 3×5, o ganho foi de +0,023 (IC 95% +0,015 a +0,030), positivo em 14 de 15 folds. Para referência, a divisão anterior por estabelecimento dava macro-F1 0,69, e o 0,97 reportado antes era inflado por memorização de estabelecimentos repetidos.

### Verificação com extratos reais (holdout)

```bash
python evaluate_real.py
```
Avalia dois extratos reais com o dicionário desabilitado. Requer arquivos locais ignorados pelo git (`tests/extrato_out_2026.csv`, `tests/extrato_ago_2026.csv` e `datasets/real_holdout/labels.csv`) e grava `datasets/real_holdout/labeled.csv` e `artifacts/real_holdout_report.txt`; sem eles, o script não pode ser executado. Resultado da execução registrada: 29 linhas chegaram ao ML; 26 foram classificadas automaticamente, com 88,5% de precisão por linha e 85,7% (12/14) por estabelecimento; 3 foram para revisão, incluindo as duas sem nenhuma evidência textual. A regra de pessoas acertou 6/6, sem vazamento para o ML. Com o dicionário ativado os números não são significativos, pois ele foi semeado com esses mesmos arquivos. O vocabulário de estabelecimentos do gerador foi escrito já conhecendo as contrapartes do holdout (apenas termos genéricos), portanto o resultado do holdout é otimista. O holdout é minúsculo: serve como verificação de sanidade, não como benchmark.

### Executar a suíte de testes
```bash
python -m unittest discover -s tests -p "test_*.py"
```

## 7. Exportação para o app Android

```bash
python export_android.py \
    --out-model ../MotApp/app/src/main/assets/ia/extrato/modelo_extrato.json \
    --out-test-dir ../MotApp/app/src/test/resources/ia/extrato
```

Converte o modelo treinado em JSON e gera, a partir de dados exclusivamente sintéticos, os arquivos de teste para o mobile app: `golden_extrato.json`, extratos de exemplo e `extrato_esperado.json`.

