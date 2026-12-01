# CSV Classifier — Arquitetura de classificação de movimentações financeiras

**Versão:** 1.1  
**Escopo:** extratos CSV no formato de conta corrente do Nubank  
**Objetivo:** identificar a natureza de cada movimentação, encaminhar despesas para classificação por categoria e manter os valores financeiros disponíveis para as análises posteriores.

---

## 1. Objetivo da arquitetura

A aplicação deve interpretar as movimentações de um extrato bancário sem obrigar todas elas a pertencerem a uma das nove categorias de despesas.

O processamento será dividido em duas etapas principais:

1. **Identificação da natureza da movimentação:** utiliza a descrição e o sinal do valor para reconhecer o tipo de operação e decidir seu destino.
2. **Classificação das despesas:** utiliza TF-IDF + Regressão Logística para atribuir uma das nove categorias às movimentações identificadas como despesas de consumo.

A identificação da natureza será inicialmente baseada em regras e padrões conhecidos do extrato Nubank. O classificador supervisionado será aplicado somente às movimentações encaminhadas para a segunda etapa.

## 2. Formato de entrada

A primeira versão aceitará CSVs de extratos de conta corrente no formato de referência do Nubank, com estas colunas:

| Coluna | Descrição |
|---|---|
| `Data` | Data da movimentação, normalmente em `DD/MM/AAAA`. |
| `Valor` | Valor da movimentação, com sinal: positivo para entrada e negativo para saída. |
| `Identificador` | Identificador único da movimentação. |
| `Descrição` | Texto descritivo fornecido pelo banco. |

O importador deve preservar a descrição original e o valor original. A aplicação poderá criar campos normalizados para processamento, sem sobrescrever os dados de origem.

### 2.1. Normalização inicial

Para cada registro:

- converter a data para um tipo de data consistente;
- converter o valor para número decimal;
- preservar o valor assinado em `valor_original`;
- calcular `valor_absoluto = abs(valor_original)`;
- determinar `direcao` pelo sinal: `ENTRADA` se o valor for positivo e `SAIDA` se for negativo;
- preservar `Identificador` e `Descrição` originais;
- criar uma versão normalizada da descrição para busca de padrões e classificação.

Valor igual a zero, valor inválido ou data inválida deve gerar um registro com erro de validação ou revisão, sem ser enviado automaticamente ao classificador.

## 3. Etapa 1 — Identificação da natureza da movimentação

### 3.1. Responsabilidade

Identificar o tipo de movimentação a partir de:

- palavras-chave e padrões presentes na descrição;
- sinal do valor;
- informações adicionais presentes no texto, como nome de estabelecimento ou instituição;
- quando disponível, histórico de correções e identificações confirmadas pelo usuário.

A primeira versão utilizará regras determinísticas, como expressões regulares, palavras-chave e padrões específicos do extrato Nubank. Não é necessário treinar um segundo modelo de Machine Learning nesta etapa.

### 3.2. Naturezas e direcionamentos

| Natureza identificada | Exemplo de descrição | Direção esperada | Tratamento / destino |
|---|---|---|---|
| `DESPESA` | `Compra no débito - ...` | Saída | Encaminhar à Etapa 2. |
| `PAGAMENTO_BOLETO` | `Pagamento de boleto efetuado - ...` | Saída | Tratar como despesa e encaminhar à Etapa 2, quando houver informação suficiente sobre o favorecido. |
| `TRANSFERENCIA_SAIDA` | `Transferência enviada pelo Pix - ...` | Saída | Pela regra simplificada da PoC, tratar como despesa e encaminhar à Etapa 2. Na Etapa 2, envios a pessoa física recebem a categoria `Transferências para pessoas` (v1.2, ver 4.4). |
| `TRANSFERENCIA_ENTRADA` | `Transferência recebida pelo Pix - ...` | Entrada | Pela regra simplificada da PoC, tratar como entrada financeira e acumular para as análises. |
| `RENDA` | `Salário`, `recebimento`, `crédito recebido` ou padrão conhecido | Entrada | Acumular como entrada financeira. |
| `INVESTIMENTO_APLICACAO` | `Aplicação RDB` | Saída | Registrar como aplicação; afeta o saldo da conta, mas não é despesa de consumo. |
| `INVESTIMENTO_RESGATE` | `Resgate RDB` | Entrada | Registrar como resgate; afeta o saldo da conta, mas não é renda de trabalho ou consumo. |
| `PAGAMENTO_FATURA` | `Pagamento de fatura` | Saída | Registrar como liquidação financeira; não classificar como compra de consumo para evitar duplicidade quando as compras do cartão não estão no arquivo. |
| `ESTORNO` | `Estorno - ...` ou padrão equivalente | Normalmente entrada | Relacionar à transação original, quando possível, e reduzir o gasto líquido da categoria original. |
| `BENEFICIO` | `Cashback - ...` | Entrada | Registrar separadamente de salário/renda recorrente. |
| `NAO_IDENTIFICADA` | `Débito em conta` ou descrição sem padrão reconhecido | Qualquer | Solicitar confirmação do usuário. |

**Importante:** a direção esperada é uma validação, não uma substituição do sinal do CSV. Se o texto indicar uma operação de saída e o valor for positivo (ou vice-versa), o registro deve ser marcado como inconsistente e enviado para revisão, em vez de ser classificado automaticamente.

### 3.3. Regra para transferências

A regra operacional inicial definida para a PoC é:

- transferência enviada, com valor negativo: tratar como saída/despesa e encaminhar à Etapa 2;
- transferência recebida, com valor positivo: tratar como entrada e acumular para a análise financeira.

A natureza original deve continuar registrada como `TRANSFERENCIA_SAIDA` ou `TRANSFERENCIA_ENTRADA`, mesmo quando o tratamento financeiro for despesa ou entrada.

#### Exceção importante: transferências entre contas próprias

Uma transferência entre duas contas do mesmo usuário não representa renda nova nem consumo. Quando houver evidência suficiente para reconhecê-la (por exemplo, conta de origem/destino identificada ou duas movimentações correlacionadas), marcar como `TRANSFERENCIA_INTERNA`:

- não contabilizar como despesa;
- não contabilizar como renda;
- manter a movimentação no razão da conta para calcular o saldo;
- relacionar as duas pernas da transferência, quando ambas estiverem presentes.

Quando não for possível determinar se uma transferência é interna ou externa, aplicar a regra simplificada acima e permitir correção pelo usuário. A confirmação deve poder atualizar o histórico de classificações daquele usuário.

### 3.4. Ordem sugerida das regras

Para evitar que uma regra genérica capture uma descrição mais específica, aplicar os padrões nesta ordem:

1. Aplicação e resgate de investimento (`Aplicação RDB`, `Resgate RDB` etc.).
2. Pagamento de fatura.
3. Estorno e cashback/benefício.
4. Transferências recebidas e enviadas pelo Pix ou transferência bancária.
5. Recebimentos de salário/renda com padrões conhecidos.
6. Pagamento de boleto.
7. Compras no débito e outras despesas identificáveis.
8. Padrões genéricos ou desconhecidos: `NAO_IDENTIFICADA`.

As regras devem validar o sinal do valor. Se houver conflito entre texto e sinal, registrar `status_classificacao = REVISAO_NECESSARIA`.

## 4. Etapa 2 — Classificação das despesas

### 4.1. Escopo do classificador

O classificador supervisionado receberá somente registros que a Etapa 1 tenha direcionado para classificação de despesas de consumo:

- `DESPESA`;
- `PAGAMENTO_BOLETO`, quando houver favorecido identificável;
- `TRANSFERENCIA_SAIDA`, conforme a regra simplificada da PoC.

Não devem ser enviados ao classificador de despesas:

- rendas e transferências recebidas;
- aplicações e resgates de investimentos;
- pagamentos de fatura;
- transferências internas identificadas;
- registros ainda não identificados ou com conflito entre descrição e sinal.

### 4.2. Categorias oficiais

Cada despesa deve receber exatamente uma das nove categorias principais:

| Categoria | Exemplos de subcategorias |
|---|---|
| `Alimentação` | Supermercado, Delivery, Restaurante, Padaria/Lanche |
| `Habitação` | Aluguel, Condomínio, Manutenção |
| `Contas e serviços` | Energia, Água, Internet, Telefonia |
| `Despesas médicas` | Farmácia, Consultas, Exames, Plano de saúde |
| `Lazer` | Cinema, Jogos, Bares/Eventos, Viagens, Ingressos |
| `Vestuário` | Roupas, Calçados, Acessórios |
| `Assinaturas` | Streaming, Software, Jogos/Clubes, Nuvem/IA |
| `Transporte` | Transporte Público, Apps de Mobilidade, Combustível, Pedágio/Estacionamento |
| `Outros` | Educação, Impostos, Insumos profissionais, Compras online |

**Categoria adicional (v1.2):** `Transferências para pessoas` não é uma categoria do modelo. Ela é atribuída exclusivamente pela regra determinística descrita em 4.4 a Pix/TED enviados a pessoa física, e não faz parte dos dados de treinamento.

A categoria principal será a saída do primeiro classificador. A subcategoria poderá ser preenchida por regras auxiliares ou por uma etapa posterior; não deve ser usada como rótulo do modelo principal nesta versão.

### 4.3. Modelo previsto

- **Normalização:** etapa `normalize` no início do `Pipeline` (`model_text`), removendo metadados bancários e identificadores antes da vetorização. Em transferências (Pix/TED), mantém só `prefixo - contraparte`: o banco do favorecido não diz nada sobre o tipo de gasto e puxava comerciantes desconhecidos para Assinaturas. `normalize_description` (usada pelas regras de natureza) continua igual.
- **Vetorização (v1.2):** `FeatureUnion` de dois `TfidfVectorizer`: n-gramas de palavras (1–2) e n-gramas de caracteres (`char_wb`, 3–5), que dão robustez a variações de grafia.
- **Classificador:** `LogisticRegression` com `class_weight="balanced"` e `C=8`; os dois `TfidfVectorizer` usam `min_df=1`.
- **Pipeline:** normalização, vetorização e Regressão Logística são encapsuladas em um único `Pipeline` para garantir que vocabulário e pesos sejam ajustados apenas com os dados de treinamento.
- **Entrada principal:** descrição da transação, preservando o nome do estabelecimento/favorecido quando disponível.
- **Saída:** categoria prevista, score de confiança e status da classificação.

O pré-processamento pode remover acentos, padronizar caixa e remover identificadores pessoais/bancários (CPF/CNPJ mascarado, agência, conta e códigos de instituição). Não remover nomes de estabelecimentos, pois eles são úteis para a classificação.

### 4.4. Dicionário auxiliar de estabelecimentos

Manter um dicionário de aliases conhecidos, separado do modelo, com:

- nome ou fragmento da descrição;
- categoria principal confirmada;
- subcategoria opcional;
- aliases/variações textuais;
- origem da confirmação (configuração inicial ou correção do usuário).

Exemplos iniciais a confirmar e cadastrar:

| Estabelecimento / alias | Categoria sugerida |
|---|---|
| `QUERO2INGRESSOS` | Lazer |
| `PAO FRANCES DO RIO` | Alimentação |
| `CEMIG` | Contas e serviços |
| `COPASA` | Contas e serviços |
| `GOLD TELECOM` | Contas e serviços |
| `PRIMUS ARENA BAR` | Lazer |
| `MAISSABOR` | Alimentação, sujeito à confirmação do usuário |

O dicionário deve ser tratado como regra auxiliar e auditável. Uma correspondência exata ou alias confirmado pode ter prioridade sobre a previsão estatística. Correspondências ambíguas devem ser encaminhadas para revisão.

#### Ordem da Etapa 2 (v1.2)

1. **Dicionário de estabelecimentos:** correspondência confirmada tem prioridade.
2. **Regra `Transferências para pessoas`:** aplica-se a Pix/TED enviados a pessoa física, isto é, descrição com CPF mascarado ou sufixo `(Transferência enviada)`, sem CNPJ e sem marcador empresarial no nome. Nunca se aplica a `Compra no débito`. Essas linhas não chegam ao modelo.
3. **Modelo de ML:** demais despesas, sujeitas ao limiar de confiança de 4.5.

Motivo: o nome de uma pessoa não traz evidência sobre o tipo de gasto, e o modelo tenderia a atribuir uma categoria de consumo arbitrária.

### 4.5. Confiança e revisão manual

O modelo não deve ser obrigado a escolher uma categoria quando a evidência for insuficiente.

A saída deve considerar:

- categoria com maior score;
- score da categoria escolhida;
- diferença entre o maior e o segundo maior score;
- limite mínimo configurável;
- status final.

Estados possíveis:

| Status | Significado |
|---|---|
| `CLASSIFICADA` | Categoria atribuída automaticamente conforme os critérios de confiança. |
| `REVISAO_NECESSARIA` | Baixa confiança, scores muito próximos ou descrição ambígua. |
| `NAO_APLICAVEL` | A movimentação não é uma despesa de consumo. |
| `AGUARDANDO_CONFIRMACAO` | Natureza ou categoria depende de confirmação do usuário. |

**Limiar padrão (v1.2):** `LIMIAR_CONFIANCA_PADRAO = 0.30`, com margem mínima de 0.10 entre as duas maiores probabilidades. Na validação cruzada (previsões fora da dobra), isso classifica automaticamente 92,5% das linhas com 91,5% de precisão; o restante vai para revisão.

O limiar de confiança não deve ser escolhido somente por conveniência. Deve ser ajustado a partir de validação e, idealmente, de probabilidades calibradas. Os scores da Regressão Logística não devem ser interpretados automaticamente como probabilidades perfeitamente calibradas.

## 5. Cálculo de saldo e tratamento financeiro

A classificação da natureza/categoria e o cálculo do saldo são responsabilidades diferentes.

### 5.1. Saldo da conta

O saldo da conta deve considerar todas as movimentações com seus sinais originais:

`saldo_final_conta = saldo_inicial + soma(valor_original)`

Portanto:

- valores positivos aumentam o saldo da conta;
- valores negativos reduzem o saldo da conta;
- compras, transferências, aplicações, resgates, estornos, rendas e pagamentos afetam o saldo de acordo com o sinal do extrato.

Se o extrato não fornecer saldo inicial, o saldo acumulado poderá ser calculado a partir de um saldo inicial informado pelo usuário ou apresentado como fluxo líquido do período, sem afirmar que é o saldo bancário real.

### 5.2. Indicadores para análise financeira

Manter totais separados para não misturar conceitos:

- `total_rendas`: entradas identificadas como renda;
- `total_transferencias_recebidas`: entradas via transferência, sujeitas à confirmação de que não são transferências internas;
- `total_despesas_brutas`: despesas de consumo antes de estornos;
- `total_estornos`: valores devolvidos/estornados;
- `total_despesas_liquidas`: despesas brutas menos estornos associados;
- `total_aplicacoes`: valores enviados para investimentos;
- `total_resgates`: valores resgatados de investimentos;
- `total_cashback_beneficios`: créditos de benefícios;
- `total_pagamentos_fatura`: pagamentos de fatura, separados das compras individuais.

Aplicações e resgates afetam o saldo da conta, mas não devem ser tratados como despesa de consumo ou renda. Pagamentos de fatura também devem ficar separados das despesas individuais do cartão para evitar dupla contagem. Se a aplicação não importar a fatura detalhada, não será possível atribuir o pagamento global às nove categorias com segurança.

## 6. Estrutura de dados sugerida após o processamento

Preservar os campos do CSV original e acrescentar campos derivados. Exemplo de esquema interno:

| Campo | Descrição |
|---|---|
| `identificador` | Identificador original do Nubank. |
| `data` | Data normalizada. |
| `descricao_original` | Descrição sem alterações. |
| `descricao_normalizada` | Texto tratado para regras e modelo. |
| `valor_original` | Valor assinado do CSV. |
| `valor_absoluto` | Módulo do valor. |
| `direcao` | `ENTRADA` ou `SAIDA`. |
| `natureza` | Natureza identificada na Etapa 1. |
| `tratamento_financeiro` | `DESPESA`, `ENTRADA`, `INVESTIMENTO`, `TRANSFERENCIA_INTERNA`, `FATURA` ou `REVISAO`. |
| `categoria_prevista` | Uma das nove categorias, quando aplicável. |
| `subcategoria` | Subcategoria opcional. |
| `confianca` | Score da previsão, quando o classificador for utilizado. |
| `status_classificacao` | Estado da classificação/revisão. |
| `observacao` | Explicação da regra ou motivo da revisão. |

Os valores e descrições originais devem ser preservados para auditoria e para permitir reprocessamento com versões futuras do modelo.

## 7. Fluxo de processamento completo

1. Receber o CSV Nubank.
2. Validar colunas obrigatórias e ler data/valor.
3. Preservar descrição e valor originais.
4. Normalizar campos auxiliares.
5. Identificar a natureza por padrões de descrição e sinal.
6. Verificar conflito entre a natureza textual e o sinal do valor.
7. Direcionar cada movimentação:
   - despesa e transferência enviada: Etapa 2;
   - transferência recebida e renda: entradas financeiras, com verificação de transferência interna quando possível;
   - aplicação/resgate: controle de investimento;
   - pagamento de fatura: controle separado, sem duplicação de consumo;
   - não identificada/inconsistente: confirmação do usuário.
8. Para despesas encaminhadas à Etapa 2:
   - consultar aliases de estabelecimentos confirmados;
   - se não houver correspondência inequívoca, executar TF-IDF + Regressão Logística;
   - avaliar score e ambiguidade;
   - classificar ou solicitar revisão.
9. Calcular saldo da conta com os valores assinados originais.
10. Calcular indicadores de renda, despesa líquida, investimento, transferências e pagamentos de fatura separadamente.
11. Exportar o extrato enriquecido e os registros que aguardam confirmação.

## 8. Requisitos de avaliação e testes

### 8.1. Testes da Etapa 1

Criar casos de teste para, no mínimo:

- compra no débito com valor negativo;
- pagamento de boleto com valor negativo;
- transferência Pix enviada com valor negativo;
- transferência Pix recebida com valor positivo;
- aplicação RDB com valor negativo;
- resgate RDB com valor positivo;
- pagamento de fatura com valor negativo;
- descrição genérica `Débito em conta`;
- descrição e sinal inconsistentes;
- transferência entre contas próprias identificada;
- descrição desconhecida.

Cada caso deve validar natureza, direção, tratamento financeiro e destino.

### 8.2. Testes da Etapa 2

Avaliar o classificador com:

- divisão de treino/teste que evite descrições idênticas nos dois conjuntos;
- estabelecimentos não vistos no treino;
- distribuição de classes e suporte por categoria;
- matriz de confusão;
- Precision, Recall e F1-score por categoria;
- Macro F1 como métrica geral importante para classes desbalanceadas;
- taxa de classificações encaminhadas para revisão;
- precisão das classificações automáticas após aplicar o limiar de confiança.

A acurácia obtida em dados sintéticos não deve ser apresentada como desempenho comprovado em extratos reais. É necessário manter um pequeno conjunto de extratos reais anonimizados e rotulados manualmente para avaliação externa, respeitando privacidade e consentimento.

## 9. Organização de módulos sugerida

```text
src/
└── csv_classifier/
    ├── statement_importer.py
    ├── transaction_parser.py
    ├── nature_rules.py
    ├── merchant_dictionary.py
    ├── description_normalizer.py
    ├── expense_classifier.py
    ├── classification_validator.py
    ├── balance_calculator.py
    └── export_results.py

datasets/
├── training/
│   └── expenses_labeled.csv
├── reference/
│   ├── categories.csv
│   └── merchant_aliases.csv
└── test/
    ├── statements/
    └── expected_labels/

artifacts/
└── classifier/
    └── financial_expense_classifier.joblib
```

A separação dos módulos permite alterar as regras de identificação de natureza sem precisar retreinar o classificador de despesas, e atualizar o modelo sem modificar o importador de extratos.

## 10. Decisões e limitações conhecidas da versão 1.1

1. O escopo inicial é o CSV de conta corrente do Nubank; outros formatos bancários ficam fora desta versão.
2. A identificação de natureza será inicialmente baseada em regras, não em um modelo supervisionado separado.
3. Transferências enviadas serão tratadas como despesas por padrão na PoC; transferências entre contas próprias, quando identificadas, serão excluídas dos totais de consumo e renda.
4. Transferências recebidas serão tratadas como entradas por padrão, mas devem poder ser marcadas como transferências internas após identificação/confirmação.
5. Investimentos e resgates afetam o saldo da conta, mas não são renda nem despesa de consumo.
6. Pagamento de fatura será mantido separado. Sem o extrato detalhado do cartão, não há informação suficiente para distribuir o valor entre as categorias de consumo.
7. Descrições genéricas ou desconhecidas não devem receber categoria forçada; devem aguardar confirmação.
8. O dicionário de estabelecimentos deve registrar somente correspondências confirmadas ou explicitamente configuradas, e deve permitir aliases e correções por usuário.
9. Estornos devem reduzir a despesa líquida da categoria original quando houver vínculo confiável com a compra.
10. Dados pessoais e bancários presentes nas descrições devem ser removidos da representação enviada ao classificador sempre que não forem necessários; a descrição original deve ser protegida e preservada somente para processamento/auditoria autorizados.

11. **(v1.2) Métricas realistas.** A validação cruzada é `StratifiedGroupKFold` de 5 dobras agrupada por `estabelecimento`, de modo que nenhum estabelecimento aparece ao mesmo tempo no treino e no teste. Resultado: macro-F1 0,8723 ± 0,0114 e acurácia 0,8784 ± 0,0153 (meta de 0,85 atingida; classe mais fraca: Outros, F1 ≈ 0,82). Antes de remover o banco recebedor da entrada do modelo e usar `min_df=1`, o resultado era 0,8427 ± 0,0227, com Assinaturas em 0,72; a validação cruzada aninhada estimou o ganho em +0,026. O valor de 0,97 reportado anteriormente estava inflado por memorização de estabelecimentos repetidos.
12. **Holdout real pequeno.** Em 4 extratos reais rotulados à mão (rótulos revisados em 01/12/2026), com o dicionário desabilitado: nos 2 extratos originais (out, ago), 84,6% de precisão por linha (22/26) e 78,6% por estabelecimento (11/14); nos 2 extratos novos (jul, nov), cujas contrapartes não eram conhecidas ao escrever o gerador, 78,4% por linha (29/37), 71,4% por estabelecimento (20/28) e 19,6% das linhas enviadas para revisão. A regra de pessoas acertou 15/15 sem vazamento para o ML. Os originais são otimistas porque o vocabulário do gerador foi escrito conhecendo suas contrapartes. É uma verificação de sanidade, não um benchmark. Os arquivos reais são ignorados pelo git; `python evaluate_real.py` regenera o relatório.
13. **(v1.2) Dados sintéticos.** Os dados de treino usam somente formatos reais de descrição do Nubank (compra no débito, boleto, Pix enviado, débito automático). O desempenho na validação cruzada sintética não equivale ao desempenho em extratos reais.
14. **Viés "comércio" → Outros.** A análise de erros nos extratos reais novos mostrou que o termo "comercio" da razão social puxa a previsão para Outros com confiança alta, porque no gerador ele só aparece no vocabulário dessa categoria. Correção sugerida como trabalho futuro: espalhar sufixos de razão social por todas as categorias no gerador ou neutralizá-los na normalização, validando em extratos ainda não vistos.

---

**Resultado esperado da versão 1.1:** um pipeline que não force todas as movimentações a uma categoria de consumo, separe o controle de saldo da classificação de despesas e direcione para revisão os casos cuja natureza ou categoria não possa ser identificada com segurança.
