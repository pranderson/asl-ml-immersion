# Resumo Detalhado - Dia 6: Autoencoders e Sequence Data

## 30 Principais Insights

### Autoencoders e Anomaly Detection (1-10)
1. **Autoencoders** são redes neurais não supervisionadas que aprendem a comprimir e reconstruir dados através de uma arquitetura encoder-decoder
2. **Bottleneck (Latent Space)** é a camada intermediária que força o modelo a aprender representações comprimidas dos dados
3. **Reconstruction Loss** mede a diferença entre input original e output reconstruído (MSE ou MAE)
4. **Anomaly Detection** utiliza autoencoders calculando threshold = mean(train_loss) + sigma * std(train_loss), onde sigma geralmente é 2
5. **Conv2DTranspose** (deconvolutional layer) é usada no decoder para reverter as convoluções do encoder e reconstruir a imagem original
6. **Latent Dimension** controla o nível de compressão: latent_dim=2 permite visualização 2D, mas latent_dim=32 oferece melhor performance
7. **Unsupervised Learning** com autoencoders não requer labels, apenas aprende a estrutura dos dados normais
8. **Flatten e Reshape** são operações críticas para conectar as camadas convolucionais ao bottleneck denso
9. **Activation Sigmoid** na última camada do decoder garante outputs no range [0,1] para pixels normalizados
10. **Encoder Output** representa features comprimidas que podem ser usadas para clustering, visualização ou anomaly detection

### Sequence Data e Time Series (11-20)
11. **Sequence Data** é qualquer dado onde a ordem importa: time series, text, audio, video
12. **Time Series** é um tipo de sequence data onde observações são ordenadas cronologicamente
13. **Sliding Window** (windowing) transforma time series em features fixas extraindo janelas do passado recente
14. **LAG Function** no BigQuery permite acessar valores de linhas anteriores/futuras usando PARTITION BY e ORDER BY
15. **Window Functions** (analytic functions) computam agregações sobre grupos de linhas sem colapsar o resultado
16. **ROWS BETWEEN N PRECEDING AND M PRECEDING** define a janela temporal para agregações (ex: 5 dias, 20 dias, 260 dias)
17. **Temporal Split** é essencial para time series: nunca usar random split para evitar data leakage do futuro
18. **Label Engineering** para time series requer "olhar para o futuro" usando LAG com ORDER BY DESC
19. **Normalization com S&P 500** isola a performance individual da ação removendo efeitos de mercado geral
20. **Feature Engineering** para séries temporais inclui: MIN, MAX, AVG, STDDEV em janelas móveis de 1 semana, 1 mês, 1 ano

### BigQuery ML (21-25)
21. **BQML (BigQuery ML)** permite criar modelos ML diretamente em SQL sem exportar dados
22. **CREATE MODEL** com opções model_type='logistic_reg' para classificação e 'linear_reg' para regressão
23. **FARM_FINGERPRINT** gera hash determinístico para criar splits reproduzíveis de train/val/test
24. **ML.EVALUATE** avalia modelos treinados retornando métricas como accuracy, precision, recall, RMSE
25. **ML.TRAINING_INFO** fornece loss por iteração para debug e análise de convergência

### Aplicações e Best Practices (26-30)
26. **Stock Price Prediction** combina classification (direção: UP/DOWN/STAY) e regression (normalized_change)
27. **ARRAY_AGG** captura sequência completa de valores históricos para usar em modelos RNN posteriormente
28. **EPS (Earnings Per Share)** events são períodos importantes para análise pois concentram volatilidade
29. **Stock Splits** podem causar quedas abruptas no preço e devem ser tratados na preparação dos dados
30. **AutoML Tables** no Vertex AI automatiza feature engineering e model selection para tabular data

---

## 1. Autoencoders para Unsupervised Learning

### O que são Autoencoders?

**Autoencoders** são redes neurais não supervisionadas compostas por duas partes:
- **Encoder**: comprime input para representação latente (bottleneck)
- **Decoder**: reconstrói input original a partir da representação latente

```
Input (28x28) → Encoder → Bottleneck (latent_dim) → Decoder → Output (28x28)
```

### Arquitetura Convolucional Autoencoder

**Encoder:**
```python
def build_encoder(input_shape, latent_dim, filters_1=32, filters_2=64):
    encoder = keras.Sequential([
        keras.Input(shape=input_shape, name="image_input"),
        # Primeira convolução: reduz para metade do tamanho
        layers.Conv2D(filters=filters_1, kernel_size=3, activation="relu",
                     strides=2, padding="same", name="encoder_convolution_1"),
        # Segunda convolução: reduz novamente
        layers.Conv2D(filters=filters_2, kernel_size=3, activation="relu",
                     strides=2, padding="same", name="encoder_convolution_2"),
        # Achata para vetor 1D
        layers.Flatten(name="encoder_flatten"),
        # Bottleneck: representação comprimida
        layers.Dense(latent_dim, name="encoder_output"),
    ], name="encoder")
    return encoder
```

**Decoder:**
```python
def build_decoder(latent_dim, encoder):
    # Pega informações do encoder para garantir simetria
    flatten_shape = encoder.layers[-1].input.shape[1]  # Shape antes do Flatten
    reshape_target = encoder.layers[-2].input.shape[1:]  # Shape da última conv

    decoder = keras.Sequential([
        keras.Input(shape=(latent_dim,)),
        # Expande para preparar reshape
        layers.Dense(flatten_shape, activation="relu"),
        # Restaura formato espacial
        layers.Reshape(reshape_target),
        # Primeira deconvolução
        layers.Conv2DTranspose(filters=32, kernel_size=3, activation="relu",
                              strides=2, padding="same"),
        # Segunda deconvolução (output layer)
        layers.Conv2DTranspose(filters=1, kernel_size=3, activation="sigmoid",
                              strides=2, padding="same"),
    ], name="decoder")
    return decoder
```

**Modelo Completo:**
```python
# Criar encoder e decoder
encoder = build_encoder(input_shape=(28, 28, 1), latent_dim=32)
decoder = build_decoder(latent_dim=32, encoder=encoder)

# Criar autoencoder
autoencoder = keras.Sequential([encoder, decoder], name="autoencoder")

# Compilar
autoencoder.compile(optimizer="adam", loss="mse")

# Treinar (input = output, pois queremos reconstruir o input)
history = autoencoder.fit(
    x_train, x_train,  # Note: x_train aparece duas vezes!
    validation_data=(x_valid, x_valid),
    epochs=20,
    batch_size=256
)
```

### Conceitos Chave

| Conceito | Descrição | Exemplo |
|----------|-----------|---------|
| **Latent Space** | Representação comprimida dos dados no bottleneck | latent_dim=2 para 2D visualization |
| **Reconstruction Loss** | Diferença entre input e output (MSE ou MAE) | loss = mse(x_input, x_reconstructed) |
| **Encoder Output** | Features aprendidas não supervisionadas | Pode ser usado para clustering |
| **Conv2DTranspose** | "Deconvolução" que upsamples spatial dimensions | Inverso de Conv2D com strides |
| **Flatten/Reshape** | Conversão entre spatial e vector representations | Flatten: (7,7,64)→(3136), Reshape: (3136)→(7,7,64) |

---

## 2. Anomaly Detection com Autoencoders

### Princípio

1. **Treinar autoencoder** apenas com dados normais
2. **Calcular reconstruction loss** em dados de teste
3. **Definir threshold** baseado em estatísticas do train set
4. **Classificar anomalias**: loss > threshold → anomaly

### Implementação

```python
# 1. Treinar apenas com dados normais
autoencoder.fit(x_train_normal, x_train_normal, epochs=20)

# 2. Calcular train loss para determinar threshold
train_predictions = autoencoder.predict(x_train_normal)
train_loss = np.mean(np.abs(x_train_normal - train_predictions), axis=(1,2,3))

# 3. Calcular threshold (mean + sigma * std)
sigma = 2  # Número de desvios padrão
threshold = np.mean(train_loss) + np.std(train_loss) * sigma
print(f"Anomaly threshold: {threshold:.4f}")

# 4. Detectar anomalias em test set
test_predictions = autoencoder.predict(x_test)
test_loss = np.mean(np.abs(x_test - test_predictions), axis=(1,2,3))
anomalies = test_loss > threshold

# 5. Visualizar anomalias
print(f"Detected {np.sum(anomalies)} anomalies out of {len(x_test)} samples")
```

### Exemplos de Anomalias Detectadas

```python
# Testar com diferentes tipos de anomalias

# 1. Imagens Rotacionadas
rotated_images = scipy.ndimage.rotate(x_test, angle=45, reshape=False, axes=(1,2))
rotated_loss = calculate_loss(autoencoder, rotated_images)
print(f"Rotated images detected as anomalies: {np.mean(rotated_loss > threshold):.1%}")

# 2. Imagens Invertidas (negativo)
inverted_images = 1.0 - x_test
inverted_loss = calculate_loss(autoencoder, inverted_images)
print(f"Inverted images detected as anomalies: {np.mean(inverted_loss > threshold):.1%}")

# 3. Imagens com Ruído
noisy_images = x_test + np.random.normal(0, 0.3, x_test.shape)
noisy_images = np.clip(noisy_images, 0, 1)
noisy_loss = calculate_loss(autoencoder, noisy_images)
print(f"Noisy images detected as anomalies: {np.mean(noisy_loss > threshold):.1%}")
```

### Escolhendo Sigma

| Sigma | Threshold | Sensibilidade | Uso |
|-------|-----------|---------------|-----|
| 1 | mean + 1*std | Alta (muitos falsos positivos) | Detecção conservadora |
| 2 | mean + 2*std | Média (balanceado) | Recomendado (padrão) |
| 3 | mean + 3*std | Baixa (poucos falsos positivos) | Detecção rigorosa |

---

## 3. Sequence Data e Time Series

### Tipos de Sequence Data

| Tipo | Características | Exemplos |
|------|-----------------|----------|
| **Time Series** | Observações ordenadas cronologicamente | Stock prices, temperatura, vendas |
| **Text** | Sequência de palavras/tokens | Documentos, reviews, tweets |
| **Audio** | Sequência de samples de som | Fala, música, sons ambiente |
| **Video** | Sequência de frames | Filmes, surveillance, gestos |
| **Genomics** | Sequência de nucleotídeos | DNA, RNA, proteínas |

### Diferenças: Time Series vs Outras Sequences

```
Time Series Específicas:
- Intervalos regulares (ex: diário, horário)
- Trend, seasonality, cyclical patterns
- Autocorrelação (correlação com próprio passado)

Sequences Gerais:
- Intervalos podem ser irregulares
- Ordem importa, mas não necessariamente tempo
- Dependências de longo alcance
```

### Abordagens para Modelar Sequences

**Abordagem 1: Static Features (agregação)**
```python
# Transformar sequence em features estáticas
features = {
    'min_price_last_30_days': np.min(prices[-30:]),
    'max_price_last_30_days': np.max(prices[-30:]),
    'avg_price_last_30_days': np.mean(prices[-30:]),
    'std_price_last_30_days': np.std(prices[-30:]),
    'exp_moving_avg': calculate_ema(prices, span=30)
}

# Usar DNN tradicional
model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(5,)),
    layers.Dense(64, activation='relu'),
    layers.Dense(1)
])
```

**Abordagem 2: Sequential Model (preserva ordem)**
```python
# Usar sequência completa com sliding window
window_size = 30
X = create_sliding_windows(prices, window_size)  # Shape: (n_samples, 30, 1)

# Usar RNN
model = keras.Sequential([
    layers.LSTM(64, input_shape=(window_size, 1)),
    layers.Dense(32, activation='relu'),
    layers.Dense(1)
])
```

---

## 4. Feature Engineering para Time Series com BigQuery

### LAG Function - Acessando Linhas Passadas/Futuras

```sql
-- LAG: olha para o PASSADO
-- LEAD: olha para o FUTURO (equivalente a LAG com ORDER BY DESC)

-- Exemplo 1: Obter close price de ontem e amanhã
SELECT
    symbol,
    Date,
    Close,
    LAG(Close, 1) OVER (PARTITION BY symbol ORDER BY Date) AS yesterday_close,
    LAG(Close, 1) OVER (PARTITION BY symbol ORDER BY Date DESC) AS tomorrow_close
FROM stock_src.price_history
WHERE symbol = 'GOOG'
ORDER BY Date
```

**Resultado:**
```
symbol | Date       | Close | yesterday_close | tomorrow_close
-------|------------|-------|-----------------|---------------
GOOG   | 2020-01-02 | 100.0 | NULL            | 102.0
GOOG   | 2020-01-03 | 102.0 | 100.0           | 101.5
GOOG   | 2020-01-06 | 101.5 | 102.0           | 103.0
```

### Window Functions - Agregações em Janelas Temporais

```sql
-- Calcular features de 1 semana, 1 mês, 1 ano atrás
WITH price_features AS (
    SELECT
        symbol,
        Date,
        Close,

        -- 1 semana atrás (5 business days)
        MIN(Close) OVER (PARTITION BY symbol ORDER BY Date
                         ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) AS min_5d,
        MAX(Close) OVER (PARTITION BY symbol ORDER BY Date
                         ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) AS max_5d,
        AVG(Close) OVER (PARTITION BY symbol ORDER BY Date
                         ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) AS avg_5d,
        STDDEV(Close) OVER (PARTITION BY symbol ORDER BY Date
                           ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) AS std_5d,

        -- 1 mês atrás (20 business days)
        MIN(Close) OVER (PARTITION BY symbol ORDER BY Date
                         ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS min_20d,
        MAX(Close) OVER (PARTITION BY symbol ORDER BY Date
                         ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS max_20d,
        AVG(Close) OVER (PARTITION BY symbol ORDER BY Date
                         ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS avg_20d,
        STDDEV(Close) OVER (PARTITION BY symbol ORDER BY Date
                           ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS std_20d,

        -- 1 ano atrás (260 business days ≈ 52 weeks * 5 days)
        MIN(Close) OVER (PARTITION BY symbol ORDER BY Date
                         ROWS BETWEEN 260 PRECEDING AND 1 PRECEDING) AS min_260d,
        MAX(Close) OVER (PARTITION BY symbol ORDER BY Date
                         ROWS BETWEEN 260 PRECEDING AND 1 PRECEDING) AS max_260d,
        AVG(Close) OVER (PARTITION BY symbol ORDER BY Date
                         ROWS BETWEEN 260 PRECEDING AND 1 PRECEDING) AS avg_260d,
        STDDEV(Close) OVER (PARTITION BY symbol ORDER BY Date
                           ROWS BETWEEN 260 PRECEDING AND 1 PRECEDING) AS std_260d
    FROM stock_src.price_history
)
SELECT * FROM price_features
WHERE Date >= '2001-01-01'  -- Garantir 1 ano de histórico
```

### Normalização de Features

```sql
-- Normalizar features dividindo pelo close price atual
-- Isso coloca todas as features em escala relativa

SELECT
    symbol,
    Date,
    Close,

    -- Features normalizadas (valores entre 0 e ~2)
    (MIN(Close) OVER w) / Close AS close_MIN_prior_5_days,
    (MAX(Close) OVER w) / Close AS close_MAX_prior_5_days,
    (AVG(Close) OVER w) / Close AS close_AVG_prior_5_days,
    (STDDEV(Close) OVER w) / Close AS close_STDDEV_prior_5_days
FROM stock_src.price_history
WINDOW w AS (PARTITION BY symbol ORDER BY Date ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING)
```

**Por que normalizar?**
- Features em escalas comparáveis facilitam treinamento de modelos
- Permite comparar stocks com preços diferentes
- Foca em % de mudança, não valores absolutos

### Capturando Sequência Completa com ARRAY_AGG

```sql
-- Armazenar array de preços históricos para RNN
SELECT
    symbol,
    Date,
    Close,

    -- Array com últimos 260 dias de preços
    (ARRAY_AGG(Close) OVER (PARTITION BY symbol ORDER BY Date
                            ROWS BETWEEN 260 PRECEDING AND 1 PRECEDING))
    AS close_values_prior_260
FROM stock_src.price_history
```

**Resultado:**
```
symbol | Date       | Close | close_values_prior_260
-------|------------|-------|------------------------
GOOG   | 2021-01-15 | 105.0 | [100.0, 102.0, 101.5, ..., 104.0]  (array com 260 valores)
```

---

## 5. Label Engineering para Stock Prediction

### Problema: Prever Movimento de Preço

Queremos prever se a ação vai:
- **UP**: subir mais de 1%
- **DOWN**: cair mais de 1%
- **STAY**: ficar estável (variação < 1%)

### Passo 1: Calcular Preço de Amanhã

```sql
CREATE OR REPLACE TABLE stock_market.price_history_delta AS
WITH shifted_price AS (
    SELECT
        *,
        -- LAG com ORDER BY DESC = "futuro"
        LAG(Close, 1) OVER (PARTITION BY symbol ORDER BY Date DESC) AS tomorrow_close
    FROM stock_src.price_history
    WHERE Close > 0  -- Filtrar dados inválidos
)
SELECT
    *,
    (tomorrow_close - Close) AS tomo_close_m_close,  -- Diferença absoluta
    (tomorrow_close - Close) / Close AS scaled_change  -- % de mudança
FROM shifted_price
```

### Passo 2: Normalizar com S&P 500 Index

**Por que normalizar?**
- Isolar performance da ação individual
- Remover efeitos de mercado geral
- Se mercado sobe 2% e ação sobe 1%, na verdade a ação teve performance negativa

```sql
-- Calcular normalized_change subtraindo movimento do S&P 500
CREATE OR REPLACE TABLE stock_market.price_features_norm_per_change AS
WITH
all_percent_changes AS (
    SELECT
        *,
        (tomo_close_m_close / Close) AS scaled_change
    FROM stock_market.price_features_delta
),
s_p_changes AS (
    SELECT
        scaled_change AS s_p_scaled_change,
        Date
    FROM all_percent_changes
    WHERE symbol = 'gspc'  -- S&P 500 index symbol
)
SELECT
    all_percent_changes.*,
    s_p_scaled_change,
    (scaled_change - s_p_scaled_change) AS normalized_change
FROM all_percent_changes
LEFT JOIN s_p_changes ON all_percent_changes.Date = s_p_changes.Date
```

**Exemplo de Cálculo:**
```python
# Exemplo: IBM no dia 2000-01-03
ibm_close_today = 50.69
ibm_close_tomorrow = 50.59
sp_close_today = 930.09
sp_close_tomorrow = 939.38

# Mudanças escaladas
scaled_change_ibm = (50.59 - 50.69) / 50.69  # = -0.002 (-0.2%)
scaled_change_sp = (939.38 - 930.09) / 930.09  # = 0.010 (+1.0%)

# Mudança normalizada
normalized_change = scaled_change_ibm - scaled_change_sp  # = -0.012 (-1.2%)

# Interpretação: IBM caiu 1.2% considerando que mercado subiu
```

### Passo 3: Criar Labels (UP/DOWN/STAY)

```sql
CREATE OR REPLACE TABLE stock_market.eps_percent_change_sp500 AS
SELECT
    *,
    CASE
        WHEN normalized_change < -0.01 THEN 'DOWN'  -- Caiu mais de 1%
        WHEN normalized_change > 0.01 THEN 'UP'     -- Subiu mais de 1%
        ELSE 'STAY'                                  -- Ficou estável
    END AS direction
FROM stock_market.price_features_norm_per_change features
INNER JOIN stock_src.snp500 USING (symbol)  -- Apenas S&P 500 stocks
INNER JOIN stock_src.eps USING (symbol, Date)  -- Apenas em datas de EPS
```

**Distribuição de Labels:**
```sql
SELECT direction, COUNT(*) as cnt
FROM stock_market.eps_percent_change_sp500
GROUP BY direction

-- Resultado:
-- direction | cnt
-- --------- | -----
-- UP        | 5294
-- STAY      | 5641
-- DOWN      | 5078
```

---

## 6. BigQuery ML (BQML)

### Criando Modelo de Classificação

```sql
-- Treinar modelo logistic regression para prever direção (UP/DOWN/STAY)
CREATE OR REPLACE MODEL stock_market.direction_model
OPTIONS(
    model_type = 'logistic_reg',
    input_label_cols = ['direction'],
    max_iterations = 20
) AS
SELECT
    -- Features
    symbol,
    Date,
    Open,
    close_MIN_prior_5_days,
    close_MAX_prior_5_days,
    close_AVG_prior_5_days,
    close_STDDEV_prior_5_days,
    close_MIN_prior_20_days,
    close_MAX_prior_20_days,
    close_AVG_prior_20_days,
    close_STDDEV_prior_20_days,
    close_MIN_prior_260_days,
    close_MAX_prior_260_days,
    close_AVG_prior_260_days,
    close_STDDEV_prior_260_days,
    consensus_EPS,
    reported_EPS,
    surprise,

    -- Label
    direction
FROM stock_market.eps_percent_change_sp500
WHERE tomorrow_close IS NOT NULL
  -- Train set: 70% dos dados
  AND ABS(MOD(FARM_FINGERPRINT(symbol), 15)) = 1
  AND ABS(MOD(FARM_FINGERPRINT(symbol), 15 * 100)) <= 15 * 70
```

### Criando Modelo de Regressão

```sql
-- Treinar modelo linear regression para prever normalized_change
CREATE OR REPLACE MODEL stock_market.normalized_change_model
OPTIONS(
    model_type = 'linear_reg',
    input_label_cols = ['normalized_change']
) AS
SELECT
    -- Features (mesmas do modelo de classificação)
    symbol,
    Date,
    Open,
    close_MIN_prior_5_days,
    close_MAX_prior_5_days,
    -- ... outras features

    -- Label (continuo)
    normalized_change
FROM stock_market.eps_percent_change_sp500
WHERE tomorrow_close IS NOT NULL
  AND ABS(MOD(FARM_FINGERPRINT(symbol), 15)) = 1
  AND ABS(MOD(FARM_FINGERPRINT(symbol), 15 * 100)) <= 15 * 70
```

### Splits Reproduzíveis com FARM_FINGERPRINT

```sql
-- Criar splits determinísticos baseados em hash do symbol
-- Isso garante que a mesma ação sempre cai no mesmo split

-- Train: 70% (mod 15, valores 0-10)
WHERE ABS(MOD(FARM_FINGERPRINT(symbol), 15 * 100)) <= 15 * 70

-- Validation: 15% (mod 15, valores 11-12)
WHERE ABS(MOD(FARM_FINGERPRINT(symbol), 15 * 100)) > 15 * 70
  AND ABS(MOD(FARM_FINGERPRINT(symbol), 15 * 100)) <= 15 * 85

-- Test: 15% (mod 15, valores 13-14)
WHERE ABS(MOD(FARM_FINGERPRINT(symbol), 15 * 100)) > 15 * 85
```

**Por que FARM_FINGERPRINT?**
- Gera hash determinístico (sempre mesmo resultado)
- Distribui uniformemente entre splits
- Garante que todas as observações de um símbolo ficam no mesmo split (evita leakage)

### Avaliando Modelo

```sql
-- Avaliar modelo de classificação
SELECT *
FROM ML.EVALUATE(
    MODEL `stock_market.direction_model`,
    (
        SELECT
            symbol, Date, Open,
            close_MIN_prior_5_days,
            close_MAX_prior_5_days,
            -- ... outras features
            direction
        FROM stock_market.eps_percent_change_sp500
        WHERE tomorrow_close IS NOT NULL
          -- Test set: 15%
          AND ABS(MOD(FARM_FINGERPRINT(symbol), 15 * 100)) > 15 * 85
    )
)

-- Retorna métricas:
-- precision, recall, accuracy, f1_score, log_loss, roc_auc
```

```sql
-- Avaliar modelo de regressão
SELECT *
FROM ML.EVALUATE(
    MODEL `stock_market.normalized_change_model`,
    (
        -- Query do test set
    )
)

-- Retorna métricas:
-- mean_absolute_error, mean_squared_error, r2_score
```

### Monitorando Treinamento

```sql
-- Ver loss por iteração
SELECT *
FROM ML.TRAINING_INFO(MODEL `stock_market.direction_model`)
ORDER BY iteration

-- Resultado:
-- iteration | training_loss | evaluation_loss | duration_ms
-- --------- | ------------- | --------------- | -----------
-- 0         | 1.0986        | 1.0973          | 2341
-- 1         | 1.0842        | 1.0831          | 1823
-- ...
```

### Fazendo Predições

```sql
-- Prever direção para novos dados
SELECT
    symbol,
    Date,
    predicted_direction,
    predicted_direction_probs  -- Probabilidades para cada classe
FROM ML.PREDICT(
    MODEL `stock_market.direction_model`,
    (
        SELECT
            symbol, Date, Open,
            close_MIN_prior_5_days,
            -- ... outras features
        FROM stock_market.eps_percent_change_sp500
        WHERE Date = '2023-01-15'
    )
)
```

---

## 7. AutoML Tables para Time Series

### Workflow no Vertex AI

**1. Preparar Dataset:**
```python
from google.cloud import aiplatform

# Criar dataset
dataset = aiplatform.TabularDataset.create(
    display_name="stock_market_prediction",
    bq_source="bq://project.stock_market.eps_percent_change_sp500"
)
```

**2. Configurar Training Job:**
```python
# Treinar modelo AutoML
job = aiplatform.AutoMLTabularTrainingJob(
    display_name="stock_direction_automl",
    optimization_prediction_type="classification",
    optimization_objective="maximize-au-prc"  # ou "maximize-accuracy"
)
```

**3. Especificar Time Column:**
```python
# IMPORTANTE: Especificar coluna temporal para split correto
model = job.run(
    dataset=dataset,
    target_column="direction",
    predefined_split_column_name="Date",  # Usar coluna temporal para split
    budget_milli_node_hours=1000,
    model_display_name="stock_direction_model"
)
```

**4. Analisar Feature Importance:**
```python
# Ver quais features são mais importantes
feature_importance = model.feature_importance

# Exemplo de output:
# Feature                        | Importance
# ------------------------------ | ----------
# close_AVG_prior_260_days       | 0.245
# close_STDDEV_prior_20_days     | 0.183
# surprise                       | 0.156
# close_MIN_prior_260_days       | 0.142
```

### Comparação: BQML vs AutoML Tables

| Aspecto | BQML | AutoML Tables |
|---------|------|---------------|
| **Facilidade** | SQL simples | Requer Python SDK |
| **Modelos** | Linear, Logistic, DNN, Boosted Trees | Ensemble automático de múltiplos modelos |
| **Feature Engineering** | Manual | Automático |
| **Hyperparameter Tuning** | Manual | Automático |
| **Performance** | Boa para modelos simples | Melhor para problemas complexos |
| **Custo** | Apenas query cost | Mais caro (node hours) |
| **Velocidade** | Mais rápido | Mais lento (mais iterações) |
| **Interpretabilidade** | Alta (você controla tudo) | Média (fornece feature importance) |
| **Deployment** | Integrado no BQ | Endpoint separado |

**Quando usar cada um:**

**BQML:**
- Prototyping rápido
- Dados já no BigQuery
- Modelos simples suficientes
- Precisa de interpretabilidade
- Budget limitado

**AutoML Tables:**
- Performance máxima necessária
- Features complexas
- Não tem tempo para tuning manual
- Dados estruturados/tabulares

---

## 8. Checklist de Implementação

### Autoencoders

- [ ] Normalizar input data (0-1 ou -1 a 1)
- [ ] Escolher latent_dim apropriado (2 para viz, 32+ para performance)
- [ ] Usar Conv2D no encoder, Conv2DTranspose no decoder
- [ ] Garantir simetria: decoder espelha encoder
- [ ] Activation sigmoid na última camada para pixels [0,1]
- [ ] Loss function: MSE ou MAE
- [ ] Treinar com input = output
- [ ] Calcular threshold = mean + 2*std no train set
- [ ] Testar com diferentes tipos de anomalias
- [ ] Visualizar reconstruções para debug

### Time Series Feature Engineering

- [ ] Usar LAG para acessar valores passados/futuros
- [ ] Criar features em múltiplas janelas (5d, 20d, 260d)
- [ ] Incluir MIN, MAX, AVG, STDDEV em cada janela
- [ ] Normalizar features (dividir por valor atual)
- [ ] Usar ARRAY_AGG para capturar sequências completas
- [ ] Filtrar linhas com histórico insuficiente (WHERE days_on_market > 260)
- [ ] NUNCA usar random split - sempre temporal split
- [ ] Normalizar labels com índice de mercado (S&P 500)
- [ ] Tratar outliers e dados faltantes
- [ ] Visualizar features antes de modelar

### BigQuery ML

- [ ] Criar dataset no BigQuery
- [ ] Preparar tabela com features e labels
- [ ] Usar FARM_FINGERPRINT para splits reproduzíveis
- [ ] Especificar input_label_cols no CREATE MODEL
- [ ] Escolher model_type: logistic_reg ou linear_reg
- [ ] Monitorar ML.TRAINING_INFO durante treinamento
- [ ] Avaliar com ML.EVALUATE no test set
- [ ] Verificar overfitting (train vs eval loss)
- [ ] Fazer predições com ML.PREDICT
- [ ] Exportar modelo se necessário (para Vertex AI)

### Data Quality para Stock Market

- [ ] Filtrar preços <= 0
- [ ] Verificar stock splits (quedas abruptas)
- [ ] Limitar análise a período recente (após 2000)
- [ ] Focar em datas de EPS para maior signal
- [ ] Verificar missing values em tomorrow_close
- [ ] Normalizar com S&P 500 index
- [ ] Verificar distribuição balanceada de labels
- [ ] Tratar símbolos que saíram do S&P 500
- [ ] Considerar industry para feature engineering
- [ ] Validar datas (weekends, feriados)

---

## 9. Comparações

### Approaches para Sequence Data

| Aspecto | Static Features (Aggregation) | Sequential Model (RNN/LSTM) |
|---------|------------------------------|----------------------------|
| **Input Shape** | (batch, features) - 1D | (batch, timesteps, features) - 2D/3D |
| **Feature Engineering** | Muito (manual aggregations) | Pouco (modelo aprende) |
| **Modelo** | DNN, Random Forest, XGBoost | RNN, LSTM, GRU, Transformer |
| **Training Time** | Rápido | Lento (sequencial) |
| **Inference Time** | Muito rápido | Rápido |
| **Interpretabilidade** | Alta (features explícitas) | Baixa (black box) |
| **Long-term Dependencies** | Difícil (precisa engenheirar) | Natural (memória interna) |
| **Overfitting** | Menor risco | Maior risco |
| **Quando Usar** | Features agregadas suficientes | Padrões sequenciais complexos |

### Autoencoder Architectures

| Architecture | Encoder | Decoder | Use Case |
|-------------|---------|---------|----------|
| **Simple (Dense)** | Dense layers | Dense layers | Small tabular data |
| **Convolutional** | Conv2D | Conv2DTranspose | Images (2D spatial) |
| **Variational (VAE)** | Conv/Dense + sampling | Conv/Dense | Generative models |
| **Denoising** | Conv/Dense | Conv/Dense | Noise removal |
| **Sparse** | Dense + L1 reg | Dense | Feature selection |
| **Sequence** | LSTM/GRU | LSTM/GRU | Time series, text |

### Loss Functions para Autoencoders

| Loss Function | Formula | Pro | Con |
|--------------|---------|-----|-----|
| **MSE** | mean((x - x')²) | Smooth gradients | Sensitive to outliers |
| **MAE** | mean(|x - x'|) | Robust to outliers | Non-smooth at 0 |
| **Binary Crossentropy** | -sum(x*log(x') + (1-x)*log(1-x')) | Good for [0,1] pixels | Requires sigmoid output |
| **SSIM** | Structural similarity | Better perceptual quality | Slower to compute |

### BQML Model Types

| Model Type | Task | Algorithm | Hyperparameters |
|-----------|------|-----------|-----------------|
| **linear_reg** | Regression | Linear Regression | learning_rate, l1_reg, l2_reg |
| **logistic_reg** | Binary/Multi Classification | Logistic Regression | learning_rate, l1_reg, l2_reg |
| **dnn_regressor** | Regression | Deep Neural Network | hidden_units, dropout, batch_size |
| **dnn_classifier** | Classification | Deep Neural Network | hidden_units, dropout, batch_size |
| **boosted_tree_regressor** | Regression | XGBoost | num_parallel_tree, max_tree_depth |
| **boosted_tree_classifier** | Classification | XGBoost | num_parallel_tree, max_tree_depth |
| **automl_regressor** | Regression | AutoML | budget_hours |
| **automl_classifier** | Classification | AutoML | budget_hours |

---

## 10. Troubleshooting

### Autoencoders

| Problema | Sintoma | Solução |
|----------|---------|---------|
| **High reconstruction loss** | Loss não diminui | Aumentar latent_dim, mais epochs, check normalization |
| **Overfitting** | Train loss << val loss | Adicionar dropout, regularization, mais dados |
| **Blurry reconstructions** | Output não nítido | Trocar MSE por MAE ou SSIM, aumentar latent_dim |
| **Shape mismatch** | Erro no Reshape | Garantir simetria encoder-decoder, print shapes |
| **All anomalies detected** | Threshold muito baixo | Aumentar sigma (2→3), verificar normalization |
| **No anomalies detected** | Threshold muito alto | Diminuir sigma (2→1), verificar se treinou apenas com normais |
| **Encoder not learning** | Latent space collapsed | Adicionar regularization, check learning rate |

**Debug Tips:**
```python
# 1. Verificar shapes em cada layer
for layer in autoencoder.layers:
    print(f"{layer.name}: input={layer.input.shape}, output={layer.output.shape}")

# 2. Visualizar reconstruções durante treinamento
def plot_reconstructions(model, x_test, n=10):
    reconstructions = model.predict(x_test[:n])
    fig, axes = plt.subplots(2, n, figsize=(20, 4))
    for i in range(n):
        axes[0, i].imshow(x_test[i].squeeze(), cmap='gray')
        axes[0, i].set_title("Original")
        axes[1, i].imshow(reconstructions[i].squeeze(), cmap='gray')
        axes[1, i].set_title("Reconstructed")
    plt.show()

# 3. Plotar distribuição de losses
plt.hist(train_loss, bins=50, alpha=0.7, label='Train')
plt.hist(test_loss, bins=50, alpha=0.7, label='Test')
plt.axvline(threshold, color='red', linestyle='--', label='Threshold')
plt.legend()
```

### Time Series Features

| Problema | Sintoma | Solução |
|----------|---------|---------|
| **NULL features** | MIN/MAX/AVG são NULL | Aumentar filtering (days_on_market > window_size) |
| **Data leakage** | Train accuracy muito alta | Verificar LAG direction (DESC para futuro), temporal split |
| **Features muito correlacionadas** | Modelo não generaliza | Remover features redundantes, usar PCA |
| **Outliers** | Features com valores absurdos | Adicionar WHERE clauses (Close > 0), clip extremes |
| **Scale issues** | Features em escalas diferentes | Normalizar dividindo por Close ou usar StandardScaler |
| **Missing dates** | Gaps na série | COALESCE, interpolação, ou filtrar símbolos incompletos |
| **Wrong window calculation** | Features não fazem sentido | Verificar ROWS BETWEEN syntax, print exemplos |

**Debug Tips:**
```sql
-- 1. Verificar se LAG está funcionando corretamente
SELECT
    symbol, Date, Close,
    LAG(Close, 1) OVER (PARTITION BY symbol ORDER BY Date) AS prev_close,
    LAG(Close, 1) OVER (PARTITION BY symbol ORDER BY Date DESC) AS next_close
FROM stock_src.price_history
WHERE symbol = 'GOOG'
ORDER BY Date
LIMIT 20

-- 2. Verificar distribuição de features
SELECT
    MIN(close_AVG_prior_5_days) AS min_val,
    MAX(close_AVG_prior_5_days) AS max_val,
    AVG(close_AVG_prior_5_days) AS mean_val,
    STDDEV(close_AVG_prior_5_days) AS std_val
FROM stock_market.price_features_delta

-- 3. Verificar NULLs
SELECT
    COUNTIF(close_AVG_prior_5_days IS NULL) AS null_count,
    COUNT(*) AS total_count
FROM stock_market.price_features_delta
```

### BigQuery ML

| Problema | Sintoma | Solução |
|----------|---------|---------|
| **Model not training** | Error no CREATE MODEL | Verificar label column exists, no NULLs, data types |
| **Low accuracy** | Eval metrics ruins | Mais features, feature engineering, tentar model_type diferente |
| **Training too slow** | Modelo não termina | Reduzir max_iterations, sample data, simplificar features |
| **Overfitting** | Train >> eval accuracy | L1/L2 regularization, dropout (DNN), early stopping |
| **FARM_FINGERPRINT issues** | Split não reproduzível | Verificar MOD math, garantir mesmo symbol no mesmo split |
| **Memory errors** | Query exceeds memory | Reduzir features, sample data, aumentar max_iterations |
| **Unbalanced classes** | Predicts majority class | Class weights, SMOTE, threshold tuning |

**Debug Tips:**
```sql
-- 1. Verificar distribuição de splits
SELECT
    CASE
        WHEN ABS(MOD(FARM_FINGERPRINT(symbol), 15 * 100)) <= 15 * 70 THEN 'train'
        WHEN ABS(MOD(FARM_FINGERPRINT(symbol), 15 * 100)) <= 15 * 85 THEN 'val'
        ELSE 'test'
    END AS split,
    COUNT(*) AS cnt
FROM stock_market.eps_percent_change_sp500
GROUP BY split

-- 2. Verificar training progress
SELECT iteration, training_loss, evaluation_loss
FROM ML.TRAINING_INFO(MODEL `stock_market.direction_model`)
ORDER BY iteration

-- 3. Verificar feature statistics
SELECT * FROM ML.FEATURE_INFO(MODEL `stock_market.direction_model`)

-- 4. Debug specific prediction
SELECT
    symbol, Date, direction AS actual,
    predicted_direction,
    predicted_direction_probs
FROM ML.PREDICT(MODEL `stock_market.direction_model`,
    (SELECT * FROM stock_market.eps_percent_change_sp500 WHERE symbol = 'GOOG' LIMIT 10))
```

### Data Quality - Stock Market

| Problema | Causa | Fix |
|----------|-------|-----|
| **Abrupt price drops** | Stock splits | Filter dates before 2000, add split adjustment |
| **Missing tomorrow_close** | Last day of data | Filter WHERE tomorrow_close IS NOT NULL |
| **Negative normalized_change sempre** | S&P normalization invertida | Check subtraction order |
| **STAY domina labels** | Thresholds muito estreitos | Ajustar de 0.01 para 0.02 ou 0.005 |
| **Symbols disappearing** | Companies deixaram S&P 500 | Use historical S&P 500 list |
| **Irregular dates** | Weekends, holidays | Filter to business days only |

---

## 11. Exemplos de Código Completos

### Exemplo 1: Autoencoder Completo para MNIST

```python
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# 1. Carregar e preparar dados
(x_train, _), (x_test, _) = keras.datasets.mnist.load_data()

# Normalizar para [0, 1]
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Adicionar channel dimension
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)

print(f"Train shape: {x_train.shape}")  # (60000, 28, 28, 1)
print(f"Test shape: {x_test.shape}")    # (10000, 28, 28, 1)

# 2. Construir Encoder
def build_encoder(input_shape=(28, 28, 1), latent_dim=32):
    encoder = keras.Sequential([
        keras.Input(shape=input_shape),
        layers.Conv2D(32, 3, activation="relu", strides=2, padding="same"),
        layers.Conv2D(64, 3, activation="relu", strides=2, padding="same"),
        layers.Flatten(),
        layers.Dense(latent_dim, name="latent"),
    ], name="encoder")
    return encoder

# 3. Construir Decoder
def build_decoder(latent_dim=32):
    decoder = keras.Sequential([
        keras.Input(shape=(latent_dim,)),
        layers.Dense(7 * 7 * 64, activation="relu"),
        layers.Reshape((7, 7, 64)),
        layers.Conv2DTranspose(64, 3, activation="relu", strides=2, padding="same"),
        layers.Conv2DTranspose(32, 3, activation="relu", strides=2, padding="same"),
        layers.Conv2D(1, 3, activation="sigmoid", padding="same"),
    ], name="decoder")
    return decoder

# 4. Construir Autoencoder
latent_dim = 32
encoder = build_encoder(latent_dim=latent_dim)
decoder = build_decoder(latent_dim=latent_dim)
autoencoder = keras.Sequential([encoder, decoder], name="autoencoder")

# 5. Compilar
autoencoder.compile(optimizer="adam", loss="mse", metrics=["mae"])

# 6. Treinar
history = autoencoder.fit(
    x_train, x_train,  # Input = Output!
    validation_data=(x_test, x_test),
    epochs=20,
    batch_size=256,
    shuffle=True
)

# 7. Calcular threshold para anomaly detection
train_predictions = autoencoder.predict(x_train)
train_loss = np.mean(np.abs(x_train - train_predictions), axis=(1,2,3))

sigma = 2
threshold = np.mean(train_loss) + np.std(train_loss) * sigma
print(f"Anomaly threshold: {threshold:.4f}")

# 8. Testar com anomalias
def calculate_loss(model, x):
    reconstructions = model.predict(x)
    return np.mean(np.abs(x - reconstructions), axis=(1,2,3))

# Rotated images
from scipy import ndimage
x_rotated = ndimage.rotate(x_test[:1000], 45, reshape=False, axes=(1,2))
rotated_loss = calculate_loss(autoencoder, x_rotated)
print(f"Rotated anomalies: {np.mean(rotated_loss > threshold):.1%}")

# Inverted images
x_inverted = 1.0 - x_test[:1000]
inverted_loss = calculate_loss(autoencoder, x_inverted)
print(f"Inverted anomalies: {np.mean(inverted_loss > threshold):.1%}")

# 9. Visualizar resultados
def plot_reconstructions(model, x, n=10):
    reconstructions = model.predict(x[:n])
    fig, axes = plt.subplots(2, n, figsize=(20, 4))
    for i in range(n):
        # Original
        axes[0, i].imshow(x[i].squeeze(), cmap='gray')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title("Original", fontsize=16)

        # Reconstructed
        axes[1, i].imshow(reconstructions[i].squeeze(), cmap='gray')
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title("Reconstructed", fontsize=16)
    plt.tight_layout()
    plt.show()

plot_reconstructions(autoencoder, x_test)
plot_reconstructions(autoencoder, x_rotated)
```

### Exemplo 2: Feature Engineering Completo com BigQuery

```sql
-- Pipeline completo de feature engineering para stock prediction

-- PASSO 1: Adicionar tomorrow_close usando LAG
CREATE OR REPLACE TABLE stock_market.step1_with_tomorrow AS
SELECT
    *,
    LAG(Close, 1) OVER (PARTITION BY symbol ORDER BY Date DESC) AS tomorrow_close,
    (LAG(Close, 1) OVER (PARTITION BY symbol ORDER BY Date DESC) - Close) AS tomo_close_m_close
FROM stock_src.price_history
WHERE Close > 0  -- Filtrar preços inválidos
  AND Date >= '2000-01-01';  -- Focar em dados recentes

-- PASSO 2: Criar time-series features
CREATE OR REPLACE TABLE stock_market.step2_with_features AS
SELECT
    *,

    -- Features de 1 semana (5 business days)
    (MIN(Close) OVER w5) / Close AS close_MIN_prior_5_days,
    (MAX(Close) OVER w5) / Close AS close_MAX_prior_5_days,
    (AVG(Close) OVER w5) / Close AS close_AVG_prior_5_days,
    (STDDEV(Close) OVER w5) / Close AS close_STDDEV_prior_5_days,

    -- Features de 1 mês (20 business days)
    (MIN(Close) OVER w20) / Close AS close_MIN_prior_20_days,
    (MAX(Close) OVER w20) / Close AS close_MAX_prior_20_days,
    (AVG(Close) OVER w20) / Close AS close_AVG_prior_20_days,
    (STDDEV(Close) OVER w20) / Close AS close_STDDEV_prior_20_days,

    -- Features de 1 ano (260 business days)
    (MIN(Close) OVER w260) / Close AS close_MIN_prior_260_days,
    (MAX(Close) OVER w260) / Close AS close_MAX_prior_260_days,
    (AVG(Close) OVER w260) / Close AS close_AVG_prior_260_days,
    (STDDEV(Close) OVER w260) / Close AS close_STDDEV_prior_260_days,

    -- Array com valores históricos (para RNN)
    (ARRAY_AGG(Close) OVER w260) AS close_values_prior_260,

    -- Número de dias desde IPO
    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY Date) AS days_on_market

FROM stock_market.step1_with_tomorrow

WINDOW
    w5 AS (PARTITION BY symbol ORDER BY Date ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING),
    w20 AS (PARTITION BY symbol ORDER BY Date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING),
    w260 AS (PARTITION BY symbol ORDER BY Date ROWS BETWEEN 260 PRECEDING AND 1 PRECEDING);

-- PASSO 3: Normalizar com S&P 500
CREATE OR REPLACE TABLE stock_market.step3_normalized AS
WITH
all_changes AS (
    SELECT
        *,
        (tomo_close_m_close / Close) AS scaled_change
    FROM stock_market.step2_with_features
    WHERE days_on_market > 260  -- Garantir 1 ano de histórico
),
sp500_changes AS (
    SELECT
        Date,
        scaled_change AS s_p_scaled_change
    FROM all_changes
    WHERE symbol = 'gspc'
)
SELECT
    a.*,
    b.s_p_scaled_change,
    (a.scaled_change - b.s_p_scaled_change) AS normalized_change
FROM all_changes a
LEFT JOIN sp500_changes b ON a.Date = b.Date;

-- PASSO 4: Criar labels e filtrar S&P 500
CREATE OR REPLACE TABLE stock_market.step4_final AS
SELECT
    a.*,
    CASE
        WHEN normalized_change < -0.01 THEN 'DOWN'
        WHEN normalized_change > 0.01 THEN 'UP'
        ELSE 'STAY'
    END AS direction,
    b.company,
    b.industry
FROM stock_market.step3_normalized a
INNER JOIN stock_src.snp500 b USING (symbol)
INNER JOIN stock_src.eps c ON a.symbol = c.symbol AND a.Date = c.date
WHERE tomorrow_close IS NOT NULL;

-- PASSO 5: Verificar resultado final
SELECT
    COUNT(*) AS total_rows,
    COUNTIF(direction = 'UP') AS up_count,
    COUNTIF(direction = 'DOWN') AS down_count,
    COUNTIF(direction = 'STAY') AS stay_count,
    COUNT(DISTINCT symbol) AS unique_symbols,
    MIN(Date) AS min_date,
    MAX(Date) AS max_date
FROM stock_market.step4_final;

-- Output:
-- total_rows: 16013
-- up_count: 5294
-- down_count: 5078
-- stay_count: 5641
-- unique_symbols: 500
-- min_date: 2000-11-29
-- max_date: 2023-12-31
```

### Exemplo 3: BQML Classification Model Completo

```sql
-- Pipeline completo de modelagem com BQML

-- PASSO 1: Criar splits reproduzíveis
CREATE OR REPLACE VIEW stock_market.data_with_splits AS
SELECT
    *,
    CASE
        WHEN ABS(MOD(FARM_FINGERPRINT(symbol), 15 * 100)) <= 15 * 70 THEN 'train'
        WHEN ABS(MOD(FARM_FINGERPRINT(symbol), 15 * 100)) <= 15 * 85 THEN 'val'
        ELSE 'test'
    END AS split
FROM stock_market.step4_final;

-- Verificar distribuição de splits
SELECT
    split,
    COUNT(*) AS cnt,
    COUNT(*) * 100.0 / SUM(COUNT(*)) OVER() AS percentage
FROM stock_market.data_with_splits
GROUP BY split;

-- PASSO 2: Treinar modelo de classificação
CREATE OR REPLACE MODEL stock_market.direction_classifier
OPTIONS(
    model_type = 'logistic_reg',
    input_label_cols = ['direction'],
    max_iterations = 20,
    learn_rate = 0.1,
    l1_reg = 0.0,
    l2_reg = 0.0
) AS
SELECT
    -- Features
    Open,
    close_MIN_prior_5_days,
    close_MAX_prior_5_days,
    close_AVG_prior_5_days,
    close_STDDEV_prior_5_days,
    close_MIN_prior_20_days,
    close_MAX_prior_20_days,
    close_AVG_prior_20_days,
    close_STDDEV_prior_20_days,
    close_MIN_prior_260_days,
    close_MAX_prior_260_days,
    close_AVG_prior_260_days,
    close_STDDEV_prior_260_days,

    -- Label
    direction
FROM stock_market.data_with_splits
WHERE split = 'train';

-- PASSO 3: Monitorar treinamento
SELECT
    iteration,
    ROUND(training_loss, 4) AS train_loss,
    ROUND(evaluation_loss, 4) AS eval_loss,
    duration_ms
FROM ML.TRAINING_INFO(MODEL `stock_market.direction_classifier`)
ORDER BY iteration;

-- PASSO 4: Avaliar no validation set
SELECT
    *
FROM ML.EVALUATE(
    MODEL `stock_market.direction_classifier`,
    (
        SELECT
            Open,
            close_MIN_prior_5_days, close_MAX_prior_5_days,
            close_AVG_prior_5_days, close_STDDEV_prior_5_days,
            close_MIN_prior_20_days, close_MAX_prior_20_days,
            close_AVG_prior_20_days, close_STDDEV_prior_20_days,
            close_MIN_prior_260_days, close_MAX_prior_260_days,
            close_AVG_prior_260_days, close_STDDEV_prior_260_days,
            direction
        FROM stock_market.data_with_splits
        WHERE split = 'val'
    )
);

-- PASSO 5: Fazer predições
SELECT
    symbol,
    Date,
    direction AS actual_direction,
    predicted_direction,
    predicted_direction_probs,
    normalized_change AS actual_change
FROM ML.PREDICT(
    MODEL `stock_market.direction_classifier`,
    (
        SELECT *
        FROM stock_market.data_with_splits
        WHERE split = 'test'
        LIMIT 100
    )
)
ORDER BY symbol, Date;

-- PASSO 6: Confusion matrix manual
WITH predictions AS (
    SELECT
        direction AS actual,
        predicted_direction AS predicted
    FROM ML.PREDICT(
        MODEL `stock_market.direction_classifier`,
        (SELECT * FROM stock_market.data_with_splits WHERE split = 'test')
    )
)
SELECT
    actual,
    predicted,
    COUNT(*) AS count
FROM predictions
GROUP BY actual, predicted
ORDER BY actual, predicted;

-- PASSO 7: Feature importance
SELECT *
FROM ML.FEATURE_INFO(MODEL `stock_market.direction_classifier`)
ORDER BY importance DESC;
```

---

## 12. Conceitos Avançados

### Variational Autoencoders (VAE)

```python
# VAE adiciona sampling layer no bottleneck para gerar novos dados

class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

# Encoder com sampling
latent_dim = 2
encoder_inputs = keras.Input(shape=(28, 28, 1))
x = layers.Conv2D(32, 3, activation="relu", strides=2, padding="same")(encoder_inputs)
x = layers.Conv2D(64, 3, activation="relu", strides=2, padding="same")(x)
x = layers.Flatten()(x)

z_mean = layers.Dense(latent_dim, name="z_mean")(x)
z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
z = Sampling()([z_mean, z_log_var])

encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

# VAE loss = reconstruction_loss + kl_divergence_loss
def vae_loss(x, x_reconstructed, z_mean, z_log_var):
    reconstruction_loss = tf.reduce_mean(
        tf.reduce_sum(
            keras.losses.binary_crossentropy(x, x_reconstructed), axis=(1, 2)
        )
    )
    kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
    kl_loss = tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))
    return reconstruction_loss + kl_loss
```

### Exponential Moving Average (EMA)

```python
# EMA dá mais peso a observações recentes
def calculate_ema(prices, span=20):
    """Calculate exponential moving average"""
    return prices.ewm(span=span, adjust=False).mean()

# No BigQuery (aproximação)
"""
SELECT
    symbol,
    Date,
    Close,
    -- EMA aproximado usando weighted average
    SUM(Close * POW(0.9, ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY Date DESC)))
        OVER (PARTITION BY symbol ORDER BY Date ROWS BETWEEN 20 PRECEDING AND CURRENT ROW)
    / SUM(POW(0.9, ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY Date DESC)))
        OVER (PARTITION BY symbol ORDER BY Date ROWS BETWEEN 20 PRECEDING AND CURRENT ROW)
    AS ema_20
FROM stock_src.price_history
"""
```

### Bollinger Bands

```python
# Bollinger Bands = Moving Average ± (k * Standard Deviation)
def calculate_bollinger_bands(prices, window=20, k=2):
    """Calculate Bollinger Bands"""
    ma = prices.rolling(window).mean()
    std = prices.rolling(window).std()

    upper_band = ma + (k * std)
    lower_band = ma - (k * std)

    return upper_band, ma, lower_band

# Signals:
# - Price > upper_band → overbought (possível venda)
# - Price < lower_band → oversold (possível compra)
```

### Temporal Convolutional Networks (TCN)

```python
# TCN: alternativa a RNN para sequences, usa convoluções com dilations

def residual_block(x, dilation_rate, nb_filters, kernel_size):
    # Causal convolution com dilation
    prev_x = x
    x = layers.Conv1D(
        filters=nb_filters,
        kernel_size=kernel_size,
        dilation_rate=dilation_rate,
        padding='causal'
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.2)(x)

    # Segunda conv
    x = layers.Conv1D(
        filters=nb_filters,
        kernel_size=kernel_size,
        dilation_rate=dilation_rate,
        padding='causal'
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.2)(x)

    # Residual connection
    if prev_x.shape[-1] != x.shape[-1]:
        prev_x = layers.Conv1D(nb_filters, 1, padding='same')(prev_x)

    return layers.add([prev_x, x])

# TCN model
inputs = keras.Input(shape=(sequence_length, n_features))
x = inputs
for i in range(8):
    x = residual_block(x, dilation_rate=2**i, nb_filters=64, kernel_size=3)
x = layers.GlobalAveragePooling1D()(x)
outputs = layers.Dense(1)(x)

model = keras.Model(inputs, outputs)
```

---

## 13. Recursos e Próximos Passos

### Documentação Oficial

**BigQuery:**
- [BigQuery ML Documentation](https://cloud.google.com/bigquery-ml/docs)
- [BigQuery SQL Reference](https://cloud.google.com/bigquery/docs/reference/standard-sql/query-syntax)
- [Analytic (Window) Functions](https://cloud.google.com/bigquery/docs/reference/standard-sql/analytic-function-concepts)
- [FARM_FINGERPRINT](https://cloud.google.com/bigquery/docs/reference/standard-sql/hash_functions#farm_fingerprint)

**TensorFlow/Keras:**
- [Autoencoders Tutorial](https://www.tensorflow.org/tutorials/generative/autoencoder)
- [Time Series Forecasting](https://www.tensorflow.org/tutorials/structured_data/time_series)
- [Conv2DTranspose Layer](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Conv2DTranspose)

**Vertex AI:**
- [AutoML Tables](https://cloud.google.com/vertex-ai/docs/tabular-data/overview)
- [Vertex AI SDK](https://cloud.google.com/python/docs/reference/aiplatform/latest)

### Papers Importantes

1. **Autoencoders:**
   - "Reducing the Dimensionality of Data with Neural Networks" (Hinton & Salakhutdinov, 2006)
   - "Auto-Encoding Variational Bayes" (Kingma & Welling, 2013)

2. **Anomaly Detection:**
   - "Deep Learning for Anomaly Detection: A Survey" (Chalapathy & Chawla, 2019)

3. **Time Series:**
   - "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling" (Bai et al., 2018)
   - "Attention is All You Need" (Vaswani et al., 2017) - Transformers

4. **Financial Forecasting:**
   - "Financial Trading as a Game: A Deep Reinforcement Learning Approach" (Huang, 2018)

### Datasets para Prática

1. **Time Series:**
   - [Kaggle - Stock Market Dataset](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs)
   - [Yahoo Finance API](https://pypi.org/project/yfinance/)
   - [FRED Economic Data](https://fred.stlouisfed.org/)

2. **Anomaly Detection:**
   - [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
   - [Network Intrusion Detection](https://www.kaggle.com/datasets/sampadab17/network-intrusion-detection)

3. **Image Anomaly Detection:**
   - [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) - Industrial defects
   - [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) - Use 1 class as normal

### Próximos Passos Sugeridos

**Nível Intermediário:**
1. Implementar Variational Autoencoder (VAE)
2. Testar LSTM/GRU para time series prediction
3. Experimentar com diferentes features (RSI, MACD, Bollinger Bands)
4. Adicionar dados externos (notícias, sentimentos, tweets)
5. Implementar ensemble de modelos

**Nível Avançado:**
1. Transformer models para time series (Temporal Fusion Transformer)
2. Reinforcement Learning para trading strategies
3. Multi-task learning (prever direção + magnitude)
4. Online learning (update modelo com novos dados)
5. Explainability com SHAP values

**Deploy e Produção:**
1. Exportar BQML model para Vertex AI Prediction
2. Criar pipeline automatizado (Vertex AI Pipelines)
3. Monitoring de model drift
4. A/B testing de diferentes modelos
5. Real-time prediction com streaming data

### Ferramentas Complementares

**Data Visualization:**
- Looker Studio (integrado com BigQuery)
- Plotly Dash para dashboards interativos
- TensorBoard para visualizar training

**Orchestration:**
- Apache Airflow (Cloud Composer)
- Vertex AI Pipelines
- Cloud Scheduler para jobs periódicos

**Monitoring:**
- Vertex AI Model Monitoring
- Cloud Logging
- Custom metrics com Cloud Monitoring

---

## Resumo Executivo

### O que aprendemos no Dia 6:

**Parte 1 - Autoencoders:**
- Arquitetura encoder-decoder para unsupervised learning
- Bottleneck força compressão e aprendizado de features
- Anomaly detection via reconstruction loss
- Conv2DTranspose para upsampling de imagens

**Parte 2 - Sequence Data:**
- Diferença entre static features e sequential modeling
- Feature engineering com window functions do BigQuery
- LAG function para acessar passado/futuro
- Normalização de labels com índice de mercado
- Temporal split é essencial (nunca random split)

**Parte 3 - BigQuery ML:**
- CREATE MODEL para logistic_reg e linear_reg
- FARM_FINGERPRINT para splits reproduzíveis
- ML.EVALUATE, ML.TRAINING_INFO, ML.PREDICT
- Integração nativa com BigQuery (zero data movement)

**Aplicação Prática:**
- Stock market prediction (classification + regression)
- Features de múltiplas janelas temporais (5d, 20d, 260d)
- Normalização com S&P 500 para isolar performance
- AutoML Tables para automated ML

### Key Takeaways:

1. Autoencoders aprendem representações sem labels
2. Reconstruction loss identifica anomalias
3. Time series requer feature engineering cuidadoso
4. Window functions do BigQuery são poderosas
5. Temporal split previne data leakage
6. BQML simplifica ML em SQL
7. Normalização é crítica para performance
8. Multiple time windows capturam diferentes padrões
9. AutoML automatiza feature engineering e tuning
10. Stock market prediction é classification + regression problem

---

**Total de conceitos cobertos**: Autoencoders, Anomaly Detection, Sequence Data, Time Series, Window Functions, LAG, Feature Engineering, Label Engineering, BigQuery ML, AutoML Tables, Temporal Split, Normalization, Stock Market Prediction

**Notebooks analisados**: 4 notebooks (autoencoder, data exploration, feature engineering, modeling BQML)

**Duração da sessão**: 4 horas (2 partes)

**Instrutores**: Oleksandr Saienko

**Próximo dia**: TBD
