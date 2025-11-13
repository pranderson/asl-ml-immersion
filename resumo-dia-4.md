# Resumo do Dia 4 - ASL ML Immersion

**Data:** 13 de Novembro de 2025

---

## Introdução

O quarto dia do curso focou em dois grandes tópicos essenciais para produção de modelos de Machine Learning: **Treinamento em Escala com Vertex AI** e **Modelos de Imagem com Deep Learning**. A sessão foi dividida entre Concepcion Diaz (primeira parte) e Oleksandr Saienko (segunda parte), cobrindo desde a preparação de dados no BigQuery até a implementação de Redes Neurais Convolucionais (CNNs).

---

## Partes do Dia

### Parte 1: Training at Scale with Vertex AI (Concepcion Diaz)
**Notebook:** `1_training_at_scale_vertex.ipynb`

Foco em treinar modelos em escala usando a infraestrutura do Google Cloud, com dados reais do BigQuery e deployment automático.

### Parte 2: Image Models - Linear Model & Deep Neural Networks (Oleksandr Saienko)
**Notebooks:** `lab_linear.ipynb`, `2_mnist_CNN.ipynb`

Introdução aos modelos de imagem, começando com modelos lineares simples, evoluindo para DNNs e finalmente CNNs para classificação de dígitos manuscritos (dataset MNIST).

---

## 📊 30 Key Takeaways

### Treinamento em Escala

1. O Vertex AI Training Service permite treinar modelos na nuvem sem provisionar/manter servidores manualmente
2. BigQuery pode ser acessado programaticamente do notebook usando o cliente `bigquery.Client()`
3. Para garantir reprodutibilidade, usa-se `FARM_FINGERPRINT()` com módulo para amostragem consistente
4. Dados do BigQuery devem ser exportados para GCS como CSV antes do treinamento em escala
5. O código de treinamento deve ser refatorado em um **Python package** com estrutura específica
6. Existem **duas formas** de trabalhar com Vertex AI: Prebuilt Container + Source Distribution OU Custom Container
7. Na primeira forma, cria-se um pacote de distribuição Python usando `setup.py` e `setuptools`
8. A função `find_packages()` automaticamente inclui todos os arquivos do package
9. Na segunda forma, você cria um `Dockerfile` e constrói uma imagem Docker customizada
10. Imagens Docker customizadas devem ser enviadas para o **Artifact Registry** do GCP

### Feature Engineering para Produção

11. A função `adapt()` do Keras escaneia dados para calcular média/desvio padrão para normalização
12. Feature Engineering inclui: normalização GPS, distância euclidiana, discretização e feature crossing
13. `Discretization` cria "buckets" transformando coordenadas GPS em uma grade sobre o mapa
14. `HashedCrossing` combina features (ex: pickup square + dropoff square) para capturar rotas específicas
15. `Embedding` transforma vetores esparsos (one-hot) em vetores densos que DNNs entendem melhor

### Modelos de Imagem - Fundamentos

16. Para problemas de **multiclasse mutuamente exclusivos**, usa-se **Softmax** na camada final
17. A função de perda apropriada para classificação multiclasse é **Cross Entropy Loss**
18. Cross Entropy penaliza mais o modelo quando previsões erradas têm alta confiança
19. Dataset MNIST: 28x28 pixels, dígitos manuscritos (0-9), já dividido em train/test
20. A camada `Flatten` transforma imagem 2D (28x28) em vetor 1D (784 elementos)

### Deep Neural Networks

21. Um modelo linear simples para MNIST alcança ~90% de acurácia, mas não é suficiente para produção
22. Modelos lineares só funcionam bem para dados **linearmente separáveis**
23. Para padrões não-lineares complexos, é necessário adicionar **camadas ocultas** e **funções de ativação**
24. A função **ReLU** é a mais popular para introduzir transformações não-lineares
25. Em teoria, uma única camada oculta com infinitos neurônios pode aproximar qualquer função

### Regularização e Overfitting

26. **Overfitting** ocorre quando o modelo memoriza ruído ao invés de generalizar padrões
27. **Dropout** é a técnica de regularização mais popular para redes neurais
28. Dropout desativa aleatoriamente neurônios durante **treinamento** (não durante inferência)
29. Se o modelo NÃO apresenta overfitting, provavelmente é muito simples para os dados
30. DNNs com dropout geralmente alcançam ~97% de acurácia no MNIST (vs 90% do modelo linear)

---

## Conceitos Importantes para Memorizar

### 1. Arquitetura do Training at Scale

```
BigQuery (Raw Data)
    ↓
Programmatic Access (Python BigQuery Client)
    ↓
Export to GCS (CSV files)
    ↓
Vertex AI Training Service
    ├─ Method 1: Prebuilt Container + Source Distribution Package
    └─ Method 2: Custom Container (Dockerfile → Artifact Registry)
    ↓
Trained Model saved to GCS
    ↓
Vertex AI Prediction Service (Endpoint for online predictions)
```

**Componentes necessários:**
- **BigQuery:** Armazena dados brutos (milhões de linhas)
- **GCS (Google Cloud Storage):** Armazena CSVs, pacotes Python, modelos treinados
- **Vertex AI Training Service:** Executa o treinamento em escala
- **Artifact Registry:** Armazena imagens Docker customizadas
- **Vertex AI Prediction Service:** Deploy de endpoints para predição

### 2. Estrutura do Python Package para Vertex AI

```
taxifare/
├── setup.py              # Define como empacotar o código
├── Dockerfile           # (Opcional) Para custom containers
└── trainer/
    ├── __init__.py      # Identifica a pasta como package
    ├── model.py         # Código do modelo (funções de ajuda, arquitetura, train_and_evaluate)
    └── task.py          # Define argumentos de linha de comando (argparse)
```

**Fluxo de execução:**
```bash
python -m trainer.task \
  --train_data_path gs://bucket/train*.csv \
  --eval_data_path gs://bucket/valid*.csv \
  --output_dir gs://bucket/output \
  --batch_size 64 \
  --num_examples_to_train_on 500000 \
  --num_evals 100 \
  --nbuckets 10 \
  --lr 0.001 \
  --nnsize "32 8"
```

### 3. Criação de Source Distribution Package

```python
# setup.py
from setuptools import find_packages, setup

setup(
    name="taxifare_trainer",
    version="0.1",
    packages=find_packages(),  # Encontra automaticamente todos os .py
    include_package_data=True,
    description="Taxifare model training application."
)
```

**Comandos:**
```bash
# Criar o pacote de distribuição
cd taxifare
python ./setup.py sdist --formats=gztar

# Copiar para GCS
gsutil cp taxifare/dist/taxifare_trainer-0.1.tar.gz gs://${BUCKET}/taxifare/
```

### 4. Dockerfile para Custom Container

```dockerfile
# Dockerfile
FROM us-docker.pkg.dev/vertex-ai/training/tf-cpu.2-17.py310:latest

COPY . /code
WORKDIR /code

ENTRYPOINT ["python3", "-m", "trainer.task"]
```

**Comandos:**
```bash
# Build da imagem
docker build -f Dockerfile -t IMAGE_URI .

# Push para Artifact Registry
docker push IMAGE_URI
```

### 5. Submeter Training Job com Python SDK

#### Método 1: Prebuilt Container
```python
worker_pool_specs = [{
    "machine_spec": {
        "machine_type": "n1-standard-4",
    },
    "replica_count": 1,
    "python_package_spec": {
        "executor_image_uri": "us-docker.pkg.dev/vertex-ai/training/tf-cpu.2-17.py310:latest",
        "package_uris": [f"gs://{BUCKET}/taxifare/taxifare_trainer-0.1.tar.gz"],
        "python_module": "trainer.task",
        "args": args,  # Lista de argumentos
    },
}]

training_job = aiplatform.CustomJob(
    display_name=f"taxifare_{timestamp}",
    worker_pool_specs=worker_pool_specs,
    staging_bucket=f"gs://{BUCKET}/staging",
)
training_job.submit()
```

#### Método 2: Custom Container
```python
worker_pool_specs = [{
    "machine_spec": {
        "machine_type": "n1-standard-4",
    },
    "replica_count": 1,
    "container_spec": {
        "image_uri": IMAGE_URI,  # Imagem no Artifact Registry
        "args": args,
    },
}]

training_job = aiplatform.CustomJob(
    display_name=f"taxifare_container_{timestamp}",
    worker_pool_specs=worker_pool_specs,
    staging_bucket=f"gs://{BUCKET}/staging",
)
training_job.submit()
```

### 6. BigQuery: Criação de Tabelas e Amostragem

```sql
-- Criar tabela de treinamento (1 milhão de exemplos)
CREATE OR REPLACE TABLE taxifare.feateng_training_data AS
SELECT
    (tolls_amount + fare_amount) AS fare_amount,
    pickup_datetime,
    pickup_longitude AS pickuplon,
    pickup_latitude AS pickuplat,
    dropoff_longitude AS dropofflon,
    dropoff_latitude AS dropofflat,
    passenger_count*1.0 AS passengers,
    'unused' AS key
FROM `nyc-tlc.yellow.trips`
WHERE ABS(MOD(FARM_FINGERPRINT(CAST(pickup_datetime AS STRING)), 1000)) = 1
  AND trip_distance > 0
  AND fare_amount >= 2.5
  -- Filtros de coordenadas válidas
ORDER BY FARM_FINGERPRINT(TO_JSON_STRING(ny_taxi_trips))
```

**Exportar para GCS:**
```bash
bq --location=US extract \
   --destination_format CSV \
   --field_delimiter "," \
   --noprint_header \
   taxifare.feateng_training_data \
   gs://${BUCKET}/taxifare/data/taxi-train-*.csv
```

### 7. Feature Engineering no model.py

```python
def parse_csv(row):
    """Parse linha CSV: separa label das features"""
    ds = tf.strings.split(row, ",")
    label = tf.strings.to_number(ds[0])  # fare_amount
    feature = tf.strings.to_number(ds[2:6])  # lon/lat pickup/dropoff
    return (feature[0], feature[1], feature[2], feature[3]), label

def create_dataset(pattern, batch_size, num_repeat, mode="eval"):
    """Cria pipeline de dados eficiente com tf.data"""
    ds = tf.data.Dataset.list_files(pattern)
    ds = ds.flat_map(tf.data.TextLineDataset)
    ds = ds.map(parse_csv)
    if mode == "train":
        ds = ds.shuffle(buffer_size=1000)
    ds = ds.repeat(num_repeat).batch(batch_size, drop_remainder=True)
    return ds

def adapt_normalize(train_data_path):
    """Calcula média e desvio padrão para normalização"""
    ds = tf.data.Dataset.list_files(train_data_path)
    ds = ds.flat_map(tf.data.TextLineDataset)
    lat_lon_ds = ds.map(parse_lat_lon).batch(10000)

    lat_scaler = keras.layers.Normalization(axis=None)
    lon_scaler = keras.layers.Normalization(axis=None)

    lat_values, lon_values = next(iter(lat_lon_ds))
    lat_scaler.adapt(lat_values)
    lon_scaler.adapt(lon_values)

    return lat_scaler, lon_scaler

def transform(inputs, nbuckets, normalizers):
    """Feature engineering completo"""
    lat_scaler, lon_scaler = normalizers

    # 1. Normalização
    scaled_plon = lon_scaler(inputs["pickup_longitude"])
    scaled_plat = lat_scaler(inputs["pickup_latitude"])
    # ... (idem para dropoff)

    # 2. Feature nova: distância euclidiana
    euclidean_distance = Lambda(euclidean, name="euclidean")(
        [scaled_plon, scaled_plat, scaled_dlon, scaled_dlat]
    )

    # 3. Discretização (criar buckets)
    latbuckets = np.linspace(start=-5, stop=5, num=nbuckets).tolist()
    plon = Discretization(lonbuckets, name="plon_bkt")(scaled_plon)
    plat = Discretization(latbuckets, name="plat_bkt")(scaled_plat)
    # ... (idem para dropoff)

    # 4. Feature Crossing
    p_fc = HashedCrossing(num_bins=(nbuckets + 1) ** 2, name="p_fc")((plon, plat))
    d_fc = HashedCrossing(num_bins=(nbuckets + 1) ** 2, name="d_fc")((dlon, dlat))
    pd_fc = HashedCrossing(num_bins=(nbuckets + 1) ** 4, name="pd_fc")((p_fc, d_fc))

    # 5. Embedding (sparse → dense)
    pd_embed = Flatten()(
        Embedding(input_dim=(nbuckets + 1) ** 4, output_dim=10, name="pd_embed")(pd_fc)
    )

    # 6. Concatenar tudo
    transformed = Concatenate()([
        scaled_plon, scaled_dlon, scaled_plat, scaled_dlat,
        euclidean_distance,
        pd_embed
    ])

    return transformed

def build_dnn_model(nbuckets, nnsize, lr, normalizers):
    """Construir modelo com Functional API"""
    INPUT_COLS = ["pickup_longitude", "pickup_latitude",
                  "dropoff_longitude", "dropoff_latitude"]

    inputs = {
        colname: Input(name=colname, shape=(1,), dtype="float32")
        for colname in INPUT_COLS
    }

    # Feature engineering
    x = transform(inputs, nbuckets, normalizers)

    # Camadas densas
    for layer, nodes in enumerate(nnsize):
        x = Dense(nodes, activation="relu", name=f"h{layer}")(x)

    output = Dense(1, name="fare")(x)

    model = keras.Model(inputs=list(inputs.values()), outputs=output)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="mse",
        metrics=[RootMeanSquaredError()]
    )

    return model
```

### 8. Modelos de Imagem - Classificação Multiclasse

**Dataset MNIST:**
- 28x28 pixels (grayscale, 0-255)
- 10 classes (dígitos 0-9)
- ~60k imagens de treino, ~10k teste
- Já incluído no TensorFlow

**Problema:** Multiclasse mutuamente exclusivo (cada imagem é 1 único dígito)

**Solução:**
- **Função de ativação final:** Softmax
- **Loss function:** Cross Entropy
- **Métrica:** Accuracy

### 9. Modelo Linear Simples para Imagens

```python
from keras import layers, models

def create_linear_model():
    """Modelo linear: Flatten → Dense(10, softmax)"""
    model = models.Sequential([
        layers.Input(shape=(28, 28)),  # Opcional: para visualizar summary
        layers.Flatten(input_shape=(28, 28)),  # 28*28 = 784
        layers.Dense(10),  # 10 classes, linear por padrão
        layers.Activation('softmax')  # Converte logits em probabilidades
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',  # Para one-hot encoding
        metrics=['accuracy']
    )

    return model

# Parâmetros totais: 784*10 + 10 = 7,850
```

**Pré-processamento:**
```python
# Carregar dados
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalizar pixels: 0-255 → 0-1
x_train = x_train / 255.0
x_test = x_test / 255.0

# One-hot encoding dos labels
y_train = tf.keras.utils.to_categorical(y_train, num_classes=10)
y_test = tf.keras.utils.to_categorical(y_test, num_classes=10)
```

**Resultado esperado:** ~90% de acurácia

**Visualização dos pesos:**
```python
# Cada classe tem 784 pesos (um por pixel)
weights = model.layers[1].get_weights()[0]  # Shape: (784, 10)

# Visualizar pesos da classe 1
weights_class_1 = weights[:, 1].reshape(28, 28)
plt.imshow(weights_class_1, cmap='RdBu')
```

Os pesos funcionam como uma **máscara**: valores positivos amplificam sinal em áreas prováveis, valores negativos suprimem áreas improváveis.

### 10. Deep Neural Network (DNN) para Imagens

```python
def create_dnn_model():
    """DNN: Flatten → Dense(64, relu) → Dropout → Dense(64, relu) → Dense(10, softmax)"""
    model = models.Sequential([
        layers.Input(shape=(28, 28)),
        layers.Flatten(input_shape=(28, 28)),

        # Camada oculta 1
        layers.Dense(64, activation='relu'),

        # Dropout para regularização
        layers.Dropout(0.2),  # 20% dos neurônios desativados durante treinamento

        # Camada oculta 2
        layers.Dense(64, activation='relu'),

        # Camada de saída
        layers.Dense(10),
        layers.Activation('softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model
```

**Resultado esperado:** ~97% de acurácia (melhoria de 7% sobre modelo linear!)

### 11. Por que DNNs são Necessárias?

**Problema dos modelos lineares:**
- Apenas funcionam para dados **linearmente separáveis**
- Para padrões complexos (círculos, espirais), falham completamente

**Solução: Adicionar não-linearidade**

1. **Sem função de ativação:** Múltiplas camadas lineares = ainda linear
   ```
   Linear → Linear → Linear = Linear (inútil!)
   ```

2. **Com ReLU:** Camadas capturam padrões não-lineares
   ```
   Linear → ReLU → Linear → ReLU = Não-linear (útil!)
   ```

**Como DNNs aprendem:**
- **Primeira camada:** Captura padrões simples (linhas, bordas)
- **Camadas intermediárias:** Combina padrões simples em padrões complexos
- **Última camada:** Combina padrões complexos para decisão final

Isso é **feature engineering automático**!

### 12. Dropout - Técnica de Regularização

**O que é Overfitting?**
- Modelo memoriza dados de treino (incluindo ruído)
- Alta acurácia no treino, baixa na validação
- Modelo muito complexo para os dados

**Dropout como solução:**
```python
layers.Dropout(0.2)  # Desativa 20% dos neurônios aleatoriamente
```

**Como funciona:**
- **Durante treinamento:** Neurônios aleatórios são "desligados" a cada batch
- **Durante inferência:** Todos os neurônios ativos, pesos ajustados automaticamente

**Benefícios:**
- Força a rede a não depender de neurônios específicos
- Cria "ensemble" de sub-redes dentro da rede principal
- Melhora generalização

**Regra de ouro:** Sempre use dropout em DNNs!

### 13. Cross Entropy Loss - Detalhes

**Fórmula:**
```
Loss = -Σ y_true * log(y_pred)
```

Onde:
- `y_true`: One-hot encoding do label real (ex: [0, 0, 0, 1, 0, 0, 0, 0, 0, 0] para classe 3)
- `y_pred`: Probabilidades do modelo (ex: [0.1, 0.05, 0.05, 0.7, 0.05, 0.02, 0.01, 0.01, 0.005, 0.005])

**Exemplo 1: Predição correta com alta confiança**
- Real: classe 3 (y_true = [0,0,0,1,0,0,0,0,0,0])
- Predito: classe 3 com 90% (y_pred[3] = 0.9)
- Loss = -log(0.9) = 0.105 (baixo, bom!)

**Exemplo 2: Predição errada com alta confiança**
- Real: classe 3
- Predito: classe 5 com 90% (y_pred[5] = 0.9, y_pred[3] = 0.05)
- Loss = -log(0.05) = 2.996 (alto, ruim!)

**Por que usar logaritmo?**
- Penaliza mais quando o modelo está **confiante E errado**
- Predição errada com 90% de confiança → loss muito maior
- Predição errada com 10% de confiança → loss menor (modelo já estava incerto)

### 14. Softmax - Detalhes

**Fórmula:**
```
softmax(z_i) = exp(z_i) / Σ exp(z_j)  para j = 0 até 9
```

**Entrada:** Logits (valores brutos da camada Dense)
```
z = [-2.1, 0.5, 3.2, 1.0, -0.8, 0.2, -1.5, 2.1, 0.9, -0.5]
```

**Saída:** Probabilidades (soma = 1.0)
```
probs = [0.01, 0.05, 0.72, 0.08, 0.01, 0.04, 0.01, 0.25, 0.07, 0.02]
```

**Propriedades:**
- Sempre positivo
- Soma = 1.0
- Valor maior → probabilidade maior
- Diferenciável (pode usar backpropagation)

**Classe predita:** `argmax(probs)` = classe 2 (índice com maior probabilidade)

---

## Comparações Importantes

### 1. Prebuilt Container vs Custom Container

| Aspecto | Prebuilt Container | Custom Container |
|---------|-------------------|------------------|
| **O que fornecer** | Pacote Python (`.tar.gz`) | Imagem Docker completa |
| **Onde armazenar** | Google Cloud Storage | Artifact Registry |
| **Quem cria o container** | Vertex AI automaticamente | Você manualmente |
| **Flexibilidade** | Limitada às imagens pré-construídas | Total (qualquer dependência) |
| **Complexidade** | Mais simples | Mais complexo |
| **Uso ideal** | Código Python puro com deps padrão | Deps customizadas, frameworks específicos |
| **Exemplo de imagem base** | `us-docker.pkg.dev/vertex-ai/training/tf-cpu.2-17.py310:latest` | Qualquer imagem Docker |

### 2. Categorical Crossentropy vs Sparse Categorical Crossentropy

| Aspecto | Categorical Crossentropy | Sparse Categorical Crossentropy |
|---------|-------------------------|--------------------------------|
| **Formato do label** | One-hot encoded (ex: [0,0,1,0,0]) | Inteiro (ex: 2) |
| **Exemplo y_train** | `[[0,0,1], [1,0,0], [0,1,0]]` | `[2, 0, 1]` |
| **Quando usar** | Labels já one-hot encoded | Labels são inteiros (mais eficiente) |
| **Memória** | Mais (n_samples × n_classes) | Menos (n_samples) |
| **Performance** | Igual após processar | Igual |
| **Transformação necessária** | `to_categorical(y, num_classes)` | Nenhuma |

### 3. Model.fit() vs Model.evaluate() vs Model.predict()

| Método | Propósito | Dados de entrada | Retorno | Quando usar |
|--------|-----------|------------------|---------|-------------|
| `model.fit()` | **Treinar** o modelo | X_train, y_train | History (loss, accuracy por época) | Durante treinamento |
| `model.evaluate()` | **Avaliar** performance | X_test, y_test | Loss e métricas finais | Após treino, para ver score final |
| `model.predict()` | **Fazer predições** | X_new | Probabilidades (ou classes) | Em produção, para novos dados |

**Exemplo:**
```python
# 1. Treinar
history = model.fit(X_train, y_train, epochs=10, validation_data=(X_val, y_val))

# 2. Avaliar
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"Test accuracy: {test_acc}")

# 3. Prever em novos dados
new_images = [...]  # Imagens nunca vistas
predictions = model.predict(new_images)  # Shape: (n_images, 10)
predicted_classes = np.argmax(predictions, axis=1)
```

### 4. Modelo Linear vs Deep Neural Network

| Aspecto | Modelo Linear | Deep Neural Network |
|---------|---------------|---------------------|
| **Arquitetura** | Flatten → Dense(10, softmax) | Flatten → Dense(64, relu) → Dropout → Dense(64, relu) → Dense(10, softmax) |
| **Parâmetros (MNIST)** | 7,850 | ~52,000 |
| **Acurácia (MNIST)** | ~90% | ~97% |
| **Padrões que captura** | Apenas lineares | Não-lineares complexos |
| **Função de ativação** | Nenhuma (linear) | ReLU |
| **Velocidade de treino** | Mais rápido | Mais lento |
| **Risco de overfitting** | Baixo (underfitting) | Alto (precisa regularização) |
| **Interpretabilidade** | Alta (visualizar pesos) | Baixa (caixa preta) |
| **Uso ideal** | Problemas simples, baseline | Problemas complexos, produção |

### 5. tf.data API Local vs BigQuery

| Aspecto | tf.data Local (CSV) | BigQuery + tf.data |
|---------|--------------------|--------------------|
| **Fonte de dados** | Arquivos locais/GCS | Tabelas BigQuery |
| **Tamanho dos dados** | Pequeno/Médio | Grande (milhões/bilhões) |
| **Acesso** | `tf.data.TextLineDataset` | Query SQL → Export → TextLineDataset |
| **Reprodutibilidade** | Ordem dos arquivos | `FARM_FINGERPRINT()` + MOD |
| **Feature Engineering** | No código Python | Parte no SQL, parte no Python |
| **Custo** | Apenas storage | Storage + BigQuery query cost |
| **Caso de uso** | Experimentação, notebooks | Produção, dados corporativos |

---

## Checklist de Implementação

### Training at Scale com Vertex AI

- [ ] **Preparar dados no BigQuery**
  - [ ] Criar dataset no BigQuery: `bq.create_dataset()`
  - [ ] Criar tabelas de treino/validação com queries SQL
  - [ ] Usar `FARM_FINGERPRINT()` para reprodutibilidade
  - [ ] Aplicar filtros de qualidade nos dados
  - [ ] Exportar tabelas para GCS como CSV: `bq extract`

- [ ] **Refatorar código em Python Package**
  - [ ] Criar estrutura: `trainer/__init__.py`, `trainer/model.py`, `trainer/task.py`
  - [ ] Implementar `parse_csv()` e `create_dataset()` no `model.py`
  - [ ] Implementar `adapt_normalize()` para calcular estatísticas
  - [ ] Implementar `transform()` com feature engineering completo
  - [ ] Implementar `build_dnn_model()` com Functional API
  - [ ] Implementar `train_and_evaluate()` como função principal
  - [ ] Definir argumentos com `argparse` no `task.py`
  - [ ] Testar localmente: `python -m trainer.task --args`

- [ ] **Método 1: Prebuilt Container**
  - [ ] Criar `setup.py` com `find_packages()`
  - [ ] Gerar source distribution: `python setup.py sdist --formats=gztar`
  - [ ] Copiar `.tar.gz` para GCS: `gsutil cp`
  - [ ] Criar `worker_pool_specs` com `python_package_spec`
  - [ ] Especificar `executor_image_uri` (imagem prebuilt)
  - [ ] Submeter job: `aiplatform.CustomJob().submit()`

- [ ] **Método 2: Custom Container**
  - [ ] Criar `Dockerfile` com imagem base TensorFlow
  - [ ] Copiar código e definir `ENTRYPOINT`
  - [ ] Autenticar Docker: `gcloud auth print-access-token | docker login`
  - [ ] Build da imagem: `docker build -t IMAGE_URI`
  - [ ] Push para Artifact Registry: `docker push IMAGE_URI`
  - [ ] Criar `worker_pool_specs` com `container_spec`
  - [ ] Submeter job: `aiplatform.CustomJob().submit()`

- [ ] **Monitorar e validar**
  - [ ] Verificar job no console: Vertex AI → Training → Custom Jobs
  - [ ] Conferir logs de treinamento
  - [ ] (Opcional) Visualizar TensorBoard: `%tensorboard --logdir`
  - [ ] Verificar modelo salvo no GCS
  - [ ] Testar modelo localmente antes de deploy

### Modelos de Imagem - Linear e DNN

- [ ] **Preparar dados MNIST**
  - [ ] Carregar: `tf.keras.datasets.mnist.load_data()`
  - [ ] Normalizar pixels: `x / 255.0`
  - [ ] One-hot encoding: `to_categorical(y, 10)`
  - [ ] Criar datasets com `tf.data`: batch, shuffle, repeat

- [ ] **Implementar Modelo Linear**
  - [ ] Adicionar camada `Flatten()`
  - [ ] Adicionar `Dense(10)` sem activation (linear por padrão)
  - [ ] Adicionar `Activation('softmax')`
  - [ ] Compilar com `loss='categorical_crossentropy'`
  - [ ] Treinar e avaliar: esperar ~90% accuracy

- [ ] **Implementar Deep Neural Network**
  - [ ] Adicionar camada `Flatten()`
  - [ ] Adicionar `Dense(64, activation='relu')`
  - [ ] Adicionar `Dropout(0.2)`
  - [ ] Adicionar outra `Dense(64, activation='relu')`
  - [ ] Adicionar `Dense(10, activation='softmax')`
  - [ ] Treinar e avaliar: esperar ~97% accuracy

- [ ] **Validar e Analisar**
  - [ ] Plotar history: loss e accuracy vs epochs
  - [ ] Visualizar pesos do modelo linear
  - [ ] Testar em exemplos individuais
  - [ ] Analisar exemplos mal classificados
  - [ ] Salvar modelo: `model.save()` ou `model.export()`

---

## Próximos Passos

1. **Hyper Parameter Tuning com Vertex AI** (pendente - será coberto por Concepcion)
2. **Convolutional Neural Networks (CNNs)** - Lab `2_mnist_CNN.ipynb`
3. **Modelos de Séries Temporais**
4. **Modelos de Texto/NLP**
5. **Detecção de Objetos** (YOLO, VLM) - possível adição ao conteúdo

---

## Recursos Adicionais

### Documentação Oficial

- [Vertex AI Training Service](https://cloud.google.com/vertex-ai/docs/training/overview)
- [Custom Jobs Python SDK](https://cloud.google.com/python/docs/reference/aiplatform/latest/google.cloud.aiplatform.CustomJob)
- [Prebuilt Training Containers](https://cloud.google.com/vertex-ai/docs/training/pre-built-containers)
- [BigQuery Client Library](https://cloud.google.com/python/docs/reference/bigquery/latest)
- [Keras API Reference](https://keras.io/api/)
- [TensorFlow Datasets](https://www.tensorflow.org/datasets)

### Tutoriais e Exemplos

- [Training with Custom Containers](https://cloud.google.com/vertex-ai/docs/training/create-custom-container)
- [MNIST Tutorial - TensorFlow](https://www.tensorflow.org/datasets/catalog/mnist)
- [Dropout Original Paper](https://jmlr.org/papers/v15/srivastava14a.html)
- [TensorFlow Playground](http://playground.tensorflow.org/) - visualização interativa de redes neurais

### Comandos Úteis

```bash
# BigQuery
bq --location=US extract --destination_format CSV taxifare.table gs://bucket/output*.csv

# GCS
gsutil ls -l gs://bucket/path
gsutil cp local_file gs://bucket/
gsutil rm -rf gs://bucket/path

# Docker
docker build -t IMAGE_URI -f Dockerfile .
docker push IMAGE_URI
docker images  # Listar imagens locais

# Vertex AI (gcloud)
gcloud ai custom-jobs create --region=us-central1 --display-name=JOB_NAME --worker-pool-spec=...

# Artifact Registry
gcloud artifacts repositories list --location=us-central1
gcloud auth print-access-token | docker login -u oauth2accesstoken --password-stdin https://us-docker.pkg.dev
```

---

## Debugging e Troubleshooting

### Problema 1: "TensorBoard not found" no Workbench

**Causa:** Nova versão do Workbench (v135+) tem bugs com TensorBoard e metadata

**Solução temporária:**
```python
# No notebook
%load_ext tensorboard
%tensorboard --logdir gs://bucket/logs --port 8000
```

**Solução permanente:** Usar versão v134 do Workbench

### Problema 2: Training Job fica "Pending" por muito tempo

**Causas possíveis:**
- Recursos não disponíveis na região
- Quota excedida
- Imagem Docker muito grande

**Diagnóstico:**
```bash
# Ver logs do job
gcloud ai custom-jobs describe JOB_ID --region=us-central1
```

**Soluções:**
- Trocar para região com mais recursos (us-central1, us-west1)
- Solicitar aumento de quota
- Otimizar imagem Docker (multi-stage build)

### Problema 3: "Package not found" no Prebuilt Container

**Causa:** Pacote `.tar.gz` não está no formato correto ou não está acessível

**Diagnóstico:**
```bash
# Verificar se arquivo existe
gsutil ls gs://bucket/taxifare/*.tar.gz

# Baixar e inspecionar
gsutil cp gs://bucket/taxifare/package.tar.gz .
tar -tzf package.tar.gz
```

**Solução:**
- Recriar package: `python setup.py sdist --formats=gztar`
- Verificar que `setup.py` está correto
- Garantir que `find_packages()` encontra todos os arquivos

### Problema 4: Import Error no trainer.task

**Causa:** Estrutura do package está incorreta ou `__init__.py` ausente

**Diagnóstico:**
```bash
# Verificar estrutura
tree trainer/

# Deve ser:
# trainer/
# ├── __init__.py
# ├── model.py
# └── task.py
```

**Solução:**
- Criar arquivo vazio `trainer/__init__.py`
- Garantir que está executando da pasta correta
- Testar import localmente: `python -c "from trainer import model"`

### Problema 5: Model accuracy não melhora (stuck em ~10%)

**Causas possíveis:**
- Labels não estão one-hot encoded (usando categorical_crossentropy)
- Pixels não normalizados (0-255 ao invés de 0-1)
- Learning rate muito alto/baixo
- Bug no código de preparação de dados

**Diagnóstico:**
```python
# Verificar shape dos dados
print("X_train shape:", X_train.shape)  # Deve ser (n, 28, 28)
print("y_train shape:", y_train.shape)  # Deve ser (n, 10) se one-hot

# Verificar range dos pixels
print("X min/max:", X_train.min(), X_train.max())  # Deve ser 0.0 a 1.0

# Verificar labels
print("y_train sample:", y_train[0])  # Deve ser one-hot [0,0,1,0,...]
```

**Soluções:**
- Aplicar normalização: `X = X / 255.0`
- Usar `to_categorical()` nos labels
- Ajustar learning rate: `optimizer=keras.optimizers.Adam(learning_rate=0.001)`

### Problema 6: Overfitting (train acc >> val acc)

**Sinais:**
- Training accuracy ~99%, validation accuracy ~85%
- Loss de treino diminui, mas loss de validação aumenta

**Soluções:**
1. Adicionar Dropout: `layers.Dropout(0.3)`
2. Usar regularização L2: `layers.Dense(64, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001))`
3. Early stopping:
```python
early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3)
model.fit(..., callbacks=[early_stop])
```
4. Aumentar dados de treino
5. Simplificar modelo (menos camadas/neurônios)

### Problema 7: Cross Entropy Loss = NaN

**Causa:** Valores numéricos instáveis (log de 0, infinito)

**Solução:**
```python
# Usar epsilon para estabilidade numérica
model.compile(
    loss=tf.keras.losses.CategoricalCrossentropy(from_logits=False),
    # Ou usar logits diretamente (sem softmax na última camada)
    # loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True)
)
```

### Problema 8: Docker build falha com "permission denied"

**Causa:** Docker não autorizado para Artifact Registry

**Solução:**
```bash
# Reautenticar
gcloud auth configure-docker us-docker.pkg.dev

# Ou usar token de acesso
gcloud auth print-access-token | docker login -u oauth2accesstoken --password-stdin https://us-docker.pkg.dev
```

### Problema 9: BigQuery query timeout

**Causa:** Tabela original muito grande (70 milhões de linhas)

**Solução:**
- Usar `LIMIT` para testar query primeiro
- Otimizar filtros (usar particionamento se disponível)
- Aumentar quota de BigQuery
- Exportar em múltiplos arquivos: `taxi-train-*.csv`

### Problema 10: Modelo demora muito para treinar localmente

**Causa:** Treino de DNN em CPU é lento

**Soluções:**
- Reduzir dados: `num_examples_to_train_on=1000` para testes
- Reduzir epochs: `epochs=3`
- Usar GPU local se disponível
- Pular teste local e ir direto para Vertex AI (cloud tem GPUs/TPUs)

---

## Observações Finais

### Diferenças entre Métodos de Deployment

**Prebuilt Container (Método 1):**
- ✅ Mais simples
- ✅ Menos configuração
- ❌ Menos flexível
- **Use quando:** Código Python puro, dependências padrão

**Custom Container (Método 2):**
- ✅ Flexibilidade total
- ✅ Controle de dependências
- ❌ Mais complexo
- **Use quando:** Deps customizadas, bibliotecas específicas, otimizações

**Preferência dos instrutores:** Método 2 (Custom Container)

### Progressão de Modelos de Imagem

```
Modelo Linear (90%)
    → DNN (97%)
        → CNN (~99%) [próximo lab]
            → Transfer Learning (99%+) [futuro]
```

Cada etapa adiciona capacidade de capturar padrões mais complexos.

### Boas Práticas de Feature Engineering

1. **Sempre normalizar** coordenadas/features numéricas
2. **Usar `adapt()`** para calcular estatísticas dos dados de treino
3. **Feature crossing** captura interações complexas
4. **Embeddings** transformam sparse em dense (mais eficiente)
5. **Testar localmente** antes de escalar para Vertex AI

### Tempo de Execução Esperado

- **Training job no Vertex AI:** 18-22 minutos (depende dos recursos)
- **Modelo linear MNIST:** 2-3 minutos localmente
- **DNN MNIST:** 5-10 minutos localmente
- **BigQuery export:** 1-2 minutos para ~1M linhas

---

**Nota:** Este resumo cobre aproximadamente 4 horas de conteúdo do dia 4. Algumas partes sobre CNNs foram introduzidas mas serão aprofundadas nos próximos dias.
