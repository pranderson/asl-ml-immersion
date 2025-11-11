# 📝 Resumo Completo - Dia 2: Dataset API, Keras APIs & Classificação

## 🎯 Visão Geral do Dia 2

No segundo dia do curso ASL ML Immersion, aprofundamos o conhecimento em pipelines de dados eficientes com `tf.data`, exploramos as diferenças entre Sequential API e Functional API do Keras, e implementamos modelos de classificação binária e multiclasse em projetos práticos.

**Notebooks estudados:**
1. [2_dataset_api.ipynb](dia-2/2_dataset_api.ipynb) - Pipelines de dados com tf.data
2. [Conchita_Classify_Diabetes_Using_ANNs_Solution.ipynb](dia-2/Conchita_Classify_Diabetes_Using_ANNs_Solution.ipynb) - Classificação binária (Diabetes)
3. [Conchita_FunctionalAPI_and_SequentialAPI.ipynb](dia-2/Conchita_FunctionalAPI_and_SequentialAPI.ipynb) - Comparação de APIs
4. [Final_Conchita_fashion_mnist_multiclass.ipynb](dia-2/Final_Conchita_fashion_mnist_multiclass.ipynb) - Classificação multiclasse (Fashion MNIST)

---

## 📚 PARTE 1: Dataset API - tf.data (Notebook Oficial)

### 1. Introdução ao tf.data

#### O que é tf.data?
- **Conceito**: Sistema otimizado para criar pipelines de dados escaláveis e eficientes
- **Compatibilidade**: Funciona com TensorFlow, JAX e PyTorch
- **Vantagem**: Processa dados em paralelo enquanto o modelo treina

#### Por que usar tf.data?
- ✅ **Performance**: Otimizações automáticas de I/O
- ✅ **Escalabilidade**: Funciona desde pequenos datasets em memória até terabytes em disco
- ✅ **Flexibilidade**: APIs de alto e baixo nível
- ✅ **Pipeline**: Batching, shuffling, prefetching automáticos

### 2. Carregando Dados da Memória

#### Criando Dataset com from_tensor_slices
```python
X = tf.constant(range(10), dtype=tf.float32)
Y = 2 * X + 10

# Criar dataset
dataset = tf.data.Dataset.from_tensor_slices((X, Y))
```

#### Batching e Repeat
```python
def create_dataset(X, Y, epochs, batch_size):
    dataset = tf.data.Dataset.from_tensor_slices((X, Y))
    dataset = dataset.repeat(epochs)  # Repetir por N epochs
    dataset = dataset.batch(batch_size, drop_remainder=True)
    return dataset
```

**Parâmetros importantes:**
- **`repeat(epochs)`**: Itera N vezes sobre o dataset
- **`batch(size, drop_remainder=True)`**: Agrupa em batches
  - `drop_remainder=True`: Descarta último batch se incompleto
  - `drop_remainder=False`: Mantém último batch (pode ter menos elementos)

#### Iterando sobre Dataset
```python
BATCH_SIZE = 3
EPOCHS = 2
dataset = create_dataset(X, Y, epochs=EPOCHS, batch_size=BATCH_SIZE)

for i, (x, y) in enumerate(dataset):
    print(f"Batch {i}: x={x.numpy()}, y={y.numpy()}")
```

### 3. Carregando Dados do Disco

#### TextLineDataset - Low-level API
```python
# Ler CSV linha por linha
ds = tf.data.TextLineDataset("taxi-train.csv")

# Pular header
ds = ds.skip(1)

# Cada elemento é uma string com valores separados por vírgula
```

#### Transformando Features com .map()

**Função de parsing:**
```python
def parse_csv(row):
    columns = tf.strings.split(row, ",")

    # Label: fare_amount (primeira coluna)
    label = tf.strings.to_number(columns[0])

    # Features: pickup/dropoff lon/lat (colunas 2-6)
    features = tf.strings.to_number(columns[2:6])

    return features, label
```

**Aplicar transformação:**
```python
ds = tf.data.TextLineDataset("taxi-train.csv").skip(1)
ds = ds.map(parse_csv)

for features, label in ds.take(2):
    print(f"Features: {features.numpy()}")
    print(f"Label: {label.numpy()}")
```

### 4. Pipeline Completo de Dados

#### Estrutura Recomendada
```python
def create_dataset(pattern, batch_size, mode="eval"):
    # 1. Ler dados
    ds = tf.data.TextLineDataset(pattern).skip(1)

    # 2. Parsear e repetir
    ds = ds.map(parse_csv).repeat()

    # 3. Shuffle (apenas para treino)
    if mode == "train":
        ds = ds.shuffle(buffer_size=1000)

    # 4. Batch
    ds = ds.batch(batch_size, drop_remainder=True)

    return ds
```

**Ordem recomendada das operações:**
1. **Read** → `TextLineDataset`
2. **Map** → Parse e transformações
3. **Repeat** → Iterar múltiplas epochs
4. **Shuffle** → Embaralhar (apenas treino)
5. **Batch** → Agrupar em lotes

### 5. Otimização de Performance com tf.data

#### Problema 1: Bottleneck em Map (Preprocessing Pesado)

**Cenário:**
```python
def heavy_parse_csv(row):
    # Parse normal
    columns = tf.strings.split(row, ",")
    label = tf.strings.to_number(columns[0])
    features = tf.strings.to_number(columns[2:6])

    # Operação pesada simulada
    tf.py_function(lambda: time.sleep(0.001), [], ())

    return features, label
```

**Solução 1: Paralelizar Map**
```python
ds = ds.map(heavy_parse_csv, num_parallel_calls=tf.data.AUTOTUNE)
```

- **`num_parallel_calls`**: Número de threads para processar em paralelo
- **`tf.data.AUTOTUNE`**: TensorFlow escolhe automaticamente

**Resultado:** Speedup de ~4x (de 21s para 5s no exemplo)

**Solução 2: Vetorizar Map**
```python
def heavy_parse_csv_batch(rows):
    # Processa batch inteiro de uma vez
    columns = tf.strings.split(rows, ",").to_tensor()
    label = tf.strings.to_number(columns[:, 0])
    features = tf.strings.to_number(columns[:, 2:6])

    tf.py_function(lambda: time.sleep(0.001), [], ())

    return features, label

# Batch ANTES do map
ds = ds.batch(batch_size)
ds = ds.map(heavy_parse_csv_batch, num_parallel_calls=tf.data.AUTOTUNE)
```

**Resultado:** Speedup de ~16x (de 21s para 1.3s no exemplo)

#### Problema 2: Bottleneck em I/O (Leitura de Dados)

**Cenário:**
- Dados remotos (Google Cloud Storage)
- Múltiplos arquivos sharded
- Latência na leitura

**Solução 1: Cache**
```python
ds = tf.data.TextLineDataset("file.csv")
ds = ds.cache()  # Cache em memória após primeira leitura
ds = ds.repeat(20)
```

**Resultado:** Speedup de ~14x (de 42s para 3s no exemplo)

**⚠️ Cuidado:**
- Cache consome memória RAM
- Não use para datasets muito grandes (TB scale)
- Considere cache após transformações leves

**Estratégia inteligente:**
```python
# ✅ BOM: Cache CSV paths, não vídeos
dataset.map(parse_csv_fn).cache().map(load_video_fn)

# ❌ RUIM: Cache vídeos inteiros
dataset.map(load_video_fn).cache()
```

**Solução 2: Interleave (Arquivos Sharded)**
```python
files = [
    "shard001.csv",
    "shard002.csv",
    "shard003.csv"
]

ds = tf.data.Dataset.from_tensor_slices(files)
ds = ds.interleave(
    lambda file: tf.data.TextLineDataset(file),
    num_parallel_calls=len(files)
)
```

**Como funciona:**
- Lê múltiplos arquivos em paralelo
- Intercala os dados (não espera um arquivo terminar para começar outro)

**Resultado:** Speedup de ~3x (de 6.4s para 2.3s no exemplo)

### 6. Benchmark de Performance

```python
import time

def benchmark(dataset, num_epochs=2):
    start_time = time.perf_counter()
    for epoch in range(num_epochs):
        for sample in dataset:
            # Simula training step
            time.sleep(0.01)
    print(f"Execution time: {time.perf_counter() - start_time}")
```

### 7. Pattern de Otimização Completo

```python
def create_optimized_dataset(file_pattern, batch_size, mode="train"):
    # 1. Ler múltiplos arquivos em paralelo
    files = tf.io.gfile.glob(file_pattern)
    ds = tf.data.Dataset.from_tensor_slices(files)
    ds = ds.interleave(
        tf.data.TextLineDataset,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    # 2. Cache se possível
    ds = ds.cache()

    # 3. Shuffle para treino
    if mode == "train":
        ds = ds.shuffle(buffer_size=10000)

    # 4. Repeat indefinidamente
    ds = ds.repeat()

    # 5. Batch
    ds = ds.batch(batch_size, drop_remainder=True)

    # 6. Map com paralelização
    ds = ds.map(parse_function, num_parallel_calls=tf.data.AUTOTUNE)

    # 7. Prefetch
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds
```

**Ordem otimizada:**
1. `interleave()` - Ler múltiplos arquivos em paralelo
2. `cache()` - Cache dados em memória
3. `shuffle()` - Embaralhar (apenas treino)
4. `repeat()` - Repetir indefinidamente
5. `batch()` - Agrupar em batches
6. `map()` - Transformações com paralelização
7. `prefetch()` - Pré-carregar próximos batches

### 8. Key Concepts - tf.data

#### Métodos Principais
- **`from_tensor_slices()`**: Criar dataset de tensors em memória
- **`TextLineDataset()`**: Ler arquivos de texto/CSV
- **`skip(n)`**: Pular primeiras N linhas (ex: header)
- **`map(fn)`**: Aplicar transformação a cada elemento
- **`filter(fn)`**: Filtrar elementos
- **`batch(size)`**: Agrupar em batches
- **`repeat(n)`**: Repetir dataset N vezes
- **`shuffle(buffer_size)`**: Embaralhar dados
- **`cache()`**: Cachear em memória
- **`prefetch(n)`**: Pré-carregar próximos batches
- **`interleave(fn)`**: Ler múltiplas fontes em paralelo

#### Parâmetros de Performance
- **`num_parallel_calls=tf.data.AUTOTUNE`**: Auto-tune paralelismo
- **`drop_remainder=True`**: Batches consistentes
- **`buffer_size`**: Tamanho do buffer de shuffle

---

## 🩺 PARTE 2: Classificação Binária - Diabetes (Projeto Prático 1)

### Descrição do Problema
**Objetivo**: Prever se um paciente tem diabetes (0/1) com base em medidas diagnósticas

**Dataset**: Pima Indians Diabetes Database
- **Fonte**: UCI Machine Learning Repository
- **População**: Mulheres com pelo menos 21 anos de herança Pima Indian
- **Tamanho**: 768 pacientes
- **Balance**: 268 diabéticos (35%) vs 500 não-diabéticos (65%)

### Features do Dataset

#### 8 Features de Entrada
1. **Pregnancies**: Número de gestações
2. **Glucose**: Concentração de glicose (teste de tolerância oral, 2h)
3. **BloodPressure**: Pressão arterial diastólica (mm Hg)
4. **SkinThickness**: Espessura da dobra cutânea do tríceps (mm)
5. **Insulin**: Insulina sérica de 2 horas (mu U/ml)
6. **BMI**: Índice de massa corporal (peso kg / altura m²)
7. **DiabetesPedigreeFunction**: Função de pedigree de diabetes
8. **Age**: Idade (anos)

#### 1 Target Binário
- **Outcome**: 0 (não diabético) ou 1 (diabético)

### Análise Exploratória de Dados (EDA)

#### Visualizações Importantes

**1. Distribuição de Classes**
```python
sns.countplot(x='Outcome', data=diabetes)
```
- Classe 0: 500 exemplos (~65%)
- Classe 1: 268 exemplos (~35%)
- **Desbalanceamento moderado**

**2. Pairplot por Outcome**
```python
sns.pairplot(diabetes, hue='Outcome', vars=['Glucose', 'BMI', 'Age', ...])
```
- **Glucose**: Alta correlação com diabetes
- **BMI**: Diabéticos tendem a ter BMI maior
- **Age**: Diabetes mais comum em idades maiores

**3. Heatmap de Correlação**
```python
sns.heatmap(diabetes.corr(), annot=True)
```
- **Glucose × Outcome**: Correlação forte positiva (~0.47)
- **BMI × Outcome**: Correlação moderada (~0.29)
- **Age × Outcome**: Correlação moderada (~0.24)

### Pré-processamento

#### 1. Separar Features e Target
```python
X = diabetes.iloc[:, 0:8].values  # 8 features
y = diabetes.iloc[:, 8].values     # Target binário
```

#### 2. Feature Scaling (ESSENCIAL para ANNs!)
```python
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X = sc.fit_transform(X)
```

**Por que escalar?**
- ANNs são sensíveis a escalas diferentes
- Features não normalizadas podem dominar o aprendizado
- StandardScaler: `z = (x - mean) / std`

#### 3. Train/Test Split
```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)
```
- **Train**: 614 exemplos (80%)
- **Test**: 154 exemplos (20%)

### Arquitetura do Modelo (Sequential API)

```python
classifier = tf.keras.models.Sequential([
    tf.keras.layers.Dense(units=400, activation='relu', input_shape=(8,)),
    tf.keras.layers.Dense(units=400, activation='relu'),
    tf.keras.layers.Dense(units=1, activation='sigmoid')
])
```

**Análise da Arquitetura:**
- **Input**: 8 features
- **Hidden Layer 1**: 400 neurônios + ReLU → 3,600 parâmetros
- **Hidden Layer 2**: 400 neurônios + ReLU → 160,400 parâmetros
- **Output**: 1 neurônio + **Sigmoid** → 401 parâmetros
- **Total**: 164,401 parâmetros

**Por que Sigmoid no output?**
- Classificação binária (0 ou 1)
- Sigmoid mapeia para [0, 1] → probabilidade
- `P(diabetes) = sigmoid(z)`

### Compilação e Treinamento

```python
classifier.compile(
    optimizer='Adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

epochs_hist = classifier.fit(X_train, y_train, epochs=200)
```

**Hiperparâmetros:**
- **Optimizer**: Adam (adapta learning rate)
- **Loss**: Binary Cross-Entropy (para classificação binária)
  - `BCE = -[y*log(ŷ) + (1-y)*log(1-ŷ)]`
- **Metrics**: Accuracy
- **Epochs**: 200

### Avaliação do Modelo

#### Fazer Predições
```python
y_pred = classifier.predict(X_test)  # Probabilidades [0, 1]
y_pred = (y_pred > 0.5)              # Converter para 0/1
```

#### Training Set Performance
```python
from sklearn.metrics import confusion_matrix, classification_report

cm = confusion_matrix(y_train, y_train_pred)
print(classification_report(y_train, y_train_pred))
```

**Resultados no Treino:**
- **Accuracy**: 100% (perfeito)
- **Precision**: 1.00 (ambas classes)
- **Recall**: 1.00 (ambas classes)
- **F1-Score**: 1.00

**⚠️ Overfitting!** Modelo decorou dados de treino

#### Test Set Performance
```python
cm = confusion_matrix(y_test, y_pred)
print(classification_report(y_test, y_pred))
```

**Resultados no Teste:**
- **Accuracy**: 66%
- **Classe 0 (Não-Diabético)**:
  - Precision: 0.77
  - Recall: 0.73
  - F1-Score: 0.75
- **Classe 1 (Diabético)**:
  - Precision: 0.42
  - Recall: 0.47
  - F1-Score: 0.44

**Interpretação:**
- Modelo performa melhor na classe majoritária (0)
- Classe minoritária (1) tem desempenho fraco
- Grande gap entre treino (100%) e teste (66%) = **Overfitting**

#### Confusion Matrix
```
                Predicted
                0    1
Actual  0      80   29
        1      24   21
```

- **True Negatives (TN)**: 80
- **False Positives (FP)**: 29
- **False Negatives (FN)**: 24
- **True Positives (TP)**: 21

### Insights e Melhorias Necessárias

**Problemas identificados:**
1. ✅ **Overfitting severo** (100% treino vs 66% teste)
2. ✅ **Desbalanceamento de classes** não tratado
3. ✅ **Modelo muito complexo** (164k parâmetros para 768 exemplos)

**Soluções sugeridas:**
- 📌 **Regularização**: Adicionar Dropout (0.2-0.5)
- 📌 **Reduzir complexidade**: Menos neurônios (128, 64 em vez de 400)
- 📌 **Early Stopping**: Parar quando validation loss aumentar
- 📌 **Class Weights**: Penalizar mais erros na classe minoritária
- 📌 **Data Augmentation**: SMOTE para balancear classes
- 📌 **Cross-Validation**: K-fold para melhor avaliação

---

## 🎨 PARTE 3: Sequential vs Functional API (Projeto Prático 2)

### Fashion MNIST Dataset

**Descrição:**
- **O que é**: Dataset de imagens de roupas (substituto moderno do MNIST)
- **Tamanho**: 70,000 imagens 28×28 pixels (grayscale)
- **Train**: 60,000 imagens
- **Test**: 10,000 imagens
- **Classes**: 10 categorias de roupas

**Classes:**
```python
class_names = [
    "T-shirt/top",  # 0
    "Trouser",      # 1
    "Pullover",     # 2
    "Dress",        # 3
    "Coat",         # 4
    "Sandal",       # 5
    "Shirt",        # 6
    "Sneaker",      # 7
    "Bag",          # 8
    "Ankle boot"    # 9
]
```

### Preparação dos Dados

```python
# Carregar dataset
(X_train_full, y_train_full), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()

# Split train/validation
X_valid, X_train = X_train_full[:5000] / 255., X_train_full[5000:] / 255.
y_valid, y_train = y_train_full[:5000], y_train_full[5000:]
X_test = X_test / 255.
```

**Distribuição:**
- **Train**: 55,000 imagens
- **Validation**: 5,000 imagens
- **Test**: 10,000 imagens

**Normalização:**
- Pixels originais: [0, 255] (uint8)
- Após normalização: [0, 1] (float32)
- `x_normalized = x / 255.0`

### Modelo 1: Sequential API (Básico)

```python
model1 = keras.models.Sequential([
    keras.layers.Flatten(input_shape=[28, 28]),
    keras.layers.Dense(300, activation="relu"),
    keras.layers.Dense(100, activation="relu"),
    keras.layers.Dense(10, activation="softmax")
])
```

**Arquitetura:**
- **Flatten**: 28×28 → 784 features
- **Dense 1**: 784 → 300 (235,500 parâmetros)
- **Dense 2**: 300 → 100 (30,100 parâmetros)
- **Dense 3**: 100 → 10 (1,010 parâmetros)
- **Total**: 266,610 parâmetros

**Compilação:**
```python
model1.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="sgd",
    metrics=["accuracy"]
)
```

**Treinamento:**
```python
history = model1.fit(
    X_train, y_train,
    epochs=30,
    validation_data=(X_valid, y_valid)
)
```

**Resultados:**
- **Train Accuracy**: 91.9%
- **Validation Accuracy**: 89.1%
- **Test Accuracy**: 88.2%

### Modelo 2: Functional API

```python
inputs = tf.keras.Input(shape=(28, 28))
layer1 = tf.keras.layers.Flatten()(inputs)
layer2 = tf.keras.layers.Dense(512, activation='relu')(layer1)
layer3 = tf.keras.layers.Dense(10, activation='softmax')(layer2)

model2 = tf.keras.Model(inputs=inputs, outputs=layer3)
```

**Arquitetura:**
- **Input Layer**: (28, 28)
- **Flatten**: 784 features
- **Dense 1**: 512 neurônios (401,920 parâmetros)
- **Dense 2**: 10 neurônios (5,130 parâmetros)
- **Total**: 407,050 parâmetros

**Compilação e Treinamento:**
```python
model2.compile(
    optimizer="adam",
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model2.fit(X_train, y_train, batch_size=50, epochs=5)
```

**Resultados:**
- **Test Accuracy**: ~87.9%
- **Convergência**: Mais rápida (Adam vs SGD)

### Comparação: Sequential vs Functional

| Aspecto | Sequential API | Functional API |
|---------|---------------|----------------|
| **Sintaxe** | Lista de layers | Conectar layers explicitamente |
| **Complexidade** | Simples, intuitivo | Mais verbose |
| **Flexibilidade** | Limitada | Total controle |
| **Uso** | Modelos lineares | Multi-input/output, skip connections |
| **Exemplo** | `Sequential([layer1, layer2])` | `Model(inputs=inp, outputs=out)` |

**Quando usar Sequential:**
- ✅ Modelo linear (camada → camada → camada)
- ✅ Prototipagem rápida
- ✅ Arquiteturas simples

**Quando usar Functional:**
- ✅ Múltiplos inputs ou outputs
- ✅ Skip connections (ResNet)
- ✅ Shared layers
- ✅ Wide & Deep, Siamese networks

### Técnicas Avançadas Demonstradas

#### 1. Model Checkpointing
```python
checkpoint_cb = keras.callbacks.ModelCheckpoint(
    "my_model.keras",
    save_best_only=True
)

model.fit(X_train, y_train, callbacks=[checkpoint_cb])
```

**Benefícios:**
- Salva melhor modelo automaticamente
- Baseado em validation loss
- Evita perder progresso

#### 2. Early Stopping
```python
early_stopping_cb = keras.callbacks.EarlyStopping(
    patience=10,
    restore_best_weights=True
)

model.fit(X_train, y_train, callbacks=[early_stopping_cb])
```

**Benefícios:**
- Para treino quando não há melhoria
- `patience`: Aguarda N epochs sem melhoria
- `restore_best_weights`: Retorna aos melhores pesos

#### 3. TensorBoard
```python
tensorboard_cb = keras.callbacks.TensorBoard(run_logdir)
model.fit(X_train, y_train, callbacks=[tensorboard_cb])
```

**Para visualizar:**
```bash
tensorboard --logdir=./my_logs --port=6006
```

**Visualizações:**
- Curvas de loss e accuracy
- Distribuição de pesos
- Gráficos computacionais
- Embeddings

#### 4. Salvar e Carregar Modelos
```python
# Salvar
model.save("my_model.keras")

# Carregar
model = keras.models.load_model("my_model.keras")

# Fazer predições
predictions = model.predict(X_new)
```

### Análise de Predições

```python
y_proba = model1.predict(X_new)
# Output: [[0.0, 0.0, ..., 0.99], ...]

# Converter para classes
classes_y = np.argmax(y_proba, axis=1)
# Output: [9, 2, 1]

# Nomes das classes
np.array(class_names)[classes_y]
# Output: ['Ankle boot', 'Pullover', 'Trouser']
```

---

## 👔 PARTE 4: Classificação Multiclasse - Fashion MNIST Completo (Projeto Prático 3)

### Arquiteturas Testadas

#### Modelo 3: Sequential com Learning Rate Customizado
```python
model3 = keras.models.Sequential([
    keras.layers.Flatten(input_shape=[28, 28]),
    keras.layers.Dense(30, activation="relu"),
    keras.layers.Dense(30, activation="relu"),
    keras.layers.Dense(10, activation="softmax")
])

model3.compile(
    loss="sparse_categorical_crossentropy",
    optimizer=keras.optimizers.SGD(learning_rate=1e-3)  # LR customizado
)
```

**Diferenças:**
- Camadas menores (30 neurônios vs 100/300)
- Learning rate explícito: 0.001
- Menos parâmetros → Menos overfitting

**Resultados após 5 epochs:**
- Validation Loss: 0.654
- Modelo mais leve e generaliza melhor

#### Modelo 6: Com TensorBoard
```python
model6 = keras.models.Sequential([
    keras.layers.Flatten(input_shape=[28, 28]),
    keras.layers.Dense(30, activation="relu"),
    keras.layers.Dense(30, activation="relu"),
    keras.layers.Dense(10, activation="softmax")
])

tensorboard_cb = keras.callbacks.TensorBoard(run_logdir)
checkpoint_cb = keras.callbacks.ModelCheckpoint("model6.keras", save_best_only=True)

history = model6.fit(
    X_train, y_train,
    epochs=30,
    validation_data=(X_valid, y_valid),
    callbacks=[checkpoint_cb, tensorboard_cb]
)
```

**Progressão do Treinamento (30 epochs):**
- Epoch 1: val_loss=1.255, train_loss=2.031
- Epoch 10: val_loss=0.555, train_loss=0.576
- Epoch 20: val_loss=0.468, train_loss=0.486
- Epoch 30: val_loss=0.437, train_loss=0.442

**Observações:**
- Convergência gradual e estável
- Gap pequeno entre train e val → Boa generalização
- Sem sinais evidentes de overfitting

### Loss Functions para Classificação Multiclasse

#### Sparse Categorical Crossentropy
```python
loss="sparse_categorical_crossentropy"
```

**Quando usar:**
- Labels são inteiros: `[0, 1, 2, 3, ..., 9]`
- Não precisa one-hot encoding
- **Exemplo**: Fashion MNIST

#### Categorical Crossentropy
```python
loss="categorical_crossentropy"
```

**Quando usar:**
- Labels são one-hot encoded: `[[1,0,0,...], [0,1,0,...], ...]`
- Requer conversão prévia

**Fórmula:**
```
CCE = -Σ(y_true × log(y_pred))
```

### Visualização de Resultados

```python
import pandas as pd

pd.DataFrame(history.history).plot(figsize=(8, 5))
plt.grid(True)
plt.gca().set_ylim(0, 1)
plt.show()
```

**Curvas importantes:**
- **Loss**: Deve diminuir consistentemente
- **Accuracy**: Deve aumentar
- **Val_Loss**: Não deve divergir do loss
- **Val_Accuracy**: Deve acompanhar accuracy

---

## 🔑 Key Takeaways do Dia 2

### Pipelines de Dados (tf.data)
1. ✅ **tf.data** é essencial para pipelines de dados escaláveis
2. ✅ **`from_tensor_slices()`** para dados em memória
3. ✅ **`TextLineDataset()`** para arquivos CSV
4. ✅ **`.map()`** aplica transformações a elementos
5. ✅ **Ordem importa**: Read → Map → Repeat → Shuffle → Batch → Prefetch
6. ✅ **`num_parallel_calls=AUTOTUNE`** paraleliza operações
7. ✅ **`.cache()`** acelera leitura mas consome memória
8. ✅ **`.interleave()`** lê múltiplos arquivos em paralelo
9. ✅ **`.prefetch()`** pré-carrega próximos batches

### Classificação
10. ✅ **Classificação Binária** → 1 neurônio + Sigmoid + Binary Crossentropy
11. ✅ **Classificação Multiclasse** → N neurônios + Softmax + Categorical Crossentropy
12. ✅ **Feature Scaling** é obrigatório para ANNs
13. ✅ **StandardScaler** normaliza para média=0, std=1
14. ✅ **Confusion Matrix** revela erros por classe
15. ✅ **Precision, Recall, F1-Score** complementam accuracy

### Keras APIs
16. ✅ **Sequential API**: Rápido e simples para modelos lineares
17. ✅ **Functional API**: Flexível para arquiteturas complexas
18. ✅ **Callbacks**: ModelCheckpoint, EarlyStopping, TensorBoard
19. ✅ **Save/Load**: `.save()` e `load_model()` para persistência
20. ✅ **TensorBoard**: Visualização essencial para debugging

### Overfitting
21. ✅ **Gap train/test** indica overfitting
22. ✅ **Regularização**: Dropout, L2, Data Augmentation
23. ✅ **Early Stopping** previne overfitting
24. ✅ **Menos parâmetros** pode generalizar melhor

### Performance
25. ✅ **Batch size** afeta velocidade e convergência
26. ✅ **Learning rate** é crítico (Adam adapta automaticamente)
27. ✅ **Epochs**: Mais nem sempre é melhor (early stopping!)
28. ✅ **Validation set** monitora generalização

---

## 💡 Conceitos Importantes para Memorizar

### 1. tf.data Pipeline Otimizado
```python
# Pattern completo
ds = tf.data.Dataset.from_tensor_slices(files)
ds = ds.interleave(tf.data.TextLineDataset, num_parallel_calls=AUTOTUNE)
ds = ds.cache()
ds = ds.shuffle(10000) if mode == "train" else ds
ds = ds.repeat()
ds = ds.batch(batch_size)
ds = ds.map(parse_fn, num_parallel_calls=AUTOTUNE)
ds = ds.prefetch(AUTOTUNE)
```

### 2. Classificação Binária vs Multiclasse

| Aspecto | Binária | Multiclasse |
|---------|---------|-------------|
| **Output Neurons** | 1 | N (número de classes) |
| **Activation** | Sigmoid | Softmax |
| **Loss** | Binary Crossentropy | Categorical Crossentropy |
| **Target Format** | 0 ou 1 | Inteiros ou one-hot |
| **Exemplo** | Diabetes (sim/não) | Fashion MNIST (10 classes) |

### 3. Callbacks Essenciais
```python
callbacks = [
    keras.callbacks.ModelCheckpoint("best_model.keras", save_best_only=True),
    keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
    keras.callbacks.TensorBoard(log_dir)
]
```

### 4. Diferença entre Optimizers

| Optimizer | Características | Quando Usar |
|-----------|----------------|-------------|
| **SGD** | Simples, requer tuning de LR | Baseline, problemas simples |
| **Adam** | Adapta LR automaticamente | Default, maioria dos casos |
| **RMSprop** | Bom para RNNs | Sequências temporais |

### 5. Métricas de Classificação

**Para dataset desbalanceado:**
- ❌ **Accuracy** pode enganar (98% prevendo sempre classe majoritária)
- ✅ **Precision**: Quantos positivos preditos são realmente positivos
- ✅ **Recall**: Quantos positivos reais foram capturados
- ✅ **F1-Score**: Média harmônica de Precision e Recall

**Fórmulas:**
```
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

---

## 🎯 Checklist de Aprendizado - Dia 2

### tf.data Pipelines
- [x] Entendo como criar datasets com `from_tensor_slices()`
- [x] Sei usar `TextLineDataset()` para ler CSVs
- [x] Conheço a ordem correta de operações no pipeline
- [x] Sei aplicar transformações com `.map()`
- [x] Entendo quando usar `.shuffle()`, `.batch()`, `.repeat()`
- [x] Sei otimizar com `num_parallel_calls=AUTOTUNE`
- [x] Compreendo os benefícios de `.cache()` e suas limitações
- [x] Sei usar `.interleave()` para múltiplos arquivos

### Classificação Binária (Diabetes)
- [x] Implementei classificação binária do zero
- [x] Apliquei StandardScaler corretamente
- [x] Usei Sigmoid + Binary Crossentropy
- [x] Interpretei confusion matrix
- [x] Calculei precision, recall, F1-score
- [x] Identifiquei overfitting (100% train vs 66% test)
- [x] Compreendi impacto de desbalanceamento de classes

### Classificação Multiclasse (Fashion MNIST)
- [x] Implementei classificação multiclasse
- [x] Normalizei imagens (0-255 → 0-1)
- [x] Usei Softmax + Sparse Categorical Crossentropy
- [x] Trabalhei com dataset de imagens
- [x] Visualizei amostras e predições
- [x] Comparei Sequential API vs Functional API

### Keras APIs e Técnicas
- [x] Criei modelos com Sequential API
- [x] Criei modelos com Functional API
- [x] Usei ModelCheckpoint para salvar melhores modelos
- [x] Implementei Early Stopping
- [x] Integrei TensorBoard para visualização
- [x] Salvei e carreguei modelos treinados
- [x] Customizei learning rate do optimizer

### Performance e Otimização
- [x] Otimizei pipelines de dados com tf.data
- [x] Paralelizei operações de map
- [x] Usei cache para datasets pequenos
- [x] Entendi trade-offs de batch size
- [x] Monitorei overfitting com validation set
- [x] Usei callbacks para treino eficiente

---

## 📊 Comparação: Projetos Práticos do Dia 2

| Aspecto | Bike Rental (Dia 1) | Diabetes | Fashion MNIST |
|---------|---------------------|----------|---------------|
| **Tipo** | Regressão | Classificação Binária | Classificação Multiclasse |
| **Target** | Contínuo (count) | Binário (0/1) | 10 classes (0-9) |
| **Features** | 35 (temporal + clima) | 8 (médicas) | 784 (pixels) |
| **Samples** | 731 | 768 | 70,000 |
| **Output Layer** | 1 neurônio + Linear | 1 neurônio + Sigmoid | 10 neurônios + Softmax |
| **Loss** | MSE | Binary Crossentropy | Sparse Categorical Crossentropy |
| **Métrica** | R², RMSE, MAE | Accuracy, Precision, Recall | Accuracy |
| **Normalização** | MinMaxScaler | StandardScaler | /255 |
| **Challenge** | Feature engineering | Overfitting, desbalanceamento | Imagens, 10 classes |

---

## 🚀 Próximos Passos

### Para aprofundar o Dia 2:

#### 1. Otimização de Pipelines
- Experimente diferentes `buffer_size` no shuffle
- Compare performance com/sem cache
- Teste `.prefetch()` com diferentes valores
- Implemente pipeline para dataset próprio

#### 2. Melhorar Modelo de Diabetes
- Adicione **Dropout**(0.3) após cada Dense layer
- Reduza neurônios para (128, 64) em vez de (400, 400)
- Use **class_weight** para balancear classes
- Implemente **K-Fold Cross-Validation**
- Teste diferentes optimizers (SGD, RMSprop)

#### 3. Fashion MNIST Avançado
- Implemente **Data Augmentation** (rotação, flip)
- Adicione camadas **Convolutional** (CNN)
- Compare DNN vs CNN
- Visualize features aprendidas
- Faça ensemble de múltiplos modelos

#### 4. Functional API
- Implemente arquitetura **Wide & Deep**
- Crie modelo com **múltiplos inputs**
- Teste **skip connections** (ResNet-style)
- Implemente **Siamese network**

### Preparação para o Dia 3:

**Foco**: Feature Engineering Avançado
- Técnicas de feature crossing
- Embedding layers
- Bucketing/discretização
- Normalização avançada

---

## 📚 Recursos Complementares

### Documentação Oficial
- [tf.data Guide](https://www.tensorflow.org/guide/data)
- [tf.data Performance](https://www.tensorflow.org/guide/data_performance)
- [Keras Classification](https://keras.io/examples/vision/image_classification_from_scratch/)
- [TensorBoard Guide](https://www.tensorflow.org/tensorboard/get_started)

### Tutoriais Recomendados
- [tf.data Best Practices](https://www.tensorflow.org/guide/data_performance)
- [Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Handling Imbalanced Data](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data)
- [TensorBoard Tutorial](https://www.tensorflow.org/tensorboard/get_started)

### Datasets para Praticar
- **Classificação Binária**:
  - [Titanic](https://www.kaggle.com/c/titanic) - Sobrevivência (sim/não)
  - [Heart Disease](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) - Doença cardíaca
  - [Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) - Fraude

- **Classificação Multiclasse**:
  - [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) - 10 categorias de objetos
  - [MNIST](http://yann.lecun.com/exdb/mnist/) - Dígitos manuscritos
  - [Wine Quality](https://archive.ics.uci.edu/ml/datasets/wine+quality) - Qualidade de vinho

- **Pipelines de Dados**:
  - [NYC Taxi](https://www1.nyc.gov/site/tlc/about/tlc-trip-record-data.page) - Grande escala
  - [Kaggle Datasets](https://www.kaggle.com/datasets) - Diversos

---

## 🔍 Debugging e Troubleshooting

### Problemas Comuns e Soluções

#### 1. tf.data: Dataset muito lento
```python
# ❌ RUIM: Sem otimizações
ds = ds.map(fn).batch(32)

# ✅ BOM: Com otimizações
ds = ds.map(fn, num_parallel_calls=tf.data.AUTOTUNE)
ds = ds.batch(32)
ds = ds.prefetch(tf.data.AUTOTUNE)
```

#### 2. Overfitting: Train accuracy >> Test accuracy
```python
# Adicione Dropout
model.add(Dropout(0.3))

# Use Early Stopping
early_stop = EarlyStopping(patience=5, restore_best_weights=True)

# Reduza complexidade
Dense(128) em vez de Dense(400)
```

#### 3. Classificação: Todas predições na mesma classe
```python
# Verifique balanceamento
print(np.bincount(y_train))

# Use class weights
class_weight = {0: 1., 1: 2.}  # Penaliza mais erros na classe 1
model.fit(X, y, class_weight=class_weight)
```

#### 4. Loss não diminui
```python
# Verifique learning rate
optimizer = Adam(learning_rate=1e-4)  # Reduza se muito alto

# Verifique normalização
X = X / 255.0  # Para imagens
X = StandardScaler().fit_transform(X)  # Para features
```

---

**🎉 Parabéns por completar o Dia 2!**

Você agora domina pipelines de dados eficientes com tf.data, sabe implementar classificação binária e multiclasse, compreende as diferenças entre Sequential e Functional API, e conhece técnicas essenciais como callbacks, regularização e otimização de performance!

---

**Última atualização**: 2025-01-10
**Tempo de estudo estimado**: 6-8 horas
**Dificuldade**: ⭐⭐⭐⚪⚪ (Intermediário)
