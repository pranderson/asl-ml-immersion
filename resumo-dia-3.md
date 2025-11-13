# 📝 Resumo Completo - Dia 3: Feature Engineering, Preprocessing Layers & Vertex AI

## 🎯 Visão Geral do Dia 3

No terceiro dia do curso ASL ML Immersion, aprofundamos nosso conhecimento em **Feature Engineering**, exploramos as poderosas **Keras Preprocessing Layers**, implementamos arquiteturas avançadas como **Wide & Deep**, aprendemos sobre **Embeddings** e sua dimensionalidade, e demos os primeiros passos para treinar modelos em escala com **Vertex AI** e **Docker**.

**Notebooks estudados:**
1. [1_intro_docker.ipynb](dia-3/1_intro_docker.ipynb) - Introdução ao Docker para ML
2. [3_keras_sequential_api_vertex.ipynb](dia-3/3_keras_sequential_api_vertex.ipynb) - Deploy com Vertex AI
3. [4_keras_functional_api.ipynb](dia-3/4_keras_functional_api.ipynb) - Wide & Deep com Functional API

---

## 📚 PARTE 1: Princípios de Feature Engineering

### 1. O que é uma Boa Feature?

Uma feature de qualidade deve atender aos seguintes critérios:

#### ✅ **Relacionada ao Objetivo (Related to the Objective)**
- **Conceito**: A feature deve ter correlação com o target que queremos prever
- **Exemplo RUIM**: Usar "cor favorita" para prever preço de táxi
- **Exemplo BOM**: Usar "distância percorrida" para prever preço de táxi
- **Como verificar**: Análise de correlação, plots, domain knowledge

#### ✅ **Conhecida no Tempo de Predição (Known at Prediction Time)**
- **Conceito**: A feature deve estar disponível quando fazemos a predição
- **Exemplo RUIM**: Usar "preço final" para prever "tempo de viagem" (não sabemos preço antes da viagem!)
- **Exemplo BOM**: Usar "hora do dia" para prever "tempo de viagem"
- **Regra de ouro**: Não pode usar informação do futuro

#### ✅ **Com Bastante Exemplos (Has Enough Examples)**
- **Conceito**: Features raras não treinam bem
- **Exemplo RUIM**: Feature categórica com 1000 categorias, cada uma aparece 2x
- **Exemplo BOM**: Feature categórica com 10 categorias, cada uma aparece 1000x
- **Guideline**: Pelo menos 5-10 exemplos por categoria única

#### ✅ **Tem Importância Numérica (Numerical Significance)**
- **Conceito**: Valores devem ser significativos, não arbitrários
- **Exemplo RUIM**: IDs de usuários (números sem significado ordinal)
- **Exemplo BOM**: Idade, preço, distância (números com significado)
- **Atenção**: IDs devem ser tratados como categóricos, não numéricos

#### ✅ **Traz Insight Humano (Brings Human Insight)**
- **Conceito**: Features engenheiradas com conhecimento de domínio
- **Exemplo**: Para táxi, criar feature "hora_do_rush" = se entre 7-9am ou 5-7pm
- **Vantagem**: Captura padrões que o modelo pode não descobrir sozinho

### 2. Problemas Diferentes Precisam de Features Diferentes

**Mesmo domínio, diferentes problemas:**

| Problema | Features Relevantes |
|----------|---------------------|
| **Prever preço de táxi** | Distância, hora do dia, localização |
| **Prever tempo de viagem** | Distância, tráfego, clima, hora |
| **Prever probabilidade de gorjeta** | Preço, satisfação do cliente, hora |

**Por quê?**
- Cada problema tem um objetivo diferente
- Correlações entre features e target mudam
- Features importantes para um podem ser irrelevantes para outro

### 3. Features Devem Ter Ranges Similares

#### Por que normalizar?
```python
# ❌ RUIM: Scales muito diferentes
idade = 25          # [0, 100]
salario = 50000     # [20000, 200000]
km_viagem = 5       # [0, 50]
```

**Problemas:**
- Gradiente descent fica instável
- Features com valores grandes dominam o aprendizado
- Convergência lenta ou não converge

#### Soluções de Normalização

**MinMaxScaler**: Mapeia para [0, 1]
```python
x_norm = (x - min) / (max - min)
```

**StandardScaler** (Z-score): Média=0, std=1
```python
x_norm = (x - mean) / std
```

**Keras Normalization Layer**:
```python
normalizer = Normalization()
normalizer.adapt(training_data)
normalized = normalizer(inputs)
```

---

## 🔗 PARTE 2: Feature Crossing e HashedCrossing

### 1. O que é Feature Crossing?

**Conceito**: Combinar múltiplas features para capturar interações complexas

#### Exemplo Prático: Taxi Fare
```python
# Features individuais
pickup_lat = 40.75
pickup_lon = -73.99

# Feature Cross: Cria "região de pickup"
pickup_location = (pickup_lat, pickup_lon)
# Diferentes regiões = diferentes preços!
```

**Por que funciona?**
- Captura relações não-lineares
- Ex: "Aeroporto" × "Horário de rush" = Preço alto
- Ex: "Centro" × "Madrugada" = Preço moderado

### 2. HashedCrossing Layer

#### Problema: Explosão de Dimensionalidade
```python
# Se tivermos:
pickup_buckets = 16  # 16 regiões de pickup
dropoff_buckets = 16  # 16 regiões de dropoff

# Feature cross ingênuo:
num_combinations = 16 × 16 = 256 combinações

# Com mais features:
# 16 × 16 × 10 × 5 = 12,800 combinações! 😱
```

#### Solução: Hashing
```python
from keras.layers import HashedCrossing

# Em vez de 256 combinações únicas, mapeamos para 100 buckets
hashed_cross = HashedCrossing(num_bins=100, name='pickup_dropoff_cross')
crossed_feature = hashed_cross([pickup_buckets, dropoff_buckets])
```

**Como funciona:**
1. Combina features (pickup, dropoff)
2. Aplica hash function: `hash(pickup, dropoff) % num_bins`
3. Mapeia para um bucket entre 0 e num_bins-1

**Vantagens:**
- ✅ Controla dimensionalidade
- ✅ Sem explosão de memória
- ✅ Lida com combinações raras/novas
- ⚠️ Colisões (múltiplas combinações → mesmo bucket)

#### Exemplo do Notebook
```python
NBUCKETS = 16

# Bucketizar coordenadas
plon = Discretization(lonbuckets)(inputs["pickup_longitude"])
plat = Discretization(latbuckets)(inputs["pickup_latitude"])
dlon = Discretization(lonbuckets)(inputs["dropoff_longitude"])
dlat = Discretization(latbuckets)(inputs["dropoff_latitude"])

# Feature Cross com hashing
p_fc = HashedCrossing(num_bins=(NBUCKETS + 1) ** 2)((plon, plat))
d_fc = HashedCrossing(num_bins=(NBUCKETS + 1) ** 2)((dlon, dlat))
pd_fc = HashedCrossing(num_bins=(NBUCKETS + 1) ** 4)((p_fc, d_fc))
```

---

## 🎨 PARTE 3: Embeddings - De Alta para Baixa Dimensionalidade

### 1. O Problema da Alta Dimensionalidade

#### One-Hot Encoding: Explode a Dimensionalidade
```python
# Exemplo: 10,000 cidades
city = "New York"

# One-hot: Vetor de 10,000 elementos
city_onehot = [0, 0, 0, ..., 1, ..., 0, 0]  # Apenas 1 posição = 1
# 10,000 dimensões, 99.99% são zeros (sparse!)
```

**Problemas:**
- 💾 Uso excessivo de memória
- 🐢 Treinamento lento
- 🚫 Não captura similaridade entre categorias
  - "New York" vs "Los Angeles" → Distância euclidiana = √2 (sempre!)
  - "New York" vs "Tóquio" → Distância euclidiana = √2 (sempre!)

### 2. Embeddings: Representações Densas

**Conceito**: Mapear categorias para vetores densos de baixa dimensionalidade

```python
# Embedding: De 10,000 dimensões → 50 dimensões
embedding_layer = Embedding(input_dim=10000, output_dim=50)

# "New York" → [0.23, -0.45, 0.12, ..., 0.67]  # 50 números
# "Los Angeles" → [0.19, -0.41, 0.15, ..., 0.63]  # Similar!
# "Tóquio" → [-0.82, 0.93, -0.15, ..., -0.34]  # Diferente!
```

**Vantagens:**
- ✅ **Compacto**: 10,000 → 50 dimensões (200x menor!)
- ✅ **Aprende similaridades**: Cidades próximas geograficamente têm embeddings similares
- ✅ **Generaliza**: Captura padrões semânticos
- ✅ **Reduz overfitting**: Menos parâmetros

### 3. Como Funciona a Dimensionalidade dos Embeddings?

#### Transformação: Alta → Baixa Dimensionalidade

**Antes (One-Hot):**
```
Input: categoria_id (escalar: 0-9999)
       ↓ One-Hot Encoding
Output: [0,0,0,...,1,...,0] (10,000 dimensões)
```

**Depois (Embedding):**
```
Input: categoria_id (escalar: 0-9999)
       ↓ Lookup em Embedding Table
Output: [0.23, -0.45, 0.12, ..., 0.67] (50 dimensões)
```

#### Embedding Table
```python
# Tabela aprendida durante treinamento
embedding_table = [
    [0.23, -0.45, 0.12, ..., 0.67],  # Categoria 0
    [0.19, -0.41, 0.15, ..., 0.63],  # Categoria 1
    [-0.82, 0.93, -0.15, ..., -0.34], # Categoria 2
    ...
    [0.51, 0.22, -0.88, ..., 0.19],  # Categoria 9999
]
# Shape: (10000, 50)
```

**Processo:**
1. Categoria ID entra: `5421`
2. Lookup na linha 5421 da tabela
3. Retorna vetor de 50 dimensões
4. Backpropagation atualiza esses 50 valores durante treino

### 4. Regra da Raiz Quarta para Escolher Dimensionalidade

#### Guideline: `embedding_dim = (num_categorias) ^ 0.25`

**Fórmula:**
```python
import math

num_categorias = 10000
embedding_dim = math.ceil(num_categorias ** 0.25)
# embedding_dim = 10
```

**Exemplos práticos:**

| Num Categorias | Raiz Quarta | Embedding Dim Sugerido |
|----------------|-------------|------------------------|
| 10 | 1.78 | 2-4 |
| 100 | 3.16 | 4-8 |
| 1,000 | 5.62 | 6-10 |
| 10,000 | 10 | 10-16 |
| 100,000 | 17.78 | 16-32 |
| 1,000,000 | 31.62 | 32-64 |

**Por que raiz quarta?**
- Balanceia expressividade vs eficiência
- Categorias comuns: Embeddings maiores capturam nuances
- Categorias raras: Embeddings menores evitam overfitting
- Validado empiricamente em múltiplos domínios

**No notebook:**
```python
# Com NBUCKETS = 16
# Número de combinações possíveis = (16+1)^4 = 83,521

embedding_dim = math.ceil(83521 ** 0.25)
# embedding_dim ≈ 10

pd_embed = Embedding(
    input_dim=(NBUCKETS + 1) ** 4,
    output_dim=10,  # Usando regra da raiz quarta
    name="pd_embed"
)(pd_fc)
```

### 5. Exemplo Completo do Notebook

```python
# 1. Feature Cross (alta dimensionalidade)
pd_fc = HashedCrossing(num_bins=(NBUCKETS + 1) ** 4)((p_fc, d_fc))
# Shape: (batch_size,) com valores 0 a 83,520

# 2. Embedding (baixa dimensionalidade)
pd_embed = Embedding(input_dim=83521, output_dim=10)(pd_fc)
# Shape: (batch_size, 10)

# 3. Flatten para usar no modelo
pd_flat = Flatten()(pd_embed)
# Shape: (batch_size, 10)

# 4. Concatenar com outras features
deep = Concatenate()([
    pickup_lon,
    pickup_lat,
    dropoff_lon,
    dropoff_lat,
    pd_flat  # Embedding de 10 dimensões
])
# Shape: (batch_size, 14) = 4 coords + 10 embedding
```

---

## 🛠️ PARTE 4: Keras Preprocessing Layers

### 1. Visão Geral

**Keras Preprocessing Layers** integram pré-processamento diretamente no modelo:
- ✅ Tudo em um único graph computacional
- ✅ Exportado junto com o modelo
- ✅ Mesmo pré-processamento em treino e produção
- ✅ Otimizações automáticas de performance

### 2. TextVectorization

**Objetivo**: Converter texto em sequências numéricas

```python
from keras.layers import TextVectorization

# Configurar
vectorizer = TextVectorization(
    max_tokens=10000,        # Vocabulário máximo
    output_mode='int',       # Retorna IDs
    output_sequence_length=100  # Padding/truncate
)

# Adaptar ao vocabulário do treino
vectorizer.adapt(train_texts)

# Usar no modelo
text_input = Input(shape=(1,), dtype=tf.string)
vectorized = vectorizer(text_input)
```

**Modos de Output:**
- `'int'`: Sequência de IDs → `[34, 12, 456, ...]`
- `'binary'`: Multi-hot encoding → `[0, 1, 0, 1, ...]`
- `'count'`: Contagem de palavras → `[0, 2, 0, 3, ...]`
- `'tf-idf'`: TF-IDF weights → `[0.0, 0.52, 0.0, 0.81, ...]`

### 3. StringLookup e IntegerLookup

#### StringLookup: String → Integer ID
```python
from keras.layers import StringLookup

# Vocabulário categórico
cities = ['NYC', 'LA', 'Chicago', 'Houston', ...]

lookup = StringLookup(vocabulary=cities)

# Uso
city_input = Input(shape=(1,), dtype=tf.string)
city_id = lookup(city_input)  # 'NYC' → 1, 'LA' → 2, etc.
```

#### IntegerLookup: Integer → Index
```python
from keras.layers import IntegerLookup

# Para IDs não sequenciais
user_ids = [1001, 1005, 1023, 2001, ...]

lookup = IntegerLookup(vocabulary=user_ids)

# Uso
user_input = Input(shape=(1,), dtype=tf.int32)
user_idx = lookup(user_input)  # 1001 → 0, 1005 → 1, etc.
```

**Parâmetros importantes:**
- `vocabulary`: Lista de valores possíveis
- `num_oov_buckets`: Buckets para valores desconhecidos (OOV)
- `mask_token`: Token especial para padding/masking

### 4. Normalization

**Objetivo**: Normalizar features numéricas

```python
from keras.layers import Normalization

# Criar e adaptar
normalizer = Normalization()
normalizer.adapt(training_data)  # Calcula mean e variance

# Usar no modelo
numeric_input = Input(shape=(1,), dtype=tf.float32)
normalized = normalizer(numeric_input)
# Output: (input - mean) / sqrt(variance)
```

**Vantagens:**
- Estatísticas (mean, var) salvas com o modelo
- Mesmo pré-processamento em produção
- GPU-accelerated

### 5. Discretization (Bucketização)

**Objetivo**: Converter valores contínuos em buckets categóricos

```python
from keras.layers import Discretization

# Definir boundaries
boundaries = [0, 10, 20, 30, 40, 50]  # 6 edges = 7 buckets

discretizer = Discretization(bin_boundaries=boundaries)

# Usar no modelo
continuous_input = Input(shape=(1,), dtype=tf.float32)
bucketed = discretizer(continuous_input)
# 5.3 → bucket 0 (0-10)
# 15.7 → bucket 1 (10-20)
# 45.2 → bucket 4 (40-50)
```

**Exemplo do notebook (lat/lon):**
```python
NBUCKETS = 16

# Boundaries automáticas
latbuckets = np.linspace(40.5, 41.0, NBUCKETS).tolist()
lonbuckets = np.linspace(-74.2, -73.7, NBUCKETS).tolist()

# Criar layers
lat_discretizer = Discretization(latbuckets, name="lat_buckets")
lon_discretizer = Discretization(lonbuckets, name="lon_buckets")

# Aplicar
lat_buckets = lat_discretizer(lat_input)
lon_buckets = lon_discretizer(lon_input)
```

**Por que bucketizar?**
- Captura não-linearidades (diferentes regiões = diferentes padrões)
- Permite feature crossing eficiente
- Reduz impacto de outliers

### 6. CategoryEncoding (One-Hot)

**Objetivo**: One-hot encoding de inteiros categóricos

```python
from keras.layers import CategoryEncoding

# 5 categorias possíveis (0-4)
encoder = CategoryEncoding(num_tokens=5, output_mode='one_hot')

# Usar no modelo
category_input = Input(shape=(1,), dtype=tf.int32)
onehot = encoder(category_input)
# Input: 2 → Output: [0, 0, 1, 0, 0]
```

**Modos de Output:**
- `'one_hot'`: Vetor binário
- `'multi_hot'`: Para múltiplas categorias
- `'count'`: Contagens

**Exemplo do notebook:**
```python
# One-hot encoding de feature crosses
p_onehot = CategoryEncoding(
    num_tokens=(NBUCKETS + 1) ** 2,
    name="p_onehot"
)(p_fc)

d_onehot = CategoryEncoding(
    num_tokens=(NBUCKETS + 1) ** 2,
    name="d_onehot"
)(d_fc)

pd_onehot = CategoryEncoding(
    num_tokens=(NBUCKETS + 1) ** 4,
    name="pd_onehot"
)(pd_fc)
```

---

## 🏗️ PARTE 5: Wide & Deep Architecture

### 1. Conceito de Wide & Deep

**Paper Original**: [Wide & Deep Learning for Recommender Systems](https://arxiv.org/abs/1606.07792)

#### Motivação
- **Wide (Linear) Models**: Memorização de padrões específicos
- **Deep (DNN) Models**: Generalização de padrões
- **Wide & Deep**: Combina ambos para melhor performance

### 2. Wide Path - Memorização

**Objetivo**: Aprender correlações diretas entre features cruzadas e target

```python
# Feature crosses (one-hot encoded)
p_onehot = CategoryEncoding(num_tokens=289)(p_fc)
d_onehot = CategoryEncoding(num_tokens=289)(d_fc)
pd_onehot = CategoryEncoding(num_tokens=83521)(pd_fc)

# Concatenar
wide = Concatenate(name='wide_input')([p_onehot, d_onehot, pd_onehot])
# Shape: (batch_size, 289 + 289 + 83521) = (batch_size, 84099)
```

**Características:**
- Muitas features esparsas (one-hot)
- Conexão direta ao output
- Memoriza combinações específicas vistas no treino

### 3. Deep Path - Generalização

**Objetivo**: Aprender representações densas e generalizáveis

```python
# Embedding da feature cross
pd_embed = Embedding(input_dim=83521, output_dim=10)(pd_fc)
pd_flat = Flatten()(pd_embed)

# Concatenar com features numéricas originais
deep = Concatenate(name='deep_input')([
    pickup_lon,
    pickup_lat,
    dropoff_lon,
    dropoff_lat,
    pd_flat
])
# Shape: (batch_size, 14)

# Camadas densas
for num_nodes in [32, 8]:
    deep = Dense(num_nodes, activation='relu')(deep)
# Shape final: (batch_size, 8)
```

**Características:**
- Features densas (embeddings + numéricas)
- Múltiplas camadas não-lineares (DNNs)
- Generaliza para combinações não vistas

### 4. Combinação Final

```python
# Concatenar wide e deep
concat = Concatenate(name='concatenate')([deep, wide])
# Shape: (batch_size, 8 + 84099) = (batch_size, 84107)

# Output layer
output = Dense(1, activation=None, name='output')(concat)

# Criar modelo
model = Model(inputs=list(inputs.values()), outputs=output)
```

### 5. Por que Wide & Deep Funciona?

| Componente | Wide | Deep |
|------------|------|------|
| **Tipo de Features** | Sparse, crossed | Dense, embedded |
| **Aprendizado** | Memorização | Generalização |
| **Força** | Padrões específicos frequentes | Padrões gerais raros |
| **Fraqueza** | Não generaliza para novos dados | Pode ignorar padrões específicos |
| **Uso** | Recommender systems, ads | Computer vision, NLP |

**Juntos:**
- Wide captura "exceções" e padrões muito específicos
- Deep captura padrões gerais e generaliza
- Resultado: Melhor performance que cada um sozinho

---

## ☁️ PARTE 6: Training em Escala com Vertex AI

### 1. ML Requirements: Composability, Portability, Scalability

#### **Composability (Composabilidade)**
**Conceito**: Combinar componentes modulares para criar pipelines complexos

```
Data Ingestion → Preprocessing → Training → Evaluation → Deployment
```

**Vantagens:**
- Reutilização de componentes
- Fácil manutenção
- Testing independente de cada etapa

**Exemplo com Keras:**
```python
# Componentes reutilizáveis
preprocessing_model = create_preprocessing_layers()
training_model = create_dnn_model()

# Compor
full_model = Sequential([preprocessing_model, training_model])
```

#### **Portability (Portabilidade)**
**Conceito**: Código funciona em qualquer ambiente (local, cloud, diferentes clouds)

**Ferramentas:**
- **Docker**: Encapsula dependências
- **SavedModel**: Formato padrão TensorFlow
- **Kubeflow/Vertex AI**: Orquestração agnóstica

**Exemplo:**
```python
# Local
model.fit(local_data)

# Vertex AI (mesmo código!)
model.fit(gcs_data)
```

#### **Scalability (Escalabilidade)**
**Conceito**: Lidar com datasets e modelos cada vez maiores

**Estratégias:**
- **Data Parallelism**: Distribuir batches entre GPUs
- **Model Parallelism**: Distribuir camadas entre devices
- **Distributed Training**: Múltiplas máquinas

**Vertex AI Benefits:**
- Auto-scaling de recursos
- Managed infrastructure
- GPUs/TPUs on-demand

### 2. Vertex AI Training Service

#### Workflow Completo

```
1. Package Code → 2. Upload to GCS → 3. Submit Training Job → 4. Monitor → 5. Deploy
```

#### Passo 1: Organizar Código Python

**Estrutura de diretório:**
```
trainer/
├── __init__.py
├── task.py        # Entry point
└── model.py       # Model definition

setup.py           # Package config
```

**setup.py:**
```python
from setuptools import setup, find_packages

setup(
    name='taxifare-trainer',
    version='1.0',
    packages=find_packages(),
    install_requires=[
        'tensorflow==2.15.0',
        'pandas',
        'numpy'
    ]
)
```

**task.py:**
```python
import argparse
from trainer import model

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()

    model.train_and_evaluate(args)
```

#### Passo 2: Export e Upload para GCS

```python
# Exportar modelo
model.export('gs://my-bucket/models/taxi-{timestamp}')

# Upload código
!gsutil cp -r trainer/ gs://my-bucket/trainer/
```

#### Passo 3: Submit Training Job (Veremos no Dia 4)

```python
from google.cloud import aiplatform

job = aiplatform.CustomTrainingJob(
    display_name='taxi-training',
    script_path='trainer/task.py',
    container_uri='gcr.io/cloud-aiplatform/training/tf-cpu.2-15:latest',
    requirements=['pandas', 'numpy']
)

job.run(
    args=['--learning-rate=0.001', '--batch-size=64'],
    machine_type='n1-standard-4',
    accelerator_type='NVIDIA_TESLA_T4',
    accelerator_count=1
)
```

### 3. Deploy e Predict com Vertex AI

#### Upload Model
```python
uploaded_model = aiplatform.Model.upload(
    display_name='taxifare-model',
    artifact_uri='gs://my-bucket/models/taxi-20251112',
    serving_container_image_uri='us-docker.pkg.dev/vertex-ai/prediction/tf2-cpu.2-15:latest'
)
```

#### Deploy to Endpoint
```python
endpoint = uploaded_model.deploy(
    machine_type='n1-standard-2',
    min_replica_count=1,
    max_replica_count=5,
    accelerator_type=None
)
```

**Parâmetros:**
- `machine_type`: Tipo de VM (n1-standard-2, n1-highmem-4, etc.)
- `min_replica_count`: Mínimo de instâncias (1 para sempre disponível)
- `max_replica_count`: Máximo para auto-scaling
- `accelerator_type`: GPU (NVIDIA_TESLA_T4, NVIDIA_TESLA_V100, etc.)

#### Online Predictions
```python
instances = [
    {"input_layer": [-73.982683, 40.742104, -73.983766, 40.755174]}
]

predictions = endpoint.predict(instances)
print(predictions)
# Prediction(predictions=[[11.175]], ...)
```

#### Cleanup (IMPORTANTE!)
```python
# Undeploy (para de cobrar por hora)
endpoint.undeploy_all()

# Deletar endpoint
endpoint.delete()
```

**💰 Custos:**
- Endpoint deployado: ~$0.08/hora por node (n1-standard-2)
- Com GPU: +$0.45/hora (NVIDIA Tesla T4)
- **Sempre delete quando não usar!**

---

## 🐳 PARTE 7: Introdução ao Docker

### 1. O que é Docker?

**Conceito**: Plataforma para empacotar aplicações e suas dependências em containers

#### Analogia: Containers de Shipping
- **Aplicação** = Carga
- **Docker Image** = Container padrão
- **Docker Container** = Container em operação
- **Docker Hub/Artifact Registry** = Porto de containers

#### Vantagens
- ✅ **Consistência**: "Funciona na minha máquina" → "Funciona em qualquer máquina"
- ✅ **Isolamento**: Cada container tem suas próprias dependências
- ✅ **Portabilidade**: Roda em local, cloud, qualquer OS
- ✅ **Eficiência**: Mais leve que VMs

### 2. Conceitos Fundamentais

#### Docker Image
- Template read-only para criar containers
- Contém: código, runtime, bibliotecas, variáveis de ambiente
- Construída a partir de um `Dockerfile`

#### Docker Container
- Instância executável de uma image
- Pode criar múltiplos containers da mesma image
- Isolado de outros containers

#### Dockerfile
- Arquivo de texto com instruções para buildar uma image
- Cada instrução cria uma "layer"

### 3. Comandos Básicos do Docker

#### Ver Images Locais
```bash
docker images
```

#### Pull Image do Registry
```bash
docker pull hello-world
docker pull python:3.10
docker pull tensorflow/tensorflow:2.15.0
```

#### Run Container
```bash
# Simples
docker run hello-world

# Com porta mapeada
docker run -p 4000:80 --name my-app node-app:0.1

# Em background (detached)
docker run -p 4000:80 --name my-app -d node-app:0.1
```

**Parâmetros:**
- `-p HOST_PORT:CONTAINER_PORT`: Mapeia portas
- `--name`: Nome do container
- `-d`: Detached mode (background)
- `-it`: Interactive terminal

#### Ver Containers Rodando
```bash
docker ps              # Apenas rodando
docker ps -a           # Todos (incluindo parados)
```

#### Logs de Container
```bash
docker logs <container_id>
docker logs -f <container_id>  # Follow (real-time)
```

#### Parar e Remover Container
```bash
docker stop my-app
docker rm my-app

# Ou em um comando
docker stop my-app && docker rm my-app
```

#### Remover Images
```bash
docker rmi node-app:0.1
docker rmi -f hello-world  # Force
```

### 4. Criar Dockerfile

#### Exemplo: Node.js App

**Dockerfile** (`intro.docker`):
```dockerfile
# Use imagem base oficial
FROM node:6

# Set working directory
WORKDIR /app

# Copy código para container
ADD . /app

# Expor porta
EXPOSE 80

# Comando ao iniciar container
CMD ["node", "./src/app.js"]
```

**Instruções:**
- `FROM`: Imagem base
- `WORKDIR`: Diretório de trabalho
- `ADD`/`COPY`: Copiar arquivos
- `RUN`: Executar comandos (ex: `pip install`)
- `EXPOSE`: Documentar porta (não mapeia!)
- `CMD`: Comando default ao iniciar

#### Build Image
```bash
docker build -t node-app:0.1 -f dockerfiles/intro.docker .
```

**Parâmetros:**
- `-t`: Tag (nome:versão)
- `-f`: Dockerfile (default: `Dockerfile`)
- `.`: Build context (diretório atual)

### 5. Google Artifact Registry

#### Por que usar?
- Repositório privado de Docker images
- Integrado com Google Cloud (IAM, logging)
- Mais rápido que Docker Hub em GCP
- Scan de vulnerabilidades

#### Tag para Artifact Registry
```bash
# Formato: LOCATION-docker.pkg.dev/PROJECT/REPO/IMAGE:TAG
docker tag node-app:0.2 \
  us-docker.pkg.dev/my-project/asl-artifact-repo/node-app:0.2
```

#### Autenticar Docker
```bash
gcloud auth print-access-token | \
  docker login -u oauth2accesstoken \
  --password-stdin https://us-docker.pkg.dev
```

#### Push para Artifact Registry
```bash
docker push us-docker.pkg.dev/my-project/asl-artifact-repo/node-app:0.2
```

#### Pull de Artifact Registry
```bash
docker pull us-docker.pkg.dev/my-project/asl-artifact-repo/node-app:0.2
```

### 6. Docker para ML com Vertex AI

#### Dockerfile para Training

```dockerfile
FROM tensorflow/tensorflow:2.15.0

# Install dependencies
RUN pip install pandas numpy google-cloud-aiplatform

# Copy training code
COPY trainer/ /trainer/

# Set entrypoint
ENTRYPOINT ["python", "-m", "trainer.task"]
```

#### Build e Push
```bash
# Build
docker build -t us-docker.pkg.dev/my-project/ml-repo/trainer:v1 .

# Push
docker push us-docker.pkg.dev/my-project/ml-repo/trainer:v1
```

#### Usar com Vertex AI
```python
job = aiplatform.CustomContainerTrainingJob(
    display_name='custom-container-training',
    container_uri='us-docker.pkg.dev/my-project/ml-repo/trainer:v1'
)

job.run(args=['--epochs=10', '--batch-size=64'])
```

---

## 🔑 Key Takeaways do Dia 3

### Feature Engineering
1. ✅ **Boa feature** = Relacionada ao objetivo + Conhecida em prod + Exemplos suficientes + Importância numérica + Insight humano
2. ✅ **Diferentes problemas** no mesmo domínio precisam de features diferentes
3. ✅ **Normalização** é essencial: features devem ter ranges similares
4. ✅ **Feature crossing** captura interações complexas entre features
5. ✅ **HashedCrossing** controla explosão de dimensionalidade com hashing

### Embeddings
6. ✅ **Embeddings** reduzem alta dimensionalidade (10k → 50 dims)
7. ✅ **One-hot** é sparse e grande; **Embeddings** são densos e compactos
8. ✅ **Regra da raiz quarta**: `embedding_dim = ⁴√num_categorias`
9. ✅ **Embeddings aprendem** similaridades durante treinamento
10. ✅ **Lookup table** mapeia categoria_id → vetor denso

### Keras Preprocessing Layers
11. ✅ **TextVectorization**: Texto → Sequências numéricas
12. ✅ **StringLookup/IntegerLookup**: Categorias → IDs
13. ✅ **Normalization**: Auto-normaliza com estatísticas salvas
14. ✅ **Discretization**: Contínuo → Buckets categóricos
15. ✅ **CategoryEncoding**: Inteiros → One-hot
16. ✅ **Vantagem**: Pré-processamento exportado com o modelo

### Wide & Deep
17. ✅ **Wide path**: Memorização com features cruzadas (one-hot)
18. ✅ **Deep path**: Generalização com embeddings + DNN
19. ✅ **Combinação**: Melhor performance que cada um sozinho
20. ✅ **Functional API**: Necessária para arquiteturas complexas

### Vertex AI
21. ✅ **3 Requirements ML**: Composability, Portability, Scalability
22. ✅ **Vertex AI Training**: Treina modelos em escala na cloud
23. ✅ **Vertex AI Prediction**: Deploy modelos como endpoints
24. ✅ **Auto-scaling**: Min/max replica count
25. ✅ **Cleanup**: Sempre undeploy e delete endpoints!

### Docker
26. ✅ **Docker** empacota aplicação + dependências
27. ✅ **Dockerfile** define como buildar image
28. ✅ **Artifact Registry**: Repositório privado Google Cloud
29. ✅ **Portabilidade**: Mesmo container roda local ou cloud
30. ✅ **Vertex AI** usa Docker containers para custom training

---

## 💡 Conceitos Importantes para Memorizar

### 1. Pipeline de Feature Engineering

```
Raw Data
   ↓
Normalization (ranges similares)
   ↓
Bucketization (contínuo → categórico)
   ↓
Feature Crossing (capturar interações)
   ↓
Hashing (controlar dimensionalidade)
   ↓
Embedding (alto → baixo dimensões)
   ↓
Model Input
```

### 2. Quando Usar Cada Técnica

| Técnica | Quando Usar |
|---------|------------|
| **Normalization** | Sempre para features numéricas |
| **Discretization** | Lat/lon, idade, preço (capturar não-linearidades) |
| **HashedCrossing** | Combinar múltiplas categóricas |
| **Embedding** | Categorias com alta cardinalidade (>100) |
| **One-Hot** | Categorias com baixa cardinalidade (<50) |
| **Wide & Deep** | Recommender systems, ranking |

### 3. Vertex AI: 3 Passos para Deploy

```python
# 1. Upload Model
model = aiplatform.Model.upload(
    artifact_uri='gs://bucket/model',
    serving_container_image_uri='...'
)

# 2. Deploy to Endpoint
endpoint = model.deploy(
    machine_type='n1-standard-2',
    min_replica_count=1
)

# 3. Predict
predictions = endpoint.predict(instances)

# CLEANUP!
endpoint.undeploy_all()
endpoint.delete()
```

### 4. Docker Workflow

```
Write Dockerfile → docker build → docker tag → docker push (Artifact Registry)
                                                       ↓
                                               Vertex AI pulls → Runs container
```

---

## 🎯 Checklist de Aprendizado - Dia 3

### Feature Engineering
- [x] Entendo os 5 critérios de uma boa feature
- [x] Sei que problemas diferentes precisam de features diferentes
- [x] Compreendo por que normalizar (ranges similares)
- [x] Sei criar feature crosses manualmente
- [x] Entendo como HashedCrossing controla dimensionalidade
- [x] Sei quando usar hashing vs one-hot

### Embeddings
- [x] Compreendo o problema de alta dimensionalidade
- [x] Entendo como embeddings funcionam (lookup table)
- [x] Sei aplicar a regra da raiz quarta
- [x] Conheço vantagens: compacto, aprende similaridades
- [x] Sei escolher dimensão de embedding apropriada

### Keras Preprocessing Layers
- [x] Usei TextVectorization para texto
- [x] Apliquei StringLookup/IntegerLookup
- [x] Normalizei com Normalization layer
- [x] Bucketizei com Discretization
- [x] Fiz one-hot com CategoryEncoding
- [x] Integrei preprocessing no modelo exportado

### Wide & Deep
- [x] Implementei Wide path (memorização)
- [x] Implementei Deep path (generalização)
- [x] Combinei ambos com Concatenate
- [x] Usei Functional API para arquitetura complexa
- [x] Entendo por que Wide & Deep performa melhor

### Vertex AI
- [x] Entendo Composability, Portability, Scalability
- [x] Exportei modelo com model.export()
- [x] Fiz upload com aiplatform.Model.upload()
- [x] Deployei endpoint com model.deploy()
- [x] Fiz predições online com endpoint.predict()
- [x] Limpei recursos (undeploy + delete)

### Docker
- [x] Escrevi um Dockerfile básico
- [x] Buildi image com docker build
- [x] Rodei container com docker run
- [x] Mapeei portas com -p
- [x] Tagueei para Artifact Registry
- [x] Fiz push/pull de Artifact Registry
- [x] Entendo como Docker se integra com Vertex AI

---

## 📊 Comparação: Sequential vs Functional API

| Aspecto | Sequential API | Functional API |
|---------|----------------|----------------|
| **Uso** | Dia 2 (modelo simples) | Dia 3 (Wide & Deep) |
| **Sintaxe** | `Sequential([layer1, layer2])` | `layer2(layer1(input))` |
| **Inputs** | 1 input único | Múltiplos inputs (dict) |
| **Outputs** | 1 output | Múltiplos outputs possíveis |
| **Topologia** | Linear (camada → camada) | Complexa (branches, merge) |
| **Shared Layers** | Não | Sim |
| **Exemplo** | DNN simples | Wide & Deep, ResNet, Siamese |

---

## 🚀 Próximos Passos

### Para aprofundar o Dia 3:

#### 1. Experimente Feature Engineering
- Teste diferentes números de buckets (8, 16, 32)
- Compare performance com/sem feature crossing
- Adicione mais features (dia da semana, distância euclidiana)
- Visualize embeddings aprendidos com TensorBoard

#### 2. Otimize Wide & Deep
- Teste diferentes dimensões de embedding (5, 10, 20)
- Varie arquitetura deep (camadas, neurônios)
- Compare Wide only vs Deep only vs Wide & Deep
- Adicione Dropout para regularização

#### 3. Docker Prático
- Crie Dockerfile para seu próprio modelo
- Push para Artifact Registry
- Execute container localmente
- Teste diferentes base images (tensorflow, python, alpine)

#### 4. Vertex AI Deployment
- Deploy modelo com GPU (NVIDIA_TESLA_T4)
- Configure auto-scaling (min=1, max=5)
- Teste latência com diferentes machine_types
- Monitore custos no Cloud Console

### Preparação para o Dia 4:

**Foco**: Training Jobs no Vertex AI
- Submeter custom training jobs
- Hyperparameter tuning automático
- Distributed training
- Monitoring com TensorBoard no Cloud

---

## 📚 Recursos Complementares

### Documentação Oficial
- [Keras Preprocessing Layers](https://keras.io/guides/preprocessing_layers/)
- [Wide & Deep Paper](https://arxiv.org/abs/1606.07792)
- [Embeddings Guide](https://www.tensorflow.org/text/guide/word_embeddings)
- [Vertex AI Training](https://cloud.google.com/vertex-ai/docs/training/overview)
- [Docker Documentation](https://docs.docker.com/)

### Tutoriais Recomendados
- [Feature Engineering Best Practices](https://developers.google.com/machine-learning/crash-course/representation/feature-engineering)
- [Keras Functional API Guide](https://keras.io/guides/functional_api/)
- [Vertex AI Quickstart](https://cloud.google.com/vertex-ai/docs/start/introduction-unified-platform)
- [Docker for ML](https://mlinproduction.com/docker-for-ml-part-1/)

### Papers Importantes
- [Wide & Deep Learning](https://arxiv.org/abs/1606.07792)
- [Neural Collaborative Filtering](https://arxiv.org/abs/1708.05031)
- [Feature Engineering for ML](https://www.oreilly.com/library/view/feature-engineering-for/9781491953235/)

---

## 🔍 Debugging e Troubleshooting

### Problemas Comuns e Soluções

#### 1. Embedding: "Index out of bounds"
```python
# ❌ RUIM
embedding = Embedding(input_dim=100, output_dim=10)
# Input: categoria_id = 150 → ERROR!

# ✅ BOM: Certifique-se input_dim > max(categoria_id)
max_id = max(category_ids)
embedding = Embedding(input_dim=max_id + 1, output_dim=10)
```

#### 2. HashedCrossing: Muitas colisões
```python
# ❌ RUIM: num_bins muito pequeno
hashed = HashedCrossing(num_bins=10)  # Muitas colisões!

# ✅ BOM: num_bins ~ número de combinações únicas / 2
num_combinations = len(pickup_buckets) * len(dropoff_buckets)
hashed = HashedCrossing(num_bins=num_combinations // 2)
```

#### 3. Vertex AI: Endpoint deployment falha
```python
# Verifique:
# 1. Imagem de serving existe?
print(SERVING_CONTAINER_IMAGE_URI)

# 2. Modelo foi exportado corretamente?
!gsutil ls gs://bucket/model/

# 3. Região está correta?
print(REGION)  # Deve ser mesma do bucket

# 4. Quotas suficientes?
# Console → IAM → Quotas
```

#### 4. Docker: Build falha
```bash
# Verifique:
# 1. Dockerfile está no diretório correto?
ls -la Dockerfile

# 2. Context correto?
docker build -t myimage .  # '.' = context

# 3. Cache corrompido?
docker build --no-cache -t myimage .

# 4. Limpar images antigas
docker system prune -a
```

---

**🎉 Parabéns por completar o Dia 3!**

Você agora domina **Feature Engineering** avançado, sabe criar arquiteturas complexas como **Wide & Deep**, compreende **Embeddings** e sua dimensionalidade, conhece as poderosas **Keras Preprocessing Layers**, e está preparado para treinar modelos em escala com **Vertex AI** e **Docker**!

---

**Última atualização**: 2025-01-10
**Tempo de estudo estimado**: 8-10 horas
**Dificuldade**: ⭐⭐⭐⭐⚪ (Avançado)
