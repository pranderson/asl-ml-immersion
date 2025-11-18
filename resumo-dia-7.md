# Resumo Detalhado - Dia 7: Redes Neurais Recorrentes (RNN) e Modelos de Texto

## 30 Principais Insights

### Recurrent Neural Networks (RNN) (1-10)
1. **RNNs processam sequências elemento por elemento**, mantendo um estado oculto interno que representa o histórico dos elementos passados
2. **Hidden State (Estado Oculto)** atua como memória da rede, capturando informações de elementos anteriores da sequência
3. **Vanilla RNN** sofre de vanishing/exploding gradients, tornando difícil aprender dependências de longo prazo
4. **LSTM (Long Short-Term Memory)** resolve problemas de gradiente através de três gates: Forget, Input e Output
5. **Forget Gate** usa sigmoid para decidir quanto da memória de longo prazo anterior deve ser propagada (0% a 100%)
6. **Input Gate** combina sigmoid (quanto adicionar) e tanh (valor a adicionar) para atualizar a memória de longo prazo
7. **Output Gate** usa memória de longo prazo + hidden state para decidir o que expor como saída
8. **GRU (Gated Recurrent Unit)** é versão simplificada da LSTM com apenas 2 gates, mais rápida mas geralmente menos poderosa
9. **Return Sequences** controla se LSTM retorna apenas último output (False) ou todos outputs intermediários (True) para camadas subsequentes
10. **Multi-layer RNN** empilha múltiplas camadas RNN para aprender features mais complexas em dados sequenciais

### CNN 1D para Time Series (11-15)
11. **Conv1D** aplica convoluções unidimensionais em sequências temporais, diferente de Conv2D para imagens
12. **Convolutional Filters** aprendem a detectar padrões específicos: spikes, drops, trends em séries temporais
13. **Kernel Size** define tamanho da janela que desliza sobre a sequência (ex: kernel_size=5 usa 5 elementos)
14. **Padding='valid'** significa que filtro move apenas sobre dados originais, sem adicionar elementos vazios
15. **Hybrid Models (CNN+RNN)** combinam extração de features com convoluções e modelagem de dependências temporais

### Text Processing e NLP (16-25)
16. **Tokenization** divide texto em unidades menores (tokens) - palavras, subwords ou caracteres
17. **Vocabulary** é mapeamento token→integer criado a partir do corpus de treinamento
18. **TextVectorization Layer** do Keras automatiza tokenization + integerization com método adapt()
19. **Embeddings** transformam vetores esparsos (one-hot) em vetores densos de dimensão menor
20. **Embedding Dimension** controla tamanho do vetor denso (ex: 128 dimensões por token)
21. **Sequence Padding** garante que todas sequências tenham comprimento constante adicionando tokens especiais
22. **Bag-of-Words approach** calcula média dos embeddings, perdendo ordem mas simplificando modelo
23. **GRU for Text** processa sequência de embeddings mantendo ordem e capturando dependências entre tokens
24. **Conv1D for Text** pode detectar n-grams e patterns locais em sequências de texto
25. **Multi-class Text Classification** usa categorical crossentropy + softmax para prever classes (ex: GitHub/NYTimes/TechCrunch)

### Model Architecture Design (26-30)
26. **Sequential API** do Keras permite construir modelos layer-by-layer de forma intuitiva
27. **Learning Rate** crítico para convergência: 0.001 comum para Adam, 0.0001 para RNN/LSTM
28. **Regularization L1** penaliza pesos grandes, evitando overfitting (comum em última camada)
29. **Batch Size** afeta velocidade e estabilidade: 300-1000 comum para dados tabulares/texto
30. **Model Comparison** sempre comparar com baseline simples (ex: prever classe majoritária) para validar ganhos

---

## 1. Recurrent Neural Networks (RNN) - Fundamentos

### O que são RNNs?

**RNNs** são redes neurais especializadas em processar **sequências** onde a ordem importa. Diferente de DNNs que processam entrada completa de uma vez, RNNs processam **elemento por elemento**, mantendo um **estado interno**.

### Conceito Principal: Hidden State

```
Sequência: [x₀, x₁, x₂, x₃, ...]

RNN Cell:
┌─────────────────────┐
│  Input: xₜ          │
│  Hidden State: hₜ₋₁ │
│  ──────────────     │
│  Output: yₜ         │
│  New Hidden: hₜ     │
└─────────────────────┘

h₀ = initial state (geralmente zeros)
h₁ = f(x₁, h₀)
h₂ = f(x₂, h₁)
h₃ = f(x₃, h₂)
...
```

**Hidden state (hₜ)** atua como **memória** da rede:
- Captura informações de todos elementos anteriores
- É usado junto com nova entrada para produzir output
- É atualizado a cada passo da sequência

### Visualização: RNN Unrolled

```python
# Visão "dobrada" (como é implementado)
┌──────┐
│ RNN  │←──┐
│ Cell │   │  (feedback loop)
└──────┘───┘

# Visão "desdobrada" (como funciona na prática)
     x₁        x₂        x₃        x₄
     ↓         ↓         ↓         ↓
   ┌───┐     ┌───┐     ┌───┐     ┌───┐
h₀→│RNN│─h₁→│RNN│─h₂→│RNN│─h₃→│RNN│─h₄
   └───┘     └───┘     └───┘     └───┘
     ↓         ↓         ↓         ↓
     y₁        y₂        y₃        y₄
```

**Importante:** É a **mesma célula RNN** com os **mesmos pesos** usada múltiplas vezes!

### Problema: Vanishing/Exploding Gradients

**Vanilla RNN** tem problemas graves:

```python
# Vanishing Gradient (gradiente desaparece)
Peso w = 0.5
Após 5 passos: 0.5^5 = 0.03125
Após 10 passos: 0.5^10 = 0.00098
Após 20 passos: 0.5^20 ≈ 0.000001  # Gradiente quase zero!

# Exploding Gradient (gradiente explode)
Peso w = 2.0
Após 5 passos: 2^5 = 32
Após 10 passos: 2^10 = 1024
Após 20 passos: 2^20 = 1,048,576  # Gradiente explode!
```

**Por que acontece?**
- RNN é equivalente a rede profunda com 20+ camadas (para sequência de 20 elementos)
- Backpropagation multiplica gradientes através de muitas camadas
- Chain rule: ∂L/∂w = ∂L/∂h₂₀ × ∂h₂₀/∂h₁₉ × ... × ∂h₁/∂w

**Resultado:** Vanilla RNN não consegue aprender dependências de longo prazo!

---

## 2. LSTM (Long Short-Term Memory)

### Arquitetura LSTM

LSTM resolve problemas de gradient com arquitetura sofisticada baseada em **gates**:

```
Inputs:
- xₜ: entrada atual
- hₜ₋₁: hidden state anterior (short-term memory)
- Cₜ₋₁: cell state anterior (long-term memory)

Outputs:
- yₜ: saída
- hₜ: novo hidden state
- Cₜ: novo cell state

3 Gates:
1. Forget Gate (verde) - o que esquecer
2. Input Gate (azul) - o que adicionar
3. Output Gate (vermelho) - o que expor
```

### Forget Gate - O que Esquecer?

```python
# Forget Gate decide % da memória de longo prazo a manter

fₜ = σ(Wf · [hₜ₋₁, xₜ] + bf)

# σ = sigmoid: output entre 0 e 1
# 0 = esquecer completamente
# 1 = manter completamente

Cₜ_temp = fₜ ⊙ Cₜ₋₁  # ⊙ = element-wise multiplication
```

**Exemplo:**
```python
Cₜ₋₁ = [0.8, 0.5, 0.3]  # Memória anterior
fₜ = [0.9, 0.1, 0.5]     # Output do forget gate

Cₜ_temp = [0.72, 0.05, 0.15]  # 90%, 10%, 50% mantidos
```

### Input Gate - O que Adicionar?

```python
# Input Gate tem 2 partes:

# 1. Sigmoid: decide QUANTO adicionar (0% a 100%)
iₜ = σ(Wi · [hₜ₋₁, xₜ] + bi)

# 2. Tanh: decide O QUE adicionar (valor entre -1 e 1)
C̃ₜ = tanh(WC · [hₜ₋₁, xₜ] + bC)

# Combinar para adicionar nova informação
Cₜ = fₜ ⊙ Cₜ₋₁ + iₜ ⊙ C̃ₜ
     ↑              ↑
  (esquecido)   (adicionado)
```

**Por que 2 activation functions?**
- **Sigmoid**: controla *percentual* (porta de 0% a 100%)
- **Tanh**: controla *valor* (pode ser negativo ou positivo)

### Output Gate - O que Expor?

```python
# Output Gate decide o que da memória vai para saída

# 1. Processar memória de longo prazo
Cₜ_processed = tanh(Cₜ)

# 2. Decidir % a expor
oₜ = σ(Wo · [hₜ₋₁, xₜ] + bo)

# 3. Gerar saída e novo hidden state
hₜ = oₜ ⊙ tanh(Cₜ)
```

### LSTM Completo - Código Keras

```python
import keras
from keras.layers import LSTM, Dense

# Criar modelo LSTM simples
model = keras.Sequential([
    # Input shape: (batch_size, timesteps, features)
    LSTM(units=64, input_shape=(260, 1)),  # 64 hidden units
    Dense(units=3, activation='softmax')    # 3 classes
])

# LSTM Layer abstrai toda complexidade interna!
# Keras cuida de todos os gates automaticamente
```

### LSTM Multi-layer

```python
# LSTM empilhada (stacked LSTM)
model = keras.Sequential([
    # Primeira LSTM: return_sequences=True para passar sequência completa
    LSTM(units=64, return_sequences=True, input_shape=(260, 1)),

    # Segunda LSTM: return_sequences=False para retornar apenas último output
    LSTM(units=32, return_sequences=False),

    Dense(units=3, activation='softmax')
])

# return_sequences=True:  output shape (batch, timesteps, 64)
# return_sequences=False: output shape (batch, 64)
```

### Comparison: Activation Functions

| Function | Range | Formula | Uso na LSTM |
|----------|-------|---------|-------------|
| **Sigmoid (σ)** | 0 to 1 | 1/(1+e^-x) | Gates (quanto/percentual) |
| **Tanh** | -1 to 1 | (e^x - e^-x)/(e^x + e^-x) | Valores (positivos e negativos) |
| **ReLU** | 0 to ∞ | max(0, x) | Não usada em LSTM gates |

**Por que não ReLU em LSTM?**
- Sigmoid fornece "soft gate" (valores gradualmente entre 0 e 1)
- ReLU seria "hard threshold" (0 ou valor alto)
- Sigmoid permite gradientes fluírem melhor através dos gates

---

## 3. GRU (Gated Recurrent Unit)

### GRU vs LSTM

```
LSTM: 3 gates, 2 estados (cell state + hidden state)
GRU:  2 gates, 1 estado (apenas hidden state)

GRU é SIMPLIFICAÇÃO da LSTM:
- Menos parâmetros → treina mais rápido
- Menos complexidade → menos propenso a overfit
- Performance similar em muitos casos
```

### Implementação GRU

```python
from keras.layers import GRU

# GRU simples
model = keras.Sequential([
    GRU(units=64, input_shape=(260, 1)),
    Dense(units=3, activation='softmax')
])

# GRU multi-layer
model = keras.Sequential([
    GRU(units=64, return_sequences=True, input_shape=(260, 1)),
    GRU(units=32, return_sequences=False),
    Dense(units=3, activation='softmax')
])
```

### Quando usar LSTM vs GRU?

| Aspecto | LSTM | GRU |
|---------|------|-----|
| **Parâmetros** | Mais (4 weight matrices) | Menos (3 weight matrices) |
| **Velocidade** | Mais lento | Mais rápido |
| **Memória** | Mais memória | Menos memória |
| **Poder** | Melhor para long dependencies | Suficiente para most cases |
| **Uso Geral** | Quando precisa máximo poder | Baseline rápido, datasets menores |
| **Overfitting** | Mais propenso | Menos propenso |

**Recomendação:** Comece com GRU. Se não funciona bem, tente LSTM.

---

## 4. CNN 1D para Time Series

### Por que CNN para Séries Temporais?

```
Imagem:     2D data (altura × largura)
            ↓
            Conv2D (filtro 2D)

Time Series: 1D data (tempo)
            ↓
            Conv1D (filtro 1D)
```

**Benefícios:**
- **Feature extraction automática** (não precisa engenheirar manualmente)
- **Local patterns detection** (spikes, drops, trends)
- **Invariância translacional** (detecta pattern em qualquer posição)
- **Menos parâmetros** que RNN (mais rápido)

### Como Conv1D Funciona

```python
# Exemplo: detectar queda (drop)
Sequência: [100, 102, 101, 95, 85, 87, 88]
                        ↑
                    queda aqui

# Filtro que detecta queda:
kernel = [0.3, 0.0, -0.3]
#         ↑    ↑     ↑
#       passado meio futuro

# Aplicar filtro:
Passo 1: [100, 102, 101] × [0.3, 0.0, -0.3] = 30.0 + 0 - 30.3 = -0.3
Passo 2: [102, 101, 95]  × [0.3, 0.0, -0.3] = 30.6 + 0 - 28.5 = +2.1
Passo 3: [101, 95, 85]   × [0.3, 0.0, -0.3] = 30.3 + 0 - 25.5 = +4.8 ← Maior!
Passo 4: [95, 85, 87]    × [0.3, 0.0, -0.3] = 28.5 + 0 - 26.1 = +2.4
```

**Resultado:** Filtro detecta queda no Passo 3 (maior valor positivo)!

### Tipos de Filtros

| Tipo de Filtro | Exemplo de Kernel | Detecta |
|----------------|-------------------|---------|
| **Average** | [0.5, 0.5, 0.5, 0.5, 0.5] | Média móvel (suavização) |
| **Drop** | [0.3, 0.0, -0.3] | Quedas abruptas |
| **Spike** | [-0.3, 0.0, 0.3] | Aumentos abruptos |
| **Edge** | [1, 1, -1, -1] | Transições |
| **Trend** | [-0.2, -0.1, 0.0, 0.1, 0.2] | Tendências crescentes |

**Importante:** Na prática, esses valores são **aprendidos** durante treinamento!

### Conv1D em Keras

```python
from keras.layers import Conv1D, MaxPool1D, Flatten

model = keras.Sequential([
    # Reshape para (batch, timesteps, channels)
    keras.layers.Reshape(target_shape=(260, 1)),

    # Conv1D layer
    Conv1D(
        filters=5,           # Número de filtros (detectam diferentes features)
        kernel_size=5,       # Tamanho da janela deslizante
        strides=2,           # Quantos passos mover a cada iteração
        padding='valid',     # 'valid' = sem padding, 'same' = com padding
        activation='relu'
    ),

    # Max Pooling (downsampling)
    MaxPool1D(pool_size=2),

    # Flatten para conectar a Dense layers
    Flatten(),

    Dense(units=64, activation='relu'),
    Dense(units=3, activation='softmax')
])
```

### Hiperparâmetros Conv1D

```python
# Kernel Size (tamanho do filtro)
kernel_size=3   # Janela pequena (local patterns)
kernel_size=5   # Janela média
kernel_size=11  # Janela grande (long-range patterns)

# Filters (número de filtros)
filters=5       # Poucos filtros (features simples)
filters=64      # Muitos filtros (features complexas)

# Strides (passo)
strides=1       # Move 1 posição (mais detalhado, mais lento)
strides=2       # Move 2 posições (downsampling, mais rápido)

# Padding
padding='valid' # Sem padding (output menor que input)
padding='same'  # Com padding (output mesmo tamanho que input)
```

### Calculando Output Shape

```python
# Fórmula para Conv1D output length:
output_length = (input_length - kernel_size) / strides + 1

# Exemplo:
input_length = 260
kernel_size = 5
strides = 2
padding = 'valid'

output_length = (260 - 5) / 2 + 1 = 128.5 → 128

# Com padding='same' e strides=1:
output_length = input_length = 260
```

---

## 5. Modelos Híbridos: CNN + RNN

### Approach 1: CNN features → RNN

**Ideia:** CNN extrai features, RNN modela dependências temporais

```python
model = keras.Sequential([
    # Reshape
    keras.layers.Reshape(target_shape=(260, 1)),

    # CNN para extrair features
    Conv1D(filters=20, kernel_size=4, strides=2, padding='valid'),
    MaxPool1D(pool_size=2),

    # RNN para modelar dependências
    LSTM(units=130, return_sequences=False),

    # Classificador
    Dense(units=3, activation='softmax')
])

# Fluxo:
# Input (260 timesteps)
#   ↓ Conv1D
# Features (128 timesteps × 20 filters)
#   ↓ MaxPool
# Features (64 timesteps × 20 filters)
#   ↓ LSTM
# Hidden state (130 units)
#   ↓ Dense
# Predictions (3 classes)
```

**Vantagens:**
- CNN aprende features relevantes automaticamente
- RNN captura long-range dependencies nas features extraídas
- Menos parâmetros que RNN puro em sequência completa

### Approach 2: RNN features → CNN

**Ideia:** RNN processa sequência, CNN extrai patterns das representações RNN

```python
model = keras.Sequential([
    # Reshape
    keras.layers.Reshape(target_shape=(260, 1)),

    # Multi-layer RNN (retornar todas sequências)
    LSTM(units=8, return_sequences=True),
    LSTM(units=4, return_sequences=True),

    # CNN em cima das features RNN
    Conv1D(filters=5, kernel_size=3, strides=2, padding='valid'),
    MaxPool1D(pool_size=4),

    # Flatten e classificar
    Flatten(),
    Dense(units=8, activation='relu'),
    Dense(units=3, activation='softmax')
])

# Fluxo:
# Input (260 timesteps)
#   ↓ LSTM (return_sequences=True)
# RNN outputs (260 timesteps × 8 units)
#   ↓ LSTM (return_sequences=True)
# RNN outputs (260 timesteps × 4 units)
#   ↓ Conv1D
# Features (129 timesteps × 5 filters)
#   ↓ MaxPool
# Features (32 timesteps × 5 filters)
#   ↓ Flatten
# Vector (160 units)
#   ↓ Dense
# Predictions (3 classes)
```

**Vantagens:**
- RNN primeiro processa informação temporal
- CNN detecta patterns complexos nas representações RNN
- Pode capturar dependencies que nenhum dos dois captura sozinho

### Comparação de Arquiteturas

| Arquitetura | Parâmetros | Velocidade | Performance | Quando Usar |
|-------------|-----------|------------|-------------|-------------|
| **Linear** | Baixo | Muito rápido | Baseline | Dados simples, baseline |
| **DNN** | Médio | Rápido | Bom | Features já engenheiradas |
| **CNN 1D** | Médio | Rápido | Bom | Local patterns importantes |
| **Simple RNN** | Alto | Lento | Limitado | Evitar (gradient problems) |
| **LSTM/GRU** | Alto | Lento | Muito bom | Long dependencies críticas |
| **Multi-layer RNN** | Muito alto | Muito lento | Excelente | Sequences muito complexas |
| **CNN→RNN** | Alto | Médio | Excelente | Features + dependencies |
| **RNN→CNN** | Alto | Médio | Excelente | Dependencies + patterns |

---

## 6. Text Classification com Keras

### Pipeline Completo

```python
# 1. Tokenization → 2. Integerization → 3. Padding → 4. Embedding → 5. Model

Texto original:
"Machine learning is awesome"

↓ Tokenization
["machine", "learning", "is", "awesome"]

↓ Vocabulary mapping
{"machine": 45, "learning": 102, "is": 3, "awesome": 567}

↓ Integerization
[45, 102, 3, 567]

↓ Padding (max_length=10)
[45, 102, 3, 567, 0, 0, 0, 0, 0, 0]

↓ Embedding (dim=128)
[
  [0.23, -0.45, 0.67, ..., 0.12],  # 128 values for "machine"
  [0.89, 0.12, -0.34, ..., 0.56],  # 128 values for "learning"
  [0.45, 0.78, 0.23, ..., -0.23],  # 128 values for "is"
  [0.12, -0.89, 0.45, ..., 0.78],  # 128 values for "awesome"
  [0.0, 0.0, 0.0, ..., 0.0],       # Padding (zeros)
  ...
]  # Shape: (10, 128)

↓ Model (DNN/RNN/CNN)
Predictions: [0.1, 0.2, 0.7]  # Probabilidades para 3 classes
```

### TextVectorization Layer

```python
from keras.layers import TextVectorization

# Criar layer de pré-processamento
MAX_TOKENS = 20000  # Vocabulário de 20k palavras
MAX_LEN = 26        # Sequências de 26 tokens

preprocessing_layer = TextVectorization(
    max_tokens=MAX_TOKENS,
    output_sequence_length=MAX_LEN
)

# Adaptar ao corpus (criar vocabulário)
preprocessing_layer.adapt(titles_df.title)

# Vocabulário criado automaticamente!
vocab = preprocessing_layer.get_vocabulary()
print(f"Vocabulary size: {len(vocab)}")  # 20000

# Usar na inferência
text = "Machine learning is awesome"
integers = preprocessing_layer([text])
# Output: [[45, 102, 3, 567, 0, 0, ...]]  (padded to 26)
```

### Embedding Layer

```python
from keras.layers import Embedding

# Criar embedding layer
VOCAB_SIZE = 20000
EMBED_DIM = 128

embedding_layer = Embedding(
    input_dim=VOCAB_SIZE + 1,  # +1 para padding token (0)
    output_dim=EMBED_DIM,
    input_length=MAX_LEN
)

# Embedding weights são APRENDIDOS durante treinamento!
# Shape dos weights: (20001, 128)
# Cada linha = vetor embedding para um token específico
```

### Model 1: DNN com Bag-of-Words

```python
from keras.layers import Lambda

model = keras.Sequential([
    # Input: raw text
    keras.layers.Input(shape=(1,), dtype='string'),

    # Preprocessamento: text → integers
    preprocessing_layer,

    # Embedding: integers → vectors
    Embedding(VOCAB_SIZE + 1, embed_dim=10, input_shape=[MAX_LEN]),

    # Bag-of-words: média dos embeddings (perde ordem!)
    Lambda(lambda x: keras.ops.mean(x, axis=1)),

    # Classificador
    Dense(units=3, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Treinar com texto bruto!
model.fit(X_train, Y_train, epochs=20, batch_size=300)
```

**Bag-of-Words averaging:**
```python
# Sequência de embeddings (10 tokens × 128 dim)
embeddings = [
    [0.1, 0.2, ..., 0.5],  # Token 1
    [0.3, 0.1, ..., 0.7],  # Token 2
    ...
    [0.5, 0.4, ..., 0.2]   # Token 10
]

# Média (bag-of-words)
avg_embedding = mean(embeddings, axis=0)
# Shape: (128,)  - vetor único para toda a sequência

# PROBLEMA: perde informação de ordem!
# "dog bites man" e "man bites dog" → mesmo vetor
```

### Model 2: RNN para Text

```python
model = keras.Sequential([
    # Input: raw text
    keras.layers.Input(shape=(1,), dtype='string'),

    # Preprocessamento
    preprocessing_layer,

    # Embedding
    Embedding(VOCAB_SIZE + 1, embed_dim=10, input_shape=[MAX_LEN]),

    # RNN: mantém ordem!
    GRU(units=16),

    # Classificador
    Dense(units=3, activation='softmax')
])

# RNN processa token-by-token:
# h₀ = zeros
# h₁ = f(embedding₁, h₀)
# h₂ = f(embedding₂, h₁)
# ...
# h₂₆ = f(embedding₂₆, h₂₅)
#
# Output final: h₂₆ (captura contexto completo com ordem!)
```

### Model 3: CNN para Text

```python
model = keras.Sequential([
    # Input: raw text
    keras.layers.Input(shape=(1,), dtype='string'),

    # Preprocessamento
    preprocessing_layer,

    # Embedding
    Embedding(VOCAB_SIZE + 1, embed_dim=5, input_shape=[MAX_LEN], mask_zero=True),

    # CNN 1D: detecta n-grams
    Conv1D(filters=200, kernel_size=3, strides=2, activation='relu'),

    # Flatten e classificar
    Flatten(),
    Dense(units=3, activation='softmax')
])

# CNN detecta local patterns (n-grams):
# kernel_size=3 → trigrams
# "machine learning is" → feature detectada
# "learning is awesome" → outra feature
```

### Comparação de Performance

**Dataset:** Hacker News titles (GitHub vs NYTimes vs TechCrunch)

| Modelo | Epochs | Val Accuracy | Training Time |
|--------|--------|--------------|---------------|
| **DNN (Bag-of-Words)** | ~20 | 89-91% | Rápido |
| **RNN (GRU)** | ~3-5 | 90-92% | Lento |
| **CNN** | ~3-5 | 90-92% | Médio |

**Observações:**
- **DNN** converge mais devagar (mais epochs) mas é mais rápido por epoch
- **RNN/CNN** convergem muito mais rápido (menos epochs) mas são mais lentos por epoch
- **Performance similar** no final, escolha depende de trade-offs

---

## 7. Checklist de Implementação

### Time Series com Keras

- [ ] **Preparar dados:**
  - [ ] Normalizar features (z-score: (x - mean) / std)
  - [ ] Split temporal (NUNCA random para time series!)
  - [ ] Converter labels para categorical (to_categorical)
  - [ ] Verificar shapes: (batch, timesteps, features)

- [ ] **Escolher arquitetura:**
  - [ ] Linear: baseline rápido
  - [ ] DNN: se features já engenheiradas
  - [ ] CNN 1D: se local patterns importantes
  - [ ] LSTM/GRU: se long dependencies importantes
  - [ ] Hybrid (CNN+RNN): combinar benefícios

- [ ] **Configurar modelo:**
  - [ ] Learning rate: 0.001 para Adam é bom início
  - [ ] Batch size: 300-1000 para dados tabulares
  - [ ] Regularization: L1(0.1) na última camada
  - [ ] Early stopping: patience=2-5 epochs

- [ ] **Treinar e avaliar:**
  - [ ] Plot loss curves (train vs validation)
  - [ ] Plot accuracy curves
  - [ ] Calcular média últimas 5 epochs
  - [ ] Comparar com baseline simples

### Text Classification com Keras

- [ ] **Preparação de dados:**
  - [ ] Criar TextVectorization layer
  - [ ] Especificar max_tokens (tamanho vocabulário)
  - [ ] Especificar output_sequence_length (padding)
  - [ ] Adaptar ao corpus (criar vocabulário)

- [ ] **Configurar embedding:**
  - [ ] Definir embedding dimension (10-300 típico)
  - [ ] Input_dim = VOCAB_SIZE + 1 (para padding token)
  - [ ] Input_length = sequence length
  - [ ] mask_zero=True para RNN/CNN (ignorar padding)

- [ ] **Escolher arquitetura:**
  - [ ] DNN + mean: rápido, perde ordem
  - [ ] RNN: mantém ordem, mais lento
  - [ ] CNN: detecta n-grams, velocidade média

- [ ] **Training:**
  - [ ] Categorical crossentropy loss
  - [ ] Accuracy metric
  - [ ] Batch size: 300 comum
  - [ ] Epochs: 5-20 com early stopping

### RNN/LSTM Best Practices

- [ ] **Reshape input:**
  - [ ] Shape deve ser (batch, timesteps, features)
  - [ ] Usar Reshape layer no início do modelo

- [ ] **Return sequences:**
  - [ ] return_sequences=True se próxima camada é RNN ou CNN
  - [ ] return_sequences=False se próxima camada é Dense

- [ ] **Multi-layer RNN:**
  - [ ] Todas camadas exceto última: return_sequences=True
  - [ ] Última camada: return_sequences=False

- [ ] **Learning rate:**
  - [ ] Usar menor learning rate para RNN (0.0001)
  - [ ] RNNs são sensíveis a learning rate alto

- [ ] **Regularization:**
  - [ ] Dropout entre camadas RNN
  - [ ] L1/L2 regularization em camadas Dense
  - [ ] Early stopping sempre

---

## 8. Troubleshooting

### RNN/LSTM Issues

| Problema | Sintoma | Solução |
|----------|---------|---------|
| **Shape mismatch** | Erro "expected 3D tensor" | Adicionar Reshape(target_shape=[timesteps, 1]) |
| **Return sequences error** | Erro na próxima camada | Multi-layer: return_sequences=True. Última: False |
| **Overfitting** | Train acc >> Val acc | Dropout, L1/L2 reg, menos units, early stopping |
| **Not learning** | Loss não diminui | Reduzir learning rate (0.001 → 0.0001) |
| **Exploding gradients** | Loss = NaN | Gradient clipping: clipnorm=1.0 no optimizer |
| **Very slow training** | Epochs demoram muito | Reduzir units, batch size maior, usar GRU ao invés de LSTM |
| **Memory error** | OOM | Reduzir batch size, reduzir sequence length, menos units |

**Debug tips:**
```python
# 1. Verificar shapes em cada layer
for layer in model.layers:
    print(f"{layer.name}: {layer.output_shape}")

# 2. Gradient clipping
optimizer = keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0)

# 3. Monitorar gradients
import tensorflow as tf
@tf.function
def train_step(x, y):
    with tf.GradientTape() as tape:
        predictions = model(x)
        loss = loss_fn(y, predictions)
    gradients = tape.gradient(loss, model.trainable_variables)

    # Print gradient norms
    for grad, var in zip(gradients, model.trainable_variables):
        print(f"{var.name}: {tf.norm(grad)}")
```

### CNN 1D Issues

| Problema | Sintoma | Solução |
|----------|---------|---------|
| **Output shape incorreto** | Erro em Dense layer | Usar Flatten() após Conv1D/MaxPool |
| **Padding warning** | Warning sobre mask | mask_zero=True no Embedding para CNN |
| **Não aprende patterns** | Accuracy não melhora | Mais filters, kernel_size maior, mais Conv layers |
| **Overfitting rápido** | Train acc sobe, val acc desce | Menos filters, dropout, L2 regularization |
| **Muito lento** | Training lento | Aumentar strides, usar MaxPooling |

**Debug tips:**
```python
# Calcular output shape manualmente
input_length = 260
kernel_size = 5
strides = 2
padding = 'valid'

output_length = (input_length - kernel_size) // strides + 1
print(f"Conv1D output length: {output_length}")

# Após MaxPool
pool_size = 2
output_length = output_length // pool_size
print(f"After MaxPool: {output_length}")
```

### Text Classification Issues

| Problema | Sintoma | Solução |
|----------|---------|---------|
| **Vocabulary too large** | OOM error | Reduzir max_tokens (20000 → 10000) |
| **Sequence too long** | Training muito lento | Reduzir output_sequence_length |
| **Not generalizing** | Train acc ok, test acc ruim | Mais dados, dropout, regularization |
| **Adapting error** | Error no adapt() | Verificar input é Pandas Series ou list de strings |
| **Embedding shape error** | Dimension mismatch | input_dim = VOCAB_SIZE + 1 (não esquecer +1) |

**Debug tips:**
```python
# 1. Verificar vocabulário
vocab = preprocessing_layer.get_vocabulary()
print(f"Vocab size: {len(vocab)}")
print(f"Most common words: {vocab[:20]}")

# 2. Verificar integerization
sample_text = ["machine learning is awesome"]
integers = preprocessing_layer(sample_text)
print(f"Integers: {integers}")

# 3. Verificar embedding
sample_embedding = embedding_layer(integers)
print(f"Embedding shape: {sample_embedding.shape}")
# Should be (1, sequence_length, embed_dim)
```

---

## 9. Exemplos de Código Completos

### Exemplo 1: LSTM Multi-layer para Time Series

```python
import keras
import numpy as np
import pandas as pd
from keras.layers import LSTM, Dense, Reshape
from keras.regularizers import L1
from keras.optimizers import Adam

# 1. Preparar dados
N_TIME_STEPS = 260
N_LABELS = 3

# Carregar dados
Xtrain = pd.read_csv("../data/stock-train.csv")
Xvalid = pd.read_csv("../data/stock-valid.csv")

ytrain = Xtrain.pop('direction_numeric')
yvalid = Xvalid.pop('direction_numeric')

ytrain_categorical = keras.utils.to_categorical(ytrain.values)
yvalid_categorical = keras.utils.to_categorical(yvalid.values)

# 2. Construir modelo LSTM multi-layer
model = keras.Sequential([
    # Reshape para RNN: (batch, timesteps, features)
    Reshape(target_shape=[N_TIME_STEPS, 1], input_shape=[N_TIME_STEPS]),

    # Primeira LSTM: return_sequences=True
    LSTM(
        units=32,
        return_sequences=True,
        dropout=0.2,
        recurrent_dropout=0.2
    ),

    # Segunda LSTM: return_sequences=False
    LSTM(
        units=16,
        return_sequences=False,
        dropout=0.2
    ),

    # Classificador
    Dense(units=N_LABELS, activation='softmax', kernel_regularizer=L1(0.1))
])

# 3. Compilar
model.compile(
    optimizer=Adam(learning_rate=0.0001, clipnorm=1.0),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 4. Treinar com Early Stopping
from keras.callbacks import EarlyStopping

history = model.fit(
    x=Xtrain.values,
    y=ytrain_categorical,
    batch_size=1000,
    epochs=50,
    validation_data=(Xvalid.values, yvalid_categorical),
    callbacks=[
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )
    ]
)

# 5. Avaliar
print(f"Train Accuracy: {np.mean(history.history['accuracy'][-5:]):.3f}")
print(f"Val Accuracy: {np.mean(history.history['val_accuracy'][-5:]):.3f}")

# 6. Plot learning curves
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
```

### Exemplo 2: CNN+LSTM Hybrid para Time Series

```python
from keras.layers import Conv1D, MaxPool1D, Flatten

# Construir modelo híbrido
model = keras.Sequential([
    # Reshape
    Reshape(target_shape=[N_TIME_STEPS, 1]),

    # CNN para extrair features locais
    Conv1D(
        filters=20,
        kernel_size=4,
        strides=2,
        padding='valid',
        activation='relu'
    ),
    MaxPool1D(pool_size=2, strides=None, padding='valid'),

    # LSTM para modelar dependências temporais nas features
    LSTM(
        units=N_TIME_STEPS // 2,
        return_sequences=False,
        kernel_regularizer=L1(0.1)
    ),

    # Classificador
    Dense(units=N_LABELS, activation='softmax')
])

# Compilar e treinar
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    x=Xtrain.values,
    y=ytrain_categorical,
    batch_size=1000,
    epochs=20,
    validation_data=(Xvalid.values, yvalid_categorical),
    callbacks=[EarlyStopping(patience=3, restore_best_weights=True)]
)

# Avaliar
val_acc = np.mean(history.history['val_accuracy'][-5:])
print(f"Validation Accuracy: {val_acc:.3f}")
```

### Exemplo 3: Text Classification Completo

```python
import pandas as pd
from keras.layers import TextVectorization, Embedding, GRU, Dense, Lambda
from keras.utils import to_categorical

# 1. Carregar dados
COLUMNS = ['title', 'source']
titles_df = pd.read_csv('titles_full.csv', header=None, names=COLUMNS)

# 2. Preparar labels
CLASSES = {'github': 0, 'nytimes': 1, 'techcrunch': 2}
N_CLASSES = len(CLASSES)

def encode_labels(sources):
    classes = [CLASSES[source] for source in sources]
    return to_categorical(classes)

# 3. Train/Valid split
N_TRAIN = int(len(titles_df) * 0.80)

titles_train = titles_df.title[:N_TRAIN]
sources_train = titles_df.source[:N_TRAIN]

titles_valid = titles_df.title[N_TRAIN:]
sources_valid = titles_df.source[N_TRAIN:]

Y_train = encode_labels(sources_train)
Y_valid = encode_labels(sources_valid)

X_train = titles_train.values
X_valid = titles_valid.values

# 4. Criar preprocessing layer
MAX_LEN = 26
MAX_TOKENS = 20000

preprocessing_layer = TextVectorization(
    output_sequence_length=MAX_LEN,
    max_tokens=MAX_TOKENS
)
preprocessing_layer.adapt(titles_df.title)

VOCAB_SIZE = len(preprocessing_layer.get_vocabulary())
print(f"Vocabulary size: {VOCAB_SIZE}")

# 5. Construir modelo RNN
model = keras.Sequential([
    # Input: raw text strings
    keras.layers.Input(shape=(1,), dtype='string', name='input_layer'),

    # Preprocessing: text → integers
    preprocessing_layer,

    # Embedding: integers → dense vectors
    Embedding(
        input_dim=VOCAB_SIZE + 1,
        output_dim=10,
        input_shape=[MAX_LEN],
        mask_zero=True
    ),

    # RNN: process sequence
    GRU(units=16),

    # Classifier
    Dense(units=N_CLASSES, activation='softmax')
])

# 6. Compilar
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 7. Treinar
BATCH_SIZE = 300
EPOCHS = 10
PATIENCE = 2

history = model.fit(
    X_train,
    Y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_valid, Y_valid),
    callbacks=[EarlyStopping(patience=PATIENCE, restore_best_weights=True)]
)

# 8. Avaliar
print(f"Final Val Accuracy: {history.history['val_accuracy'][-1]:.3f}")

# 9. Prever em novos textos
def predict_source(titles):
    """Predict source for list of titles."""
    predictions = model.predict(titles)

    for title, pred in zip(titles, predictions):
        github_prob = pred[0]
        nytimes_prob = pred[1]
        techcrunch_prob = pred[2]

        print(f"Title: {title}")
        print(f"  GitHub: {github_prob:.2%}")
        print(f"  NYTimes: {nytimes_prob:.2%}")
        print(f"  TechCrunch: {techcrunch_prob:.2%}")
        print()

# Test
test_titles = [
    "New Python library for machine learning",
    "Trump wins presidential election",
    "Startup raises $10M in Series A funding"
]
predict_source(test_titles)
```

---

## 10. Conceitos Avançados

### Bidirectional RNN

```python
from keras.layers import Bidirectional

# RNN Bidirecional processa sequência em ambas direções
model = keras.Sequential([
    Reshape(target_shape=[N_TIME_STEPS, 1]),

    # Bidirectional: processa forward + backward
    Bidirectional(LSTM(units=64, return_sequences=True)),
    Bidirectional(LSTM(units=32)),

    Dense(units=N_LABELS, activation='softmax')
])

# Forward pass:  x₁ → x₂ → x₃ → ... → xₙ
# Backward pass: xₙ → ... → x₃ → x₂ → x₁
# Output: concatenação de ambos

# Benefício: contexto completo (passado + futuro)
# Limitação: não funciona para real-time prediction (precisa sequência completa)
```

### Attention Mechanism (Preview)

```python
# Attention permite modelo "focar" em partes relevantes da sequência
# Será explorado mais em Transformers (Dia 8)

from keras.layers import Attention

model = keras.Sequential([
    Reshape(target_shape=[N_TIME_STEPS, 1]),

    # RNN outputs para attention
    LSTM(units=64, return_sequences=True),

    # Attention: aprende pesos para cada timestep
    Attention(),

    Dense(units=N_LABELS, activation='softmax')
])

# Attention weights: [0.01, 0.05, 0.8, 0.1, 0.04]
#                        ↑     ↑     ↑    ↑    ↑
# Timesteps:            t₁    t₂    t₃   t₄   t₅
#
# Modelo "presta mais atenção" em t₃ (weight=0.8)
```

### Sequence-to-Sequence (Seq2Seq)

```python
# Encoder-Decoder architecture para tarefas como:
# - Machine translation
# - Text summarization
# - Question answering

# Encoder: processa input sequence → hidden state
encoder_input = keras.layers.Input(shape=(None,))
encoder_embedding = Embedding(input_dim=VOCAB_SIZE, output_dim=256)(encoder_input)
encoder_lstm = LSTM(units=512, return_state=True)
encoder_outputs, state_h, state_c = encoder_lstm(encoder_embedding)
encoder_states = [state_h, state_c]

# Decoder: usa hidden state do encoder + gera output sequence
decoder_input = keras.layers.Input(shape=(None,))
decoder_embedding = Embedding(input_dim=VOCAB_SIZE, output_dim=256)(decoder_input)
decoder_lstm = LSTM(units=512, return_sequences=True, return_state=True)
decoder_outputs, _, _ = decoder_lstm(decoder_embedding, initial_state=encoder_states)
decoder_dense = Dense(units=VOCAB_SIZE, activation='softmax')
decoder_outputs = decoder_dense(decoder_outputs)

# Model completo
model = keras.Model([encoder_input, decoder_input], decoder_outputs)
```

### Teacher Forcing

```python
# Durante treinamento de seq2seq: usar ground truth como input do decoder
# Durante inferência: usar próprias predições

# Training (teacher forcing):
decoder_input = ground_truth_tokens[:-1]  # "I love machine"
decoder_target = ground_truth_tokens[1:]  # "love machine learning"

# Inference (autoregressive):
decoder_input = ["<start>"]
for i in range(max_length):
    prediction = model.predict(decoder_input)
    next_token = argmax(prediction)
    decoder_input.append(next_token)
    if next_token == "<end>":
        break
```

---

## 11. Recursos e Próximos Passos

### Documentação Oficial

**Keras/TensorFlow:**
- [Keras RNN Guide](https://keras.io/guides/working_with_rnns/)
- [LSTM Layer API](https://keras.io/api/layers/recurrent_layers/lstm/)
- [GRU Layer API](https://keras.io/api/layers/recurrent_layers/gru/)
- [Conv1D Layer API](https://keras.io/api/layers/convolution_layers/convolution1d/)
- [TextVectorization API](https://keras.io/api/layers/preprocessing_layers/text/text_vectorization/)
- [Embedding Layer API](https://keras.io/api/layers/core_layers/embedding/)

**Tutoriais:**
- [Time Series Forecasting](https://www.tensorflow.org/tutorials/structured_data/time_series)
- [Text Classification with RNN](https://www.tensorflow.org/text/tutorials/text_classification_rnn)
- [Text Classification with Transformer](https://www.tensorflow.org/text/tutorials/transformer)

### Papers Importantes

1. **LSTM:**
   - "Long Short-Term Memory" (Hochreiter & Schmidhuber, 1997)
   - Paper original que introduziu LSTM

2. **GRU:**
   - "Learning Phrase Representations using RNN Encoder-Decoder" (Cho et al., 2014)
   - Introduz GRU como alternativa mais simples

3. **Sequence to Sequence:**
   - "Sequence to Sequence Learning with Neural Networks" (Sutskever et al., 2014)
   - Encoder-decoder para machine translation

4. **Attention:**
   - "Neural Machine Translation by Jointly Learning to Align and Translate" (Bahdanau et al., 2014)
   - Attention mechanism para seq2seq

5. **Transformers:**
   - "Attention is All You Need" (Vaswani et al., 2017)
   - Abandona RNN, usa apenas attention (será coberto Dia 8)

### Datasets para Prática

**Time Series:**
- [Kaggle - Stock Market Dataset](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs)
- [UCR Time Series Archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/)
- [Electricity Load Forecasting](https://archive.ics.uci.edu/ml/datasets/ElectricityLoadDiagrams20112014)

**Text Classification:**
- [Kaggle - IMDB Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- [20 Newsgroups](http://qwone.com/~jason/20Newsgroups/)
- [AG News Classification](https://huggingface.co/datasets/ag_news)

**Sequence to Sequence:**
- [English-French Translation](https://www.manythings.org/anki/)
- [Text Summarization - CNN/DailyMail](https://huggingface.co/datasets/cnn_dailymail)

### Próximos Passos Sugeridos

**Nível Intermediário:**
1. Implementar Bidirectional LSTM
2. Experimentar com diferentes embedding dimensions
3. Tentar stacked RNN com 3+ camadas
4. Combinar CNN + Bidirectional LSTM
5. Implementar custom attention layer

**Nível Avançado:**
1. Seq2Seq com attention para machine translation
2. Beam search para decoding
3. Pre-trained embeddings (Word2Vec, GloVe)
4. Transfer learning com BERT embeddings
5. Transformer architecture (próximo dia!)

**Otimização e Deploy:**
1. Quantization de modelos RNN
2. TensorFlow Lite para mobile
3. ONNX export para deployment
4. Batch prediction optimization
5. Model serving com TensorFlow Serving

---

## Resumo Executivo

### O que aprendemos no Dia 7:

**Parte 1 - RNN e LSTM:**
- RNNs processam sequências mantendo hidden state (memória)
- Vanilla RNN sofre de vanishing/exploding gradients
- LSTM resolve com 3 gates (Forget, Input, Output)
- GRU é versão simplificada e mais rápida da LSTM
- Multi-layer RNN aprende features mais complexas

**Parte 2 - CNN 1D para Time Series:**
- Conv1D aplica convoluções em sequências temporais
- Filtros aprendem detectar patterns (spikes, drops, trends)
- Hybrid models (CNN+RNN) combinam feature extraction + temporal modeling
- Geralmente convergem mais rápido que RNN puro

**Parte 3 - Text Classification:**
- TextVectorization automatiza tokenization + integerization
- Embeddings transformam tokens esparsos em vetores densos
- Bag-of-words (média) é rápido mas perde ordem
- RNN/GRU mantém ordem e captura dependências
- CNN detecta n-grams e patterns locais

**Aplicação Prática:**
- Stock market prediction com múltiplas arquiteturas
- Hacker News title classification (3 classes)
- Comparação sistemática de performance

### Key Takeaways:

1. RNNs mantêm estado interno (memória) para processar sequências
2. LSTM gates controlam fluxo de informação através da rede
3. GRU é alternativa mais simples e rápida que LSTM
4. CNN 1D extrai features locais em séries temporais
5. Hybrid CNN+RNN combina benefícios de ambos
6. TextVectorization simplifica preprocessing de texto
7. Embeddings são aprendidos durante treinamento
8. Bag-of-words perde ordem mas é baseline rápido
9. RNN para texto mantém ordem e contexto
10. Sempre comparar com baseline simples primeiro

---

**Total de conceitos cobertos**: RNN, LSTM, GRU, Hidden State, Gates, Vanishing Gradient, CNN 1D, Hybrid Models, Text Classification, Tokenization, Embeddings, TextVectorization, Bag-of-Words, Sequence Modeling

**Notebooks analisados**: 2 notebooks (time series modeling, text classification)

**Duração da sessão**: 4 horas

**Instrutor**: Oleksandr Saienko

**Próximo dia**: Transformers e Attention Mechanism
