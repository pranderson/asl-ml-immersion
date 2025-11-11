# 📝 Resumo Completo - Dia 1: Core TensorFlow & Fundamentos

## 🎯 Visão Geral do Dia 1

No primeiro dia do curso ASL ML Immersion, aprendemos os fundamentos do TensorFlow e Keras, desde operações básicas com tensors até a implementação de redes neurais artificiais para problemas de regressão.

**Notebooks estudados:**
1. [1_core_tensorflow.ipynb](notebooks/introduction_to_tensorflow/labs/1_core_tensorflow.ipynb) - Fundamentos do TensorFlow
2. [Conchita_Predict_Bike_Rental_Usage_Using_ANNs_(Regression_Task).ipynb](Conchita_Predict_Bike_Rental_Usage_Using_ANNs_(Regression_Task).ipynb) - Projeto prático de regressão

---

## 📚 PARTE 1: Core TensorFlow (Notebook Oficial)

### 1. Tensors e Variáveis

#### tf.constant vs tf.Variable
- **tf.constant**: Valores imutáveis, não podem ser alterados após criação
  ```python
  x = tf.constant([2, 3, 4])
  # x não pode ser modificado
  ```

- **tf.Variable**: Valores mutáveis, podem ser modificados durante treinamento
  ```python
  x = tf.Variable(2.0, dtype=tf.float32, name="my_variable")
  x.assign(5.0)        # Atribui novo valor
  x.assign_add(3.0)    # Adiciona valor (x = x + 3)
  x.assign_sub(1.0)    # Subtrai valor (x = x - 1)
  ```

#### Shape e Rank dos Tensors
- **0-D (scalar)**: Número único → `tf.constant(5)`
- **1-D (vector)**: Lista → `tf.constant([1, 2, 3])`
- **2-D (matrix)**: Tabela → `tf.constant([[1, 2], [3, 4]])`
- **3-D+**: Cubos/hipercubos → imagens (altura × largura × canais), vídeos

### 2. Operações Point-wise

Operações elemento por elemento em tensors:

```python
a = tf.constant([5, 3, 8])
b = tf.constant([3, -1, 2])

# Adição
c = tf.add(a, b)  # ou a + b  → [8, 2, 10]

# Multiplicação
d = tf.multiply(a, b)  # ou a * b  → [15, -3, 16]

# Subtração
e = tf.subtract(a, b)  # ou a - b  → [2, 4, 6]

# Operações matemáticas
f = tf.math.exp(a)     # e^a
g = tf.math.sqrt(a)    # √a
h = tf.square(a)       # a²
```

**Interoperabilidade:**
- TensorFlow funciona nativamente com Python lists e NumPy arrays
- Converte automaticamente para tensors quando necessário

### 3. TensorFlow vs Keras

| Aspecto | TensorFlow | Keras |
|---------|-----------|-------|
| **Nível** | Baixo nível (mais controle) | Alto nível (mais fácil) |
| **Código** | Escrito em C++, verbose em Python | Abstração simples |
| **Uso** | Training loops customizados | Modelos rápidos e eficientes |
| **Keras 3** | - | Roda em PyTorch, TensorFlow e JAX |

### 4. Keras APIs

#### Sequential API
- **Conceito**: Modelos lineares, camadas empilhadas em sequência
- **Quando usar**: Problemas simples onde cada camada conecta apenas à próxima
- **Estrutura**: `Input → Dense → Dense → Output`

```python
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1, activation='linear')
])
```

#### Functional API
- **Conceito**: Modelos complexos com múltiplas entradas/saídas
- **Quando usar**: Arquiteturas como Wide & Deep, múltiplos inputs, skip connections
- **Vantagem**: Permite topologias não-lineares e compartilhamento de camadas

### 5. Redes Neurais Artificiais (ANNs)

#### Estrutura Básica
```
Input Layer → Hidden Layers → Output Layer
```

- **Input Layer**: Recebe os dados brutos (features)
- **Hidden Layers**: Processam e extraem padrões dos dados
- **Output Layer**: Produz a predição final

#### Tipos de Problemas
- **Regressão Linear**:
  - Output: 1 neurônio
  - Ativação: Linear
  - Objetivo: Prever valores contínuos (preços, temperaturas, etc.)

- **Classificação Binária**:
  - Output: 1 neurônio
  - Ativação: Sigmoid
  - Objetivo: Prever 0 ou 1

- **Classificação Multiclasse**:
  - Output: N neurônios (N = número de classes)
  - Ativação: Softmax
  - Objetivo: Prever uma entre várias categorias

### 6. Funções de Ativação

#### Linear
```python
f(x) = x
```
- **Uso**: Regressão (última camada)
- **Característica**: Mantém valores originais

#### ReLU (Rectified Linear Unit) ⭐ Mais usada
```python
f(x) = max(0, x)
```
- **Uso**: Camadas ocultas
- **Vantagens**:
  - Simples e eficiente computacionalmente
  - Evita vanishing gradient
  - Introduz não-linearidade
- **Desvantagem**: Neurônios podem "morrer" (sempre retornar 0)

#### Softmax
```python
f(x_i) = e^(x_i) / Σ(e^(x_j))
```
- **Uso**: Classificação multiclasse (última camada)
- **Característica**: Transforma outputs em probabilidades que somam 1
- **Exemplo**: [2.3, 1.1, 0.5] → [0.7, 0.2, 0.1]

### 7. Loss Functions (Funções de Perda)

#### MSE (Mean Squared Error) - Para Regressão
```python
MSE = (1/m) × Σ(ŷ - y)²
```
- **O que mede**: Erro quadrático médio entre predição e valor real
- **Característica**: Penaliza erros grandes mais fortemente
- **Uso**: Problemas de regressão

#### Cross-Entropy - Para Classificação
```python
CE = -Σ(y × log(ŷ))
```
- **O que mede**: Diferença entre distribuições de probabilidade
- **Uso**: Problemas de classificação

**Objetivo**: Minimizar loss ajustando os pesos do modelo durante o treinamento

### 8. Batches e Epochs

#### Batch (Lote)
- **Conceito**: Grupo de exemplos processados juntos
- **Batch sizes comuns**: 16, 32, 64, 128, 256
- **Trade-offs**:
  - ✅ Batch maior: Mais rápido, usa paralelização
  - ❌ Batch maior: Usa mais memória, pode não caber na GPU
  - ✅ Batch menor: Menos memória, atualiza pesos com mais frequência
  - ❌ Batch menor: Mais lento, gradientes mais ruidosos

#### Epoch (Época)
- **Conceito**: Uma passada completa por todo o dataset de treinamento
- **Exemplo**:
  - Dataset: 1000 imagens
  - 10 epochs → modelo "vê" 10.000 imagens no total

#### Backpropagation
- **Conceito**: Algoritmo que propaga erro de volta pela rede
- **Processo**: Output → calcula erro → propaga gradientes → ajusta pesos
- **Base matemática**: Regra da cadeia do cálculo

### 9. Gradient Descent & Learning Rate

#### Gradient Descent
- **Conceito**: Algoritmo de otimização que minimiza loss
- **Processo**:
  1. Calcula gradiente (derivada parcial do loss em relação aos pesos)
  2. Ajusta pesos na direção oposta ao gradiente

```python
weight_new = weight_old - learning_rate × gradient
```

- **Analogia**: Descer uma montanha no nevoeiro
  - Você tenta pequenos passos na direção que desce mais
  - Repete até chegar ao vale (mínimo do erro)

#### Learning Rate (Taxa de Aprendizado)
- **Conceito**: Tamanho do "passo" ao aprender
- **Valores típicos**: 0.001 (1e-3) a 0.01 (1e-2)

**Problemas comuns:**
- **Learning rate muito alto**:
  - ❌ Não converge, "pula" o mínimo
  - ❌ Loss oscila ou aumenta

- **Learning rate muito baixo**:
  - ❌ Aprende devagar demais
  - ❌ Pode travar em mínimo local
  - ❌ Treinamento leva muito tempo

#### Hiperparâmetros
Valores configurados **antes** do treino:
- Learning rate
- Batch size
- Número de epochs
- Arquitetura da rede (número de layers, neurônios)
- Função de ativação
- Optimizer (Adam, SGD, etc.)

### 10. tf.GradientTape

#### Conceito
- **O que é**: Contexto para calcular gradientes automaticamente
- **Diferenciação Automática**: TensorFlow calcula derivadas para você
- **Vantagem**: Não precisa calcular derivadas manualmente

#### Como usar
```python
# Envolva o cálculo de loss dentro do GradientTape
with tf.GradientTape() as tape:
    predictions = model(X)
    loss = loss_function(predictions, Y)

# Calcule gradientes automaticamente
gradients = tape.gradient(loss, model.trainable_variables)

# Aplique gradientes para atualizar pesos
optimizer.apply_gradients(zip(gradients, model.trainable_variables))
```

#### Por que é importante?
- Essencial para implementar training loops customizados
- Permite calcular gradientes de funções complexas
- Base para algoritmos de otimização (SGD, Adam, etc.)

### 11. Training Loop Básico

#### Estrutura do Training Loop
```python
for epoch in range(EPOCHS):
    # 1. FORWARD PASS: Calcular predições e loss
    with tf.GradientTape() as tape:
        predictions = model(X)
        loss = loss_function(predictions, Y)

    # 2. BACKWARD PASS: Calcular gradientes
    gradients = tape.gradient(loss, model.trainable_variables)

    # 3. UPDATE WEIGHTS: Ajustar pesos
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    # 4. REPETIR até convergência
```

#### Exemplo do notebook (Regressão Linear do zero)
```python
STEPS = 1000
LEARNING_RATE = 0.02

w0 = tf.Variable(0.0)  # Slope
w1 = tf.Variable(0.0)  # Intercept

for step in range(1, STEPS + 1):
    # Calcular gradientes
    with tf.GradientTape() as tape:
        Y_hat = w0 * X + w1
        loss = tf.reduce_mean((Y_hat - Y) ** 2)

    dw0, dw1 = tape.gradient(loss, [w0, w1])

    # Atualizar pesos
    w0.assign_sub(dw0 * LEARNING_RATE)
    w1.assign_sub(dw1 * LEARNING_RATE)

    if step % 100 == 0:
        print(f"Step {step} - Loss: {loss.numpy():.4f}")
```

### 12. Feature Engineering Manual (Bonus)

#### Problema
Modelos lineares não capturam relações não-lineares nos dados

#### Solução
Criar features não-lineares manualmente antes de treinar o modelo

#### Exemplo do notebook: Aproximar `y = x × e^(-x²)`

```python
def make_features(X):
    f1 = tf.ones_like(X)      # Bias (constante 1)
    f2 = X                     # Linear
    f3 = tf.square(X)          # Quadrático
    f4 = tf.sqrt(X)            # Raiz quadrada
    f5 = tf.exp(X)             # Exponencial
    return tf.stack([f1, f2, f3, f4, f5], axis=1)

# Agora o modelo linear pode aproximar funções não-lineares!
Xf = make_features(X)
Y_hat = Xf @ W  # Regressão linear nas features transformadas
```

#### Resultado
Combinar features não-lineares em um modelo linear pode aproximar funções complexas com boa precisão

---

## 🚴 PARTE 2: Projeto Prático - Bike Rental Prediction (Notebook Extra)

### Descrição do Problema
**Objetivo**: Prever o número de bicicletas alugadas por dia com base em fatores climáticos e temporais

**Dataset**: Bike Sharing (2011-2012)
- **Fonte**: Laboratory of AI, University of Porto
- **Tamanho**: 731 dias de dados
- **Target**: `cnt` (count) - total de bicicletas alugadas

### Features do Dataset

#### Features Temporais
- `season`: Estação (1:primavera, 2:verão, 3:outono, 4:inverno)
- `yr`: Ano (0:2011, 1:2012)
- `mnth`: Mês (1-12)
- `weekday`: Dia da semana (0-6)
- `holiday`: Se é feriado (0/1)
- `workingday`: Se é dia útil (0/1)

#### Features Climáticas (Normalizadas)
- `temp`: Temperatura normalizada (dividido por 41°C)
- `hum`: Umidade normalizada (dividido por 100%)
- `windspeed`: Velocidade do vento normalizada (dividido por 67 km/h)
- `weathersit`: Situação climática
  - 1: Limpo, poucas nuvens
  - 2: Neblina, nublado
  - 3: Neve leve, chuva leve
  - 4: Chuva forte, neve forte

### Pipeline de Pré-processamento

#### 1. Limpeza de Dados
```python
# Remover colunas irrelevantes
bike = bike.drop(['instant'], axis=1)  # Apenas índice
bike = bike.drop(['casual', 'registered'], axis=1)  # Já temos 'cnt'

# Converter data para datetime
bike.dteday = pd.to_datetime(bike.dteday, format='%m/%d/%Y')
bike.index = pd.DatetimeIndex(bike.dteday)
bike = bike.drop('dteday', axis=1)
```

#### 2. Feature Engineering

**Separar features categóricas e numéricas:**
```python
# Features categóricas
X_cat = bike[['season', 'yr', 'mnth', 'holiday', 'weekday',
              'workingday', 'weathersit']]

# Features numéricas
X_numerical = bike[['temp', 'hum', 'windspeed']]
```

**One-Hot Encoding para features categóricas:**
```python
from sklearn.preprocessing import OneHotEncoder
onehotencoder = OneHotEncoder()
X_cat = onehotencoder.fit_transform(X_cat).toarray()
# Shape: (731, 32) - 7 features categóricas → 32 features binárias
```

**Concatenar features:**
```python
X_all = pd.concat([X_cat, X_numerical], axis=1)
# Shape: (731, 35) - 32 categóricas + 3 numéricas
```

#### 3. Normalização do Target
```python
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
y = scaler.fit_transform(y)  # Normaliza cnt para [0, 1]
```

**Por que normalizar?**
- Facilita convergência do modelo
- Evita valores de loss muito grandes
- Melhora estabilidade numérica

#### 4. Split Train/Test
```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)
```
- **Train**: 511 exemplos (70%)
- **Test**: 220 exemplos (30%)

### Arquitetura do Modelo (ANN para Regressão)

```python
model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(units=64, activation='relu', input_shape=(35,)),
    tf.keras.layers.Dense(units=128, activation='relu'),
    tf.keras.layers.Dense(units=256, activation='relu'),
    tf.keras.layers.Dense(units=1, activation='linear')
])
```

**Análise da Arquitetura:**
- **Input**: 35 features (32 categóricas + 3 numéricas)
- **Hidden Layer 1**: 64 neurônios + ReLU → 2,304 parâmetros
- **Hidden Layer 2**: 128 neurônios + ReLU → 8,320 parâmetros
- **Hidden Layer 3**: 256 neurônios + ReLU → 33,024 parâmetros
- **Output**: 1 neurônio + Linear (regressão) → 257 parâmetros
- **Total**: 43,905 parâmetros treináveis

**Por que essa arquitetura?**
- Camadas aumentam gradualmente (64→128→256): Permite capturar padrões cada vez mais complexos
- ReLU nas camadas ocultas: Introduz não-linearidade
- Linear no output: Permite predizer valores contínuos

### Compilação e Treinamento

```python
model.compile(optimizer='Adam', loss='mean_squared_error')

epochs_hist = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2
)
```

**Hiperparâmetros:**
- **Optimizer**: Adam (adapta learning rate automaticamente)
- **Loss**: MSE (adequado para regressão)
- **Epochs**: 10
- **Batch size**: 64
- **Validation split**: 20% do treino para validação

### Resultados do Treinamento

#### Evolução do Loss
```
Epoch 1/10 - loss: 0.1374 - val_loss: 0.0913
Epoch 2/10 - loss: 0.0512 - val_loss: 0.0335
Epoch 3/10 - loss: 0.0332 - val_loss: 0.0193
...
Epoch 10/10 - loss: 0.0080 - val_loss: 0.0061
```

**Análise:**
- ✅ Loss diminui consistentemente
- ✅ Validation loss acompanha training loss
- ✅ Sem sinais de overfitting

### Métricas de Avaliação

```python
RMSE = 923.998      # Root Mean Squared Error
MSE = 853,772.997   # Mean Squared Error
MAE = 680.112       # Mean Absolute Error
R² = 0.749          # R-squared
Adj R² = 0.702      # Adjusted R-squared
```

**Interpretação:**
- **R² = 0.749**: Modelo explica 74.9% da variância nos dados
  - 0 = modelo ruim, 1 = modelo perfeito
- **MAE = 680**: Em média, erro de ~680 bicicletas por dia
- **RMSE = 924**: Penaliza erros grandes (média ~4500 bikes/dia)

**Conclusão**: Modelo razoável, mas pode melhorar com:
- Mais features (padrões sazonais, eventos especiais)
- Feature engineering adicional
- Tuning de hiperparâmetros
- Regularização (Dropout, L2)

### Visualizações Importantes

#### 1. Loss durante treinamento
```python
plt.plot(epochs_hist.history['loss'], label='Training Loss')
plt.plot(epochs_hist.history['val_loss'], label='Validation Loss')
```
- Mostra convergência do modelo
- Identifica overfitting (se val_loss aumentar)

#### 2. Predições vs Valores Reais
```python
plt.plot(y_test_orig, y_predict_orig, ".", color='b')
plt.xlabel('True Values')
plt.ylabel('Model Predictions')
```
- Pontos próximos à diagonal = boas predições
- Dispersão = incerteza do modelo

#### 3. Análise Temporal
```python
bike['cnt'].asfreq('M').plot()  # Uso mensal
bike['cnt'].asfreq('Q').plot()  # Uso trimestral
```
- Identifica sazonalidade
- 2012 teve mais aluguéis que 2011 (crescimento)

#### 4. Correlação entre Features
```python
sns.heatmap(X_numerical.corr(), annot=True)
```
- **temp e cnt**: Correlação positiva forte
- **hum e cnt**: Correlação negativa (menos uso em dias úmidos)
- **windspeed e cnt**: Correlação fraca negativa

---

## 🔑 Key Takeaways do Dia 1

### Fundamentos Técnicos
1. ✅ **TensorFlow** = baixo nível (mais controle), **Keras** = alto nível (mais fácil)
2. ✅ `tf.constant` é imutável, `tf.Variable` é mutável
3. ✅ `tf.GradientTape` é essencial para calcular gradientes automaticamente
4. ✅ **Learning rate** é o hiperparâmetro mais crítico do treinamento
5. ✅ **Gradient descent** ajusta pesos minimizando loss
6. ✅ **ReLU** é a função de ativação mais usada em hidden layers
7. ✅ **Feature engineering** manual pode melhorar drasticamente o desempenho

### Pipeline de ML
8. ✅ **Pré-processamento** é crucial: limpeza, normalização, encoding
9. ✅ **One-Hot Encoding** transforma features categóricas em numéricas
10. ✅ **Normalização** facilita convergência e acelera treinamento
11. ✅ **Train/Test split** é essencial para avaliar generalização
12. ✅ **Validation set** ajuda a detectar overfitting durante treino

### Modelagem
13. ✅ **Sequential API** para modelos simples lineares
14. ✅ **Functional API** para arquiteturas complexas
15. ✅ **Regressão** → Linear activation no output
16. ✅ **Classificação** → Softmax (multiclasse) ou Sigmoid (binária)
17. ✅ **Arquitetura deep**: Mais camadas = mais capacidade de aprender padrões complexos

### Avaliação
18. ✅ **MSE** para regressão, **Cross-Entropy** para classificação
19. ✅ **R²** mede quão bem o modelo explica a variância
20. ✅ **RMSE/MAE** medem erro em unidades originais
21. ✅ Visualizar predições vs valores reais ajuda a entender performance

---

## 💡 Conceitos Importantes para Memorizar

### 1. Diferença Sequential vs Functional API
- **Sequential**: Modelos simples lineares (camada → camada → camada)
- **Functional**: Arquiteturas complexas (múltiplos inputs, skip connections, Wide & Deep)

### 2. Por que normalizar features?
- **Convergência**: Gradientes ficam mais estáveis
- **Velocidade**: Treinamento fica mais rápido
- **Precisão**: Evita que features com escalas grandes dominem o aprendizado

### 3. Importância do learning rate
- **Controla**: Velocidade e estabilidade do aprendizado
- **Muito alto**: Modelo não aprende (oscila)
- **Muito baixo**: Aprende devagar demais
- **Ideal**: Testar valores entre 1e-4 e 1e-1

### 4. One-Hot Encoding
- **Transforma**: Categorias → vetores binários
- **Exemplo**:
  - `season = 1` → `[1, 0, 0, 0]`
  - `season = 2` → `[0, 1, 0, 0]`
- **Evita**: Modelo interpretar categorias como números ordinais

### 5. Training Loop = Forward + Backward + Update
1. **Forward**: Calcular predições e loss
2. **Backward**: Calcular gradientes (backpropagation)
3. **Update**: Ajustar pesos com gradientes
4. **Repetir**: Até convergência ou N epochs

---

## 🎯 Checklist de Aprendizado - Dia 1

### Fundamentos TensorFlow
- [x] Entendo a diferença entre `tf.constant` e `tf.Variable`
- [x] Sei usar `.assign()`, `.assign_add()`, `.assign_sub()`
- [x] Conheço operações point-wise (`add`, `multiply`, `subtract`)
- [x] Entendo interoperabilidade com NumPy e Python lists

### Gradient Descent e Otimização
- [x] Compreendo o conceito de gradient descent
- [x] Sei usar `tf.GradientTape` para calcular gradientes
- [x] Implementei um training loop do zero
- [x] Entendo o papel do learning rate

### Redes Neurais
- [x] Conheço a estrutura de uma ANN (input → hidden → output)
- [x] Sei quando usar cada função de ativação (Linear, ReLU, Softmax)
- [x] Entendo a diferença entre regressão e classificação
- [x] Conheço Sequential API e Functional API

### Pré-processamento de Dados
- [x] Sei fazer One-Hot Encoding de features categóricas
- [x] Entendo a importância de normalizar features numéricas
- [x] Sei separar features e target corretamente
- [x] Apliquei train/test split adequadamente

### Treinamento e Avaliação
- [x] Compilei e treinei um modelo com Keras
- [x] Entendo as métricas MSE, RMSE, MAE e R²
- [x] Visualizei curvas de loss durante treinamento
- [x] Comparei predições com valores reais

### Projeto Prático
- [x] Implementei pipeline completo de ML (dados → modelo → avaliação)
- [x] Trabalhei com dataset real (Bike Sharing)
- [x] Apliquei feature engineering (categorical + numerical)
- [x] Avaliei performance com múltiplas métricas

---

## 📊 Comparação: Teoria vs Prática

| Conceito | Notebook Teórico | Notebook Prático |
|----------|------------------|------------------|
| **Dados** | Sintéticos (y=2x+10) | Reais (Bike Sharing) |
| **Features** | 1 feature (x) | 35 features (temporal + clima) |
| **Target** | Contínuo simples | Contínuo complexo (count) |
| **Modelo** | Linear do zero | ANN de 4 camadas |
| **Training Loop** | Manual com GradientTape | Keras `.fit()` |
| **Loss** | Implementado manualmente | MSE do Keras |
| **Gradientes** | Calculados explicitamente | Calculados pelo Keras |
| **Feature Eng.** | Features não-lineares | One-Hot + Normalização |
| **Avaliação** | Loss visual | R², RMSE, MAE, gráficos |

**Lição**: Teoria ensina os fundamentos, prática mostra como aplicar em problemas reais!

---

## 🚀 Próximos Passos

### Para aprofundar o Dia 1:
1. **Experimente**: Mude hiperparâmetros do modelo de bike rental
   - Tente diferentes arquiteturas (mais/menos camadas)
   - Teste learning rates diferentes
   - Adicione Dropout para regularização

2. **Feature Engineering**:
   - Crie features derivadas (ex: temp × hum)
   - Teste diferentes encodings para features categóricas
   - Adicione features de lag (uso dos dias anteriores)

3. **Compare Modelos**:
   - Modelo linear simples
   - DNN rasa (2 camadas)
   - DNN profunda (5+ camadas)
   - Qual performa melhor?

### Preparação para o Dia 2:
- [notebooks/introduction_to_tensorflow/labs/2_dataset_api.ipynb](notebooks/introduction_to_tensorflow/labs/2_dataset_api.ipynb)
- **Foco**: Pipelines de dados eficientes com `tf.data`
- **Conceitos**: Batching, shuffling, prefetching, performance

---

## 📚 Recursos Complementares

### Documentação Oficial
- [TensorFlow Guide](https://www.tensorflow.org/guide)
- [Keras API Reference](https://keras.io/api/)
- [tf.GradientTape](https://www.tensorflow.org/api_docs/python/tf/GradientTape)

### Tutoriais Recomendados
- [Neural Networks from Scratch](https://www.youtube.com/watch?v=Wo5dMEP_BbI)
- [Gradient Descent Visualization](https://www.youtube.com/watch?v=IHZwWFHWa-w)
- [Keras for Beginners](https://keras.io/getting_started/)

### Datasets para Praticar
- [Boston Housing](https://www.cs.toronto.edu/~delve/data/boston/bostonDetail.html) - Regressão
- [Iris Dataset](https://archive.ics.uci.edu/ml/datasets/iris) - Classificação
- [Titanic](https://www.kaggle.com/c/titanic) - Classificação binária

---

**🎉 Parabéns por completar o Dia 1!**

Você agora domina os fundamentos do TensorFlow e Keras, desde operações básicas com tensors até a implementação de redes neurais completas para problemas reais. Continue praticando e explorando!

---

**Última atualização**: 2025-01-10
**Tempo de estudo estimado**: 4-6 horas
**Dificuldade**: ⭐⭐⚪⚪⚪ (Intermediário - Fundamentos)
