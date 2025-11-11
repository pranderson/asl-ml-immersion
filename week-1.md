# Roteiro de Estudos da Semana 1 - ASL ML Immersion

## 🎓 Introdução - Para Iniciantes

### O que é este curso?
Este é um curso do Google Cloud focado em **Machine Learning (Aprendizado de Máquina)**. Você vai aprender a criar modelos de IA que podem fazer previsões e tomar decisões baseadas em dados.

### O que vou aprender na Semana 1?

**Em linguagem simples:**
- **Como ensinar um computador a aprender** (usando TensorFlow e Keras)
- **Como alimentar dados para modelos de IA** (pipelines de dados)
- **Como melhorar a precisão dos modelos** (feature engineering)
- **Como treinar modelos na nuvem** (Google Cloud Vertex AI)
- **Como fazer o computador "enxergar" imagens** (computer vision)

### Estrutura do Aprendizado

```
📚 Semana 1 = 4 Módulos = 13 Notebooks (exercícios práticos)

Módulo 1: Fundamentos (Como funciona?)
   └─ Aprenda os conceitos básicos de TensorFlow e Keras

Módulo 2: Engenharia de Features (Como melhorar?)
   └─ Aprenda a preparar dados para obter melhores resultados

Módulo 3: Treinamento em Cloud (Como escalar?)
   └─ Aprenda a treinar modelos grandes na nuvem

Módulo 4: Visão Computacional (Como ver?)
   └─ Aprenda a fazer IA reconhecer imagens
```

### Pré-requisitos Recomendados
- ✅ Python básico (variáveis, funções, loops)
- ✅ Conceitos básicos de matemática (álgebra, estatística básica)
- ✅ Conta no Google Cloud (para exercícios práticos)
- ⚠️ **Não precisa ser expert em nada!** O curso ensina desde o básico.

---

## Validação da Lista ✅

A lista de notebooks está **CORRETA** e bem alinhada com os objetivos de aprendizagem da primeira semana do curso. Todos os notebooks selecionados existem no repositório e cobrem adequadamente os tópicos listados.

---

## Módulo 1: Introduction to Keras & tf.data

> **🎯 O que você vai aprender neste módulo:**
> Como criar modelos de Machine Learning do zero, desde entender o que são "tensors" (os blocos de construção dos dados) até construir redes neurais completas. É como aprender a montar um carro: primeiro entendemos as peças, depois montamos componentes simples, e finalmente construímos o veículo completo.

### 1. Core TensorFlow
> **💡 Analogia:** Se ML fosse construir uma casa, este notebook ensina a trabalhar com os tijolos básicos (tensors) e a misturar o cimento (calcular gradientes).
**Notebook:** [notebooks/introduction_to_tensorflow/labs/1_core_tensorflow.ipynb](notebooks/introduction_to_tensorflow/labs/1_core_tensorflow.ipynb)

**Objetivos:**
- Aprender operações básicas com Tensors (constantes e variáveis)
- Dominar `tf.GradientTape` para diferenciação automática
- Implementar regressão linear do zero usando gradient descent

**Key Points:**
- ⚠️ **Diferença entre `tf.constant` e `tf.Variable`**: Constantes são imutáveis, variáveis podem ser alteradas com `.assign()`, `.assign_add()`, `.assign_sub()`
- 🎯 **tf.GradientTape**: Contexto essencial para calcular gradientes automaticamente - wrap o cálculo de loss dentro dele
- 🔧 **Training Loop**: Pattern básico: calcular gradientes → atualizar pesos → calcular loss → repetir
- 📊 **Interoperabilidade**: TensorFlow trabalha nativamente com Python lists e NumPy arrays
- 💡 **Feature Engineering Manual**: O exercício bonus mostra como criar features não-lineares (f1, f2, f3, f4, f5) para modelar funções complexas

---

### 2. Dataset API
> **💡 Analogia:** Como uma esteira de produção em uma fábrica - você aprende a organizar e processar grandes volumes de dados de forma eficiente, enviando-os em "lotes" para o modelo.

**Notebook:** [notebooks/introduction_to_tensorflow/labs/2_dataset_api.ipynb](notebooks/introduction_to_tensorflow/labs/2_dataset_api.ipynb)

**Objetivos:**
- Criar pipelines de dados escaláveis com `tf.data`
- Ler dados de memória e de disco (CSV files)
- Implementar batching, shuffling e prefetching para otimização

**Key Points:**
- 🎯 **tf.data.Dataset.from_tensor_slices**: Cria dataset a partir de tensors em memória
- 📁 **make_csv_dataset**: High-level API para ler CSVs (retorna OrderedDict)
- 🔄 **TextLineDataset**: Low-level API para controle total sobre parsing
- ⚡ **Performance Pattern**: `.cache()` → `.shuffle()` → `.repeat()` → `.batch()` → `.prefetch(1)`
- 🎲 **Shuffle**: Use `shuffle=False` em eval, `shuffle=True` em train para distribuir dados entre workers
- 🔑 **Features e Labels**: Sempre separe features do label usando `.map(features_and_labels)`
- 📊 **Batch Size**: Impacta velocidade de treino e convergência - experimente valores diferentes

---

### 3. Keras Sequential API
> **💡 Analogia:** Como montar um sanduíche - você empilha ingredientes em ordem: pão → alface → queijo → presunto → pão. Cada camada processa a anterior sequencialmente.

**Notebook:** [notebooks/introduction_to_tensorflow/labs/3_keras_sequential_api_vertex.ipynb](notebooks/introduction_to_tensorflow/labs/3_keras_sequential_api_vertex.ipynb)

**Objetivos:**
- Construir DNNs usando Keras Sequential API
- Treinar e avaliar modelos com `.fit()` e `.evaluate()`
- Fazer deploy de modelos na Vertex AI
- Realizar predições online com modelos deployados

**Key Points:**
- 🏗️ **Sequential API**: Para modelos lineares (camada por camada, sem compartilhamento)
- 📦 **Model.compile()**: Define optimizer, loss function e metrics
- 🎯 **Custom Metrics**: Crie métricas personalizadas (ex: `rmse = tf.sqrt(tf.reduce_mean(tf.square(y_pred - y_true)))`)
- 💾 **SavedModel Format**: Use `tf.saved_model.save()` para exportar - formato padrão para serving
- ☁️ **Vertex AI Deploy**: `Model.upload()` → `.deploy()` → `.predict()`
- 🧹 **Cleanup**: Sempre faça `endpoint.undeploy_all()` e `endpoint.delete()` para evitar cobranças
- 🔍 **saved_model_cli**: Ferramenta para inspecionar assinaturas de modelos salvos

---

### 4. Keras Functional API
> **💡 Analogia:** Como uma cozinha profissional - você tem múltiplos chefs (inputs) trabalhando em paralelo, alguns pratos se misturam (concatenate), e tudo converge para o prato final (output).

**Notebook:** [notebooks/introduction_to_tensorflow/labs/4_keras_functional_api.ipynb](notebooks/introduction_to_tensorflow/labs/4_keras_functional_api.ipynb)

**Objetivos:**
- Entender quando usar Functional API vs Sequential API
- Implementar arquitetura Wide & Deep
- Trabalhar com preprocessing layers (Discretization, HashedCrossing, Embedding)
- Criar modelos com múltiplos inputs e topologias complexas

**Key Points:**
- 🏗️ **Functional API vs Sequential**: Use Functional quando precisar de múltiplos inputs/outputs, shared layers ou topologia não-linear
- 🌐 **Wide & Deep Architecture**: Combina memorização (wide - linear) com generalização (deep - DNN)
  - **Wide**: Features cruzadas, one-hot encoded, direto para output
  - **Deep**: Features embedadas passam por camadas densas
- 🪣 **Discretization Layer**: Bucketiza features numéricas (lat/lon → buckets)
- ➕ **HashedCrossing Layer**: Feature crossing com hash para evitar explosão de dimensionalidade
- 🎨 **Embedding Layer**: Aprende representações densas de features categóricas
- 🔗 **Concatenate Layer**: Combina múltiplas saídas de layers
- 📊 **Virtual Epochs Pattern**: `NUM_TRAIN_EXAMPLES // (BATCH_SIZE * NUM_EVALS)` para controlar frequência de avaliação

---

### 5. Tensors and Variables (Opcional/Complementar)
**Notebook:** [notebooks/introduction_to_tensorflow/labs/tensors-variables.ipynb](notebooks/introduction_to_tensorflow/labs/tensors-variables.ipynb)

**Objetivos:**
- Aprofundar entendimento sobre Tensors
- Manipulação avançada de tensors e variáveis

**Key Points:**
- 🔄 Este é um notebook complementar ao #1
- 📚 Recomendo fazer após completar os notebooks 1-4 se precisar de mais prática

---

## Módulo 2: Feature Engineering

> **🎯 O que você vai aprender neste módulo:**
> "Garbage in, garbage out" - mesmo o melhor modelo falha com dados ruins. Aqui você aprende a "preparar ingredientes" (features) para que seu modelo "cozinhe" melhor. É a diferença entre usar legumes frescos ou estragados em uma receita!

### 6. Basic Feature Engineering in Keras
> **💡 Analogia:** Como preparar ingredientes antes de cozinhar - você lava (normaliza), corta em pedaços uniformes (bucketiza), mistura temperos (feature cross), e organiza tudo antes de levar ao fogo.

**O que você vai fazer na prática:**
- Transformar "INLAND" e "NEAR OCEAN" em números que o modelo entende
- Normalizar idade de 0-100 anos para escala 0-1
- Criar "super-features" combinando idade × localização
**Notebook:** [notebooks/feature_engineering/labs/3_keras_basic_feat_eng.ipynb](notebooks/feature_engineering/labs/3_keras_basic_feat_eng.ipynb)

**Objetivos:**
- Criar pipelines de input com `tf.data`
- Engenheirar features categóricas, numéricas e bucketizadas
- Implementar feature crosses
- Aplicar normalização com min-max scaling

**Key Points:**
- 📊 **Dataset**: California Housing (1990 Census data)
- 🔢 **Numeric Columns**: Sempre normalize com `normalizer_fn` (min-max ou z-score)
- 🏷️ **Categorical Features**:
  - `categorical_column_with_vocabulary_list` → `indicator_column` (one-hot)
  - Exemplo: ocean_proximity (INLAND, NEAR OCEAN, etc.)
- 🪣 **Bucketized Columns**: `fc.bucketized_column()` para discretizar features contínuas (ex: housing_median_age)
- ➕ **Feature Crosses**: `fc.crossed_column()` combina features (ex: age × ocean_proximity)
- 🎯 **DenseFeatures Layer**: `tf.keras.layers.DenseFeatures(feature_columns)` transforma feature columns em dense tensors
- 📈 **Análise de Performance**: Compare predições antes e depois de feature engineering

---

### 7. Advanced Feature Engineering in Keras
**Notebook:** [notebooks/feature_engineering/labs/4_keras_adv_feat_eng.ipynb](notebooks/feature_engineering/labs/4_keras_adv_feat_eng.ipynb)

**Objetivos:**
- Técnicas avançadas de feature engineering
- Features derivadas e transformações complexas
- Otimização de pipeline de features

**Key Points:**
- 🔬 **Derived Features**: Crie features combinando outras (ex: households_per_population, rooms_per_household)
- 🎯 **Feature Selection**: Nem todas features melhoram o modelo - experimente e compare
- 📊 **Feature Importance**: Analise quais features mais impactam predições
- 🔄 **Iteração**: Feature engineering é processo iterativo - teste, avalie, refine

---

## Módulo 3: Vertex AI - Training, Tuning & Deployment

> **🎯 O que você vai aprender neste módulo:**
> Seu laptop não aguenta treinar modelos com milhões de dados? Este módulo ensina a usar o "supercomputador" do Google Cloud. É como sair da sua cozinha caseira e usar a estrutura de um restaurante 5 estrelas - mais poder, mais eficiência, mas você precisa aprender a operar tudo.

### 8. Training at Scale with Vertex AI
> **💡 Analogia:** Como enviar sua receita para um chef profissional - você empacota sua receita (código Python), envia os ingredientes (dados no GCS), e o chef Google prepara o prato (treina o modelo) usando equipamento industrial.

**O que você vai fazer na prática:**
- Empacotar seu código Python como um "pacote profissional"
- Enviar 1 milhão de exemplos para treinar na nuvem
- Criar um Docker container customizado (como preparar sua própria cozinha portátil)
**Notebook:** [notebooks/building_production_ml_systems/labs/1_training_at_scale_vertex.ipynb](notebooks/building_production_ml_systems/labs/1_training_at_scale_vertex.ipynb)

**Objetivos:**
- Organizar código de treino como Python package
- Treinar modelos em cloud com Vertex AI Training Service
- Usar containers Docker para treino customizado
- Gerenciar dados no BigQuery e GCS

**Key Points:**
- 📦 **Python Package Structure**:
  ```
  taxifare/
    ├── trainer/
    │   ├── __init__.py
    │   ├── model.py      # Lógica do modelo
    │   └── task.py       # Entry point com argumentos CLI
    └── setup.py          # Package configuration
  ```
- ☁️ **BigQuery → GCS**: Export data com `bq extract` para CSV no Google Cloud Storage
- 🎯 **train_and_evaluate()**: Function parametrizada com `hparams` dict
- 📝 **task.py**: Parse argumentos CLI com `argparse` e invoca train_and_evaluate()
- 🚀 **gcloud ai custom-jobs create**: Submit jobs para Vertex AI
- 🐳 **Custom Containers**:
  - `Dockerfile` → `docker build` → `docker push` → Artifact Registry
  - Maior controle sobre ambiente e dependências
- ⚙️ **Hyperparameters**: `batch_size`, `num_examples_to_train_on`, `nbuckets`, `lr`, `nnsize`
- 💰 **Cost Management**: Training jobs cobram por tempo de máquina

---

### 9. Hyperparameter Tuning with Vertex AI
**Notebook:** [notebooks/building_production_ml_systems/labs/2_hyperparameter_tuning_vertex.ipynb](notebooks/building_production_ml_systems/labs/2_hyperparameter_tuning_vertex.ipynb)

**Objetivos:**
- Configurar estudos de otimização de hiperparâmetros
- Usar algoritmos de busca (Grid, Random, Bayesian)
- Analisar resultados de tuning
- Selecionar melhor configuração

**Key Points:**
- 🎯 **Vertex AI Hyperparameter Tuning**: Serviço gerenciado para busca de hiperparâmetros
- 🔍 **Search Algorithms**:
  - Grid Search: Testa todas combinações
  - Random Search: Amostragem aleatória
  - Bayesian Optimization: Mais eficiente, aprende com trials anteriores
- 📊 **Métricas**: Defina qual métrica otimizar (minimize loss ou maximize accuracy)
- 🎛️ **Parameter Specs**: Define ranges e scales (LINEAR, LOG, REVERSE_LOG)
- 📈 **Parallel Trials**: Execute múltiplos trials simultaneamente
- 💡 **Best Practices**:
  - Comece com range amplo, depois refine
  - Use log scale para learning rate
  - Limite max trials baseado em budget

---

### 10. Train Keras Model on Vertex AI (Babyweight)
**Notebook:** [notebooks/end-to-end-structured/labs/5a_train_keras_vertex_babyweight.ipynb](notebooks/end-to-end-structured/labs/5a_train_keras_vertex_babyweight.ipynb)

**Objetivos:**
- Aplicar pipeline completo de treino no Vertex AI
- Trabalhar com dataset estruturado real (Babyweight)
- Preparar modelo para deployment

**Key Points:**
- 🍼 **Babyweight Dataset**: Predição de peso de bebês ao nascer
- 🔄 **End-to-End Pipeline**: Data prep → Feature engineering → Training → Export
- ☁️ **Vertex AI Integration**: Treino escalável na cloud
- 📦 **Model Export**: SavedModel format pronto para deployment

---

### 11. Deploy Keras Model on Vertex AI (Babyweight)
**Notebook:** [notebooks/end-to-end-structured/labs/5b_deploy_keras_vertex_babyweight.ipynb](notebooks/end-to-end-structured/labs/5b_deploy_keras_vertex_babyweight.ipynb)

**Objetivos:**
- Fazer deploy de modelo treinado como endpoint
- Configurar serving containers
- Realizar predições online
- Monitorar e gerenciar endpoints

**Key Points:**
- 🚀 **Endpoint Deployment**: `Model.upload()` → `.deploy(machine_type, replica_count)`
- 🖥️ **Machine Types**: Escolha baseado em latência/custo (n1-standard-2, n1-standard-4, etc.)
- 🔄 **Scaling**: Configure min/max replicas para auto-scaling
- 🧪 **Online Predictions**: `endpoint.predict(instances)`
- 📊 **Monitoring**: Acompanhe latência, requests, erros no console
- 💰 **Cost**: Cobrado por node-hour, mantenha `min_replica_count=1`
- 🧹 **Cleanup**: `undeploy_all()` → `delete()` quando não usar

---

## Módulo 4: Classification and Computer Vision

> **🎯 O que você vai aprender neste módulo:**
> Como fazer computadores "enxergarem"! Você vai descobrir que, para um computador, uma imagem não passa de uma tabela gigante de números. Vamos ensinar a máquina a reconhecer dígitos escritos à mão - o "Hello World" da visão computacional.

### 12. MNIST Linear Model
> **💡 Analogia:** Como ensinar uma criança a reconhecer números - começamos simples (modelo linear vê apenas pixels individuais) e depois evoluímos para técnicas mais sofisticadas (CNN vê padrões e formas).

**O que você vai fazer na prática:**
- Ver como uma imagem 28×28 vira 784 números
- Treinar um modelo que alcança 88% de acerto (igual ao primeiro modelo de 1998!)
- Visualizar o que o computador "vê" quando aprende um número
**Notebook:** [notebooks/image_models/labs/1_mnist_linear.ipynb](notebooks/image_models/labs/1_mnist_linear.ipynb)

**Objetivos:**
- Entender como computadores "veem" imagens
- Implementar classificador linear para MNIST
- Analisar predições incorretas
- Visualizar o que o modelo aprende

**Key Points:**
- 🖼️ **MNIST Dataset**: 28×28 pixels, grayscale (0-255), dígitos 0-9
- 📊 **Image as Data**: Cada pixel é um feature (784 features total + 1 bias)
- 🎯 **Linear Classifier (1998)**: 88% accuracy - benchmark histórico
- 🔧 **Architecture**:
  - `Flatten()` → `Dense(10)` → `Softmax()`
  - 785 weights × 10 neurons = 7,850 parameters
- 📈 **Normalization**: Scale pixels de [0,255] para [0,1]: `x/255.0`
- 🔢 **One-Hot Encoding**: Labels 0-9 → vetores [0,0,1,0,0,0,0,0,0,0]
- 🎨 **Weight Visualization**: `model.layers[1].get_weights()[0][:, digit].reshape(28,28)`
- 🔍 **Error Analysis**: Procure predições incorretas para entender limitações
- ⚠️ **Limitation**: Modelo linear não captura relações espaciais em imagens

---

### 13. MNIST Models with Vertex AI (DNN & CNN)
> **💡 Analogia:** Evolução da visão - modelo linear é como ver o mundo em preto e branco, DNN adiciona tons de cinza, e CNN finalmente vê em HD colorido com profundidade.

**O que você vai fazer na prática:**
- Comparar 3 modelos lado a lado: Linear (88%) vs DNN (96%) vs CNN (99%)
- Entender por que CNN é o "padrão ouro" para imagens
- Ver a evolução de 25 anos de IA em apenas 2 notebooks!

**Notebook:** [notebooks/image_models/labs/2_mnist_models_vertex.ipynb](notebooks/image_models/labs/2_mnist_models_vertex.ipynb)

**Objetivos:**
- Implementar DNN (Deep Neural Network) para MNIST
- Implementar CNN (Convolutional Neural Network)
- Comparar performance: Linear vs DNN vs CNN
- Treinar modelos no Vertex AI

**Key Points:**
- 🧠 **DNN Architecture**:
  - Multiple hidden layers com ReLU activation
  - Dropout para regularização
  - 95-97% accuracy
- 🎯 **CNN Architecture**:
  - `Conv2D` layers capturam features espaciais
  - `MaxPooling2D` reduz dimensionalidade
  - `Flatten` → `Dense` layers para classificação
  - 98-99% accuracy
- 📊 **Comparison**:
  - Linear: ~88% (rápido, simples)
  - DNN: ~96% (melhor que linear, mais lento)
  - CNN: ~99% (state-of-art para imagens, mais complexo)
- 🔍 **Convolutional Layers**: Detectam features locais (edges, curves, patterns)
- 🎯 **Pooling Layers**: Reduzem tamanho mantendo informação importante
- ☁️ **Vertex AI Training**: Scale training com GPUs/TPUs
- 📈 **Overfitting**: Use Dropout, Early Stopping, Data Augmentation

---

---

## 📝 Resumo Dia 1 - Core TensorFlow & Fundamentos

### 🎯 O que foi aprendido

#### 1. Tensors e Variáveis
- **tf.constant**: Valores imutáveis, não podem ser alterados após criação
- **tf.Variable**: Valores mutáveis, podem ser modificados durante treinamento
  - `.assign(new_value)` - atribui novo valor
  - `.assign_add(value)` - adiciona valor
  - `.assign_sub(value)` - subtrai valor
- **Shape e Rank**: Dimensões dos tensors
  - 0-D (scalar): `tf.constant(5)`
  - 1-D (vector): `tf.constant([1, 2, 3])`
  - 2-D (matrix): `tf.constant([[1, 2], [3, 4]])`
  - 3-D+: imagens, vídeos

#### 2. Operações Point-wise
- **Adição**: `tf.add(a, b)` ou `a + b`
- **Multiplicação**: `tf.multiply(a, b)` ou `a * b`
- **Subtração**: `tf.subtract(a, b)` ou `a - b`
- **Operações matemáticas**: `tf.math.exp()`, `tf.math.sqrt()`, `tf.square()`, etc.
- **Interoperabilidade**: TensorFlow funciona nativamente com Python lists e NumPy arrays

#### 3. TensorFlow vs Keras
- **TensorFlow**: Escrito em C++, pode usar Python mas requer mais código
- **Keras**: Abstração de alto nível, mais fácil de usar
- **Keras 3**: Roda em cima de PyTorch, TensorFlow e JAX

#### 4. Keras APIs
- **Sequential API**: Modelos lineares, camadas empilhadas em sequência
  - Uso: Problemas simples onde cada camada conecta apenas à próxima
  - Exemplo: `Input → Dense → Dense → Output`
- **Functional API**: Modelos complexos com múltiplas entradas/saídas
  - Uso: Arquiteturas como Wide & Deep, múltiplos inputs
  - Permite topologias não-lineares e compartilhamento de camadas

#### 5. Redes Neurais Artificiais (ANNs)
- **Input Layer**: Camada de entrada, recebe os dados
- **Hidden Layers**: Camadas intermediárias que processam features
- **Output Layer**: Camada de saída com predições
- **Regressão Linear**: Termina em 1 neurônio com função de ativação linear

#### 6. Funções de Ativação
- **Linear**: Para problemas de regressão (prever valores contínuos)
- **ReLU (Rectified Linear Unit)**: Mais usada em camadas ocultas
  - `f(x) = max(0, x)`
  - Vantagem: Simples, eficiente, evita vanishing gradient
- **Softmax**: Para classificação multiclasse
  - Transforma outputs em probabilidades que somam 1
  - Exemplo: [0.1, 0.7, 0.2] para 3 classes

#### 7. Loss Functions (Funções de Perda)
- **MSE (Mean Squared Error)**: Para regressão
  - Formula: `MSE = (1/m) * Σ(ŷ - y)²`
  - Mede erro quadrático médio entre predição e valor real
- **Cross-Entropy**: Para classificação
- **Objetivo**: Minimizar loss ajustando pesos do modelo

#### 8. Batches e Epochs
- **Batch**: Grupo de exemplos processados juntos
  - Batch size comum: 16, 32, 64, 128, 256
  - Trade-off: Maior batch = mais rápido mas usa mais memória
- **Epoch**: Uma passada completa pelo dataset de treinamento
- **Backpropagation**: Algoritmo que propaga erro de volta para ajustar pesos

#### 9. Gradient Descent & Learning Rate
- **Gradient Descent**: Algoritmo de otimização que minimiza loss
  - Ajusta pesos na direção oposta ao gradiente
  - `weight_new = weight_old - learning_rate × gradient`
- **Learning Rate**: Tamanho do passo ao aprender
  - Muito alto: Não converge, "pula" o mínimo
  - Muito baixo: Aprende devagar, pode travar em mínimo local
  - Valores típicos: 0.001 a 0.01
- **Hiperparâmetros**: Valores configurados antes do treino
  - Learning rate, batch size, número de epochs, arquitetura da rede

#### 10. tf.GradientTape
- **Conceito**: Contexto para calcular gradientes automaticamente
- **Diferenciação Automática**: TensorFlow calcula derivadas para você
- **Uso**:
  ```python
  with tf.GradientTape() as tape:
      loss = loss_function(X, Y, weights)
  gradients = tape.gradient(loss, weights)
  ```
- **Aplicação**: Essencial para implementar training loops customizados
- **Vantagem**: Não precisa calcular derivadas manualmente

#### 11. Training Loop Básico
1. **Forward Pass**: Calcular predições e loss
2. **Backward Pass**: Calcular gradientes com `tf.GradientTape`
3. **Update Weights**: Ajustar pesos usando gradientes
4. **Repetir**: Por N epochs até convergência

```python
for epoch in range(EPOCHS):
    with tf.GradientTape() as tape:
        predictions = model(X)
        loss = loss_function(predictions, Y)
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
```

#### 12. Feature Engineering Manual (Bonus)
- **Problema**: Modelos lineares não capturam relações não-lineares
- **Solução**: Criar features não-lineares manualmente
- **Exemplo do notebook**: Para modelar `y = x * e^(-x²)`
  - f1 = 1 (bias)
  - f2 = x
  - f3 = x²
  - f4 = √x
  - f5 = e^x
- **Resultado**: Combinar features não-lineares em modelo linear pode aproximar funções complexas

### 🔑 Key Takeaways
- ✅ TensorFlow = baixo nível (mais controle), Keras = alto nível (mais fácil)
- ✅ `tf.constant` é imutável, `tf.Variable` é mutável
- ✅ `tf.GradientTape` é essencial para calcular gradientes automaticamente
- ✅ Learning rate é o hiperparâmetro mais crítico do treinamento
- ✅ Gradient descent ajusta pesos minimizando loss
- ✅ ReLU é a função de ativação mais usada
- ✅ Feature engineering manual pode melhorar drasticamente o desempenho

### 💡 Conceitos Importantes
- **Diferença Sequential vs Functional API**: Sequential para modelos simples lineares, Functional para arquiteturas complexas
- **Por que normalizar features**: Facilita convergência e acelera treinamento
- **Importância do learning rate**: Controla velocidade e estabilidade do aprendizado

---

## 📋 Ordem Recomendada de Estudo

1. **Dia 1-2: TensorFlow Basics**
   - 1_core_tensorflow.ipynb ✅ (Concluído - Resumo acima)
   - 2_dataset_api.ipynb

2. **Dia 2-3: Keras APIs**
   - 3_keras_sequential_api_vertex.ipynb
   - 4_keras_functional_api.ipynb

3. **Dia 4: Feature Engineering**
   - 3_keras_basic_feat_eng.ipynb
   - 4_keras_adv_feat_eng.ipynb

4. **Dia 5: Vertex AI Training**
   - 1_training_at_scale_vertex.ipynb
   - 2_hyperparameter_tuning_vertex.ipynb

5. **Dia 6: End-to-End Deployment**
   - 5a_train_keras_vertex_babyweight.ipynb
   - 5b_deploy_keras_vertex_babyweight.ipynb

6. **Dia 7: Computer Vision**
   - 1_mnist_linear.ipynb
   - 2_mnist_models_vertex.ipynb

---

## 🎯 Dicas Gerais de Estudo

✅ **Execute TODO exercício** - Preencha todos os TODOs nos notebooks
✅ **Compare com Solutions** - Notebooks em `/solutions` para referência
✅ **Experimente Variações** - Mude hiperparâmetros, arquiteturas, features
✅ **Monitore Custos** - Sempre delete endpoints e recursos após uso
✅ **Documente Learnings** - Anote insights e dúvidas para revisão

## ⚠️ Pontos de Atenção

🔴 **GCP Costs**: Endpoints deployados cobram por hora - sempre limpe recursos
🔴 **Quotas**: Vertex AI tem quotas de CPU/GPU - verifique limits do projeto
🔴 **Data Location**: Use mesma região para GCS, BigQuery e Vertex AI
🔴 **Python Package**: Estrutura correta é crucial para Vertex AI training
🔴 **Dependencies**: Documente todas libs no requirements.txt ou Dockerfile

---

---

## 📖 Glossário de Termos Técnicos

### Conceitos Fundamentais

**🔹 Machine Learning (ML)**
- **O que é:** Técnica que ensina computadores a aprenderem com dados, sem programar regras explícitas
- **Exemplo prático:** Em vez de programar "se temperatura > 30, então é quente", o modelo aprende sozinho analisando milhares de exemplos

**🔹 Tensor**
- **O que é:** Container de dados (como uma planilha Excel multidimensional)
- **Tipos:**
  - 0-D: número único (scalar) → `5`
  - 1-D: lista (vector) → `[1, 2, 3, 4]`
  - 2-D: tabela (matrix) → `[[1, 2], [3, 4]]`
  - 3-D+: cubos/hipercubos → imagens, vídeos

**🔹 Gradient Descent**
- **O que é:** Método para o modelo "aprender" ajustando seus pesos
- **Analogia:** Como descer uma montanha no nevoeiro - você vai tentando pequenos passos na direção que desce mais, até chegar ao vale (mínimo do erro)

**🔹 Neural Network (Rede Neural)**
- **O que é:** Modelo inspirado no cérebro humano, com camadas de "neurônios" artificiais
- **Como funciona:** Dados entram → passam por várias camadas → saída é a predição

### Componentes de Keras

**🔹 Sequential Model**
- **O que é:** Modelo onde as camadas são empilhadas uma após a outra (linear)
- **Quando usar:** Problemas simples, onde cada camada só conecta com a próxima
- **Exemplo:** Input → Camada1 → Camada2 → Output

**🔹 Functional API**
- **O que é:** Modelo mais flexível, permite conexões complexas entre camadas
- **Quando usar:** Quando precisa de múltiplas entradas/saídas, ou arquiteturas como Wide & Deep
- **Exemplo:** Input1 → Camada1 ↘
                                     → Merge → Output
           Input2 → Camada2 ↗

**🔹 Layer (Camada)**
- **Dense:** Camada totalmente conectada - cada neurônio conecta com todos da camada anterior
- **Flatten:** Transforma matriz em vetor (ex: imagem 28×28 → vetor de 784 valores)
- **Dropout:** "Desliga" neurônios aleatoriamente durante treino para evitar overfitting
- **Conv2D:** Camada convolucional - detecta padrões em imagens (bordas, texturas)
- **MaxPooling2D:** Reduz tamanho da imagem mantendo informações importantes

### Data Pipeline (Pipeline de Dados)

**🔹 tf.data.Dataset**
- **O que é:** Sistema para carregar e processar dados de forma eficiente
- **Por que usar:** Processa dados em paralelo enquanto o modelo treina (mais rápido!)

**🔹 Batch (Lote)**
- **O que é:** Grupo de exemplos processados juntos
- **Exemplo:** Em vez de processar 1 imagem por vez, processa 32 imagens juntas
- **Batch Size comum:** 16, 32, 64, 128, 256

**🔹 Epoch (Época)**
- **O que é:** Uma passada completa por todo o dataset de treinamento
- **Exemplo:** Se você tem 1000 imagens e treina 10 epochs, o modelo "vê" 10.000 imagens no total

**🔹 Shuffle (Embaralhar)**
- **O que é:** Mistura aleatória dos dados antes de treinar
- **Por que:** Evita que o modelo aprenda ordem/padrões indesejados nos dados

### Feature Engineering (Engenharia de Features)

**🔹 Feature (Característica)**
- **O que é:** Uma propriedade dos seus dados usada para fazer predições
- **Exemplo:** Para prever preço de casa: número de quartos, localização, área

**🔹 Normalization (Normalização)**
- **O que é:** Ajustar valores para mesma escala (ex: 0 a 1)
- **Por que:** Features com escalas diferentes atrapalham o aprendizado
- **Exemplo:** Idade (0-100) e Salário (20k-200k) → ambos viram 0-1

**🔹 One-Hot Encoding**
- **O que é:** Transforma categorias em vetores binários
- **Exemplo:**
  - Cores: [Vermelho, Azul, Verde]
  - Vermelho → [1, 0, 0]
  - Azul → [0, 1, 0]
  - Verde → [0, 0, 1]

**🔹 Bucketization (Discretização)**
- **O que é:** Divide valores contínuos em "baldes" (intervalos)
- **Exemplo:** Idade → Young (0-25), Adult (26-60), Senior (61+)

**🔹 Feature Cross (Cruzamento de Features)**
- **O que é:** Combina múltiplas features para capturar interações
- **Exemplo:** Lat×Lon cria "regiões" geográficas únicas

**🔹 Embedding**
- **O que é:** Representação densa de categorias (alternativa ao one-hot)
- **Vantagem:** Usa menos memória e captura similaridades
- **Exemplo:** Países → vetores onde países similares ficam próximos

### Treinamento e Avaliação

**🔹 Loss Function (Função de Perda)**
- **O que é:** Métrica que diz "quão errado" está o modelo
- **Tipos comuns:**
  - **MSE (Mean Squared Error):** Para regressão (prever números)
  - **Cross-Entropy:** Para classificação (prever categorias)

**🔹 Optimizer (Otimizador)**
- **O que é:** Algoritmo que ajusta pesos para minimizar loss
- **Tipos comuns:**
  - **SGD:** Mais simples
  - **Adam:** Mais usado (adapta learning rate automaticamente)

**🔹 Learning Rate**
- **O que é:** Tamanho do "passo" que o modelo dá ao aprender
- **Muito alto:** Pula o mínimo, não aprende
- **Muito baixo:** Aprende muito devagar
- **Típico:** 0.001 (1e-3) a 0.01 (1e-2)

**🔹 Overfitting (Sobreajuste)**
- **O que é:** Modelo decora dados de treino mas erra em dados novos
- **Sinais:** Accuracy de treino > 95%, accuracy de teste < 80%
- **Soluções:** Dropout, mais dados, regularização

**🔹 Train/Validation/Test Split**
- **Train (70%):** Dados para treinar o modelo
- **Validation (15%):** Dados para ajustar hiperparâmetros
- **Test (15%):** Dados para avaliação final (nunca visto durante treino!)

### Vertex AI (Google Cloud)

**🔹 Vertex AI**
- **O que é:** Plataforma do Google Cloud para treinar e deployar modelos de ML
- **Vantagens:** Escala automática, GPUs/TPUs poderosos, gerenciamento facilitado

**🔹 Training Job**
- **O que é:** Processo de treinar seu modelo na nuvem
- **Como funciona:** Você envia código + dados → Google Cloud treina → recebe modelo treinado

**🔹 Endpoint**
- **O que é:** URL onde seu modelo fica disponível para fazer predições online
- **Como usar:** Envia dados (JSON) → recebe predição
- **⚠️ Cuidado:** Cobra por hora que fica ativo!

**🔹 Hyperparameter Tuning**
- **O que é:** Busca automática pelos melhores hiperparâmetros
- **Exemplo:** Testa 100 combinações de learning rate, batch size, layers, etc.
- **Resultado:** Encontra a melhor configuração automaticamente

**🔹 SavedModel**
- **O que é:** Formato padrão do TensorFlow para salvar modelos treinados
- **Contém:** Arquitetura + pesos + assinatura (como usar o modelo)

### Computer Vision (Visão Computacional)

**🔹 MNIST**
- **O que é:** Dataset famoso de dígitos escritos à mão (0-9)
- **Tamanho:** 70.000 imagens 28×28 pixels
- **Por que é usado:** Benchmark clássico, simples de treinar

**🔹 CNN (Convolutional Neural Network)**
- **O que é:** Tipo de rede neural especializada em imagens
- **Como funciona:** Detecta padrões simples (bordas) → combina em padrões complexos (formas) → reconhece objetos

**🔹 Convolutional Layer**
- **O que é:** Aplica filtros para detectar features (bordas, texturas, padrões)
- **Vantagem:** Detecta features independente da posição na imagem

**🔹 Pooling Layer**
- **O que é:** Reduz dimensões da imagem mantendo informações importantes
- **MaxPooling:** Pega o valor máximo de cada região
- **Vantagem:** Reduz computação e torna modelo mais robusto

**🔹 Data Augmentation**
- **O que é:** Cria variações dos dados de treino (rotação, zoom, flip)
- **Por que:** Aumenta quantidade de dados e previne overfitting

---

## 🛠️ Setup Inicial - Passo a Passo

### 1. Criar Conta Google Cloud (se não tiver)
```
1. Acesse: https://cloud.google.com/
2. Clique em "Start Free" (recebe $300 de créditos grátis!)
3. Siga as instruções para criar a conta
```

### 2. Criar um Projeto
```
1. Acesse: https://console.cloud.google.com/
2. Clique no seletor de projeto (topo) → "New Project"
3. Nome: "asl-ml-immersion" (ou outro de sua preferência)
4. Clique "Create"
```

### 3. Ativar APIs Necessárias
```
No Cloud Console, ative estas APIs:
- Vertex AI API
- Cloud Storage API
- BigQuery API
- Compute Engine API

(Procure cada uma na barra de busca e clique "Enable")
```

### 4. Criar um Bucket no Cloud Storage
```
1. Menu → Cloud Storage → Buckets → Create Bucket
2. Nome: mesmo nome do seu projeto
3. Região: us-central1 (recomendado)
4. Clique "Create"
```

### 5. Ambiente de Desenvolvimento
Você tem 3 opções:

**Opção A: Vertex AI Workbench (Recomendado para iniciantes)**
```
1. Menu → Vertex AI → Workbench
2. New Notebook → TensorFlow Enterprise 2.12
3. Região: us-central1
4. Machine type: n1-standard-4
5. Create
6. Clique "Open JupyterLab" quando pronto
```

**Opção B: Colab (Grátis, mas limitado)**
```
1. Acesse: https://colab.research.google.com/
2. Conecte sua conta Google
3. Upload notebooks do curso
4. No menu: Runtime → Change runtime type → GPU (opcional)
```

**Opção C: Local (Requer instalação)**
```bash
# Instale Python 3.8+ e pip
pip install tensorflow==2.12.0
pip install google-cloud-aiplatform
pip install pandas matplotlib jupyter
```

### 6. Clone o Repositório do Curso
```bash
git clone https://github.com/GoogleCloudPlatform/asl-ml-immersion.git
cd asl-ml-immersion
```

### 7. Configure Credenciais (se usar local)
```bash
# Instale gcloud CLI: https://cloud.google.com/sdk/docs/install
gcloud auth login
gcloud config set project SEU-PROJECT-ID
gcloud auth application-default login
```

---

## 📚 Recursos Adicionais para Estudo

### Documentação Oficial
- 📘 [TensorFlow Documentation](https://www.tensorflow.org/api_docs)
- 📗 [Keras Guide](https://keras.io/guides/)
- 📙 [Vertex AI Documentation](https://cloud.google.com/vertex-ai/docs)

### Tutoriais Complementares
- 🎥 [TensorFlow in 100 Seconds](https://www.youtube.com/watch?v=i8NETqtGHms)
- 📖 [Machine Learning Crash Course (Google)](https://developers.google.com/machine-learning/crash-course)
- 🎓 [Deep Learning Specialization (Coursera)](https://www.coursera.org/specializations/deep-learning)

### Comunidades
- 💬 [TensorFlow Forum](https://discuss.tensorflow.org/)
- 🐦 [r/MachineLearning (Reddit)](https://www.reddit.com/r/MachineLearning/)
- 💼 [Google Cloud Community](https://www.googlecloudcommunity.com/)

### Datasets para Praticar
- 🔢 [Kaggle Datasets](https://www.kaggle.com/datasets)
- 📊 [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/index.php)
- 🖼️ [Google Dataset Search](https://datasetsearch.research.google.com/)

---

## ❓ FAQ - Perguntas Frequentes

**Q: Preciso pagar para fazer o curso?**
A: O curso é gratuito, mas usar Vertex AI tem custos. Use os $300 de créditos grátis do Google Cloud. SEMPRE desligue recursos após usar!

**Q: Quanto tempo leva para completar a Semana 1?**
A: Entre 15-25 horas, dependendo do seu ritmo. Recomenda-se 2-3 horas por dia durante 7 dias.

**Q: Não sei Python muito bem, consigo fazer?**
A: Sim! O curso assume Python básico. Use os TODOs como guia e consulte a documentação quando precisar.

**Q: Posso usar GPU grátis?**
A: Sim, Google Colab oferece GPU gratuita (com limites). Vertex AI cobra pelo uso de GPU.

**Q: Onde encontro as soluções dos exercícios?**
A: Em cada diretório de notebooks, há uma pasta `/solutions` com as respostas.

**Q: O que fazer se meu código não funciona?**
A: 1) Leia a mensagem de erro, 2) Compare com a solução, 3) Pesquise o erro no Google, 4) Pergunte nos fóruns da comunidade.

**Q: Preciso fazer todos os 13 notebooks?**
A: Os essenciais são: 1, 2, 3, 4, 6, 8, 12, 13. Os demais complementam o conhecimento.

**Q: Como evito gastos no Google Cloud?**
A:
- ✅ Sempre delete endpoints após uso
- ✅ Pare notebooks quando não estiver usando
- ✅ Configure billing alerts (alertas de custo)
- ✅ Use sempre a menor máquina que funciona

**Q: Vale a pena fazer certificação após o curso?**
A: Sim! A certificação "Google Cloud Professional Machine Learning Engineer" é reconhecida no mercado.

---

**Boa sorte nos estudos! 🚀**

---

## ✅ Checklist de Progresso - Semana 1

### Módulo 1: Introduction to Keras & tf.data
- [ ] 1. Core TensorFlow - Operações com tensors e gradient descent
- [ ] 2. Dataset API - Pipelines de dados eficientes
- [ ] 3. Keras Sequential API - Primeiro modelo + deploy
- [ ] 4. Keras Functional API - Arquitetura Wide & Deep
- [ ] 5. Tensors & Variables (Opcional)

**✨ Marcos de Aprendizado:**
- [ ] Consegui implementar um training loop do zero
- [ ] Entendi a diferença entre `.constant` e `.Variable`
- [ ] Criei um pipeline tf.data com batch, shuffle e prefetch
- [ ] Deployei meu primeiro modelo na Vertex AI
- [ ] Implementei Wide & Deep com preprocessing layers

---

### Módulo 2: Feature Engineering
- [ ] 6. Basic Feature Engineering - Normalização, bucketização, feature cross
- [ ] 7. Advanced Feature Engineering - Features derivadas

**✨ Marcos de Aprendizado:**
- [ ] Entendi por que normalização é importante
- [ ] Criei one-hot encoding para features categóricas
- [ ] Implementei feature crosses
- [ ] Vi melhoria de performance com feature engineering

---

### Módulo 3: Vertex AI - Training, Tuning & Deployment
- [ ] 8. Training at Scale - Python package + Docker container
- [ ] 9. Hyperparameter Tuning - Busca automática
- [ ] 10. Train Babyweight Model - Pipeline completo
- [ ] 11. Deploy Babyweight Model - Endpoint online

**✨ Marcos de Aprendizado:**
- [ ] Organizei código como Python package
- [ ] Treinei modelo com 1M+ exemplos no Vertex AI
- [ ] Criei e fiz push de Docker container
- [ ] Executei hyperparameter tuning
- [ ] Deployei modelo e fiz predições online
- [ ] Limpei recursos para evitar cobranças

---

### Módulo 4: Classification and Computer Vision
- [ ] 12. MNIST Linear Model - Classificador simples
- [ ] 13. MNIST DNN & CNN - Modelos avançados

**✨ Marcos de Aprendizado:**
- [ ] Entendi como imagens viram números
- [ ] Treinei modelo linear (88% accuracy)
- [ ] Treinei DNN (96% accuracy)
- [ ] Treinei CNN (99% accuracy)
- [ ] Visualizei o que o modelo "vê"
- [ ] Analisei predições incorretas

---

## 🎉 Objetivo Final da Semana 1

**Ao completar esta semana, você será capaz de:**
- ✅ Construir modelos de ML do zero com TensorFlow/Keras
- ✅ Criar pipelines de dados escaláveis
- ✅ Aplicar feature engineering para melhorar modelos
- ✅ Treinar modelos na nuvem usando Vertex AI
- ✅ Fazer deploy de modelos para produção
- ✅ Implementar modelos de computer vision

**🏆 Projeto Prático Sugerido:**
Combine tudo que aprendeu e crie um modelo end-to-end:
1. Escolha um dataset (ex: Kaggle)
2. Faça feature engineering
3. Treine na Vertex AI
4. Faça hyperparameter tuning
5. Deploy como endpoint
6. Faça predições

---

## 💬 Feedback e Contribuições

Encontrou algum erro ou tem sugestões? Abra uma issue no repositório ou entre em contato!

**Última atualização:** 2025-01-08
