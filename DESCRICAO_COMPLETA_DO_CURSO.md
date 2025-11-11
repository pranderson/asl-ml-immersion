# ASL ML Immersion - Descrição Completa do Curso

## Visão Geral

O **Advanced Solutions Lab (ASL) ML Immersion** é um curso abrangente e avançado de Machine Learning desenvolvido e mantido pela equipe Advanced Solutions Lab do Google Cloud Platform. Este programa foi especificamente projetado para transformar engenheiros de software sem experiência prévia em Machine Learning em praticantes avançados, com forte ênfase em sistemas de produção e na plataforma Vertex AI.

### Características Principais

- **Público-alvo**: Engenheiros de software que desejam se especializar em Machine Learning
- **Nível**: Do iniciante ao avançado
- **Foco**: Implementação prática e sistemas de produção
- **Plataforma**: Google Cloud Platform (especialmente Vertex AI)
- **Formato**: Jupyter Notebooks com exercícios práticos (labs) e soluções completas
- **Duração estimada**: 200+ horas de conteúdo hands-on

### O Que Torna Este Curso Único

1. **Orientado à Produção**: Não apenas teoria, mas como construir sistemas ML que funcionam em escala
2. **Ecossistema GCP Completo**: Integração profunda com Vertex AI, BigQuery, Cloud Storage, Kubernetes, etc.
3. **Cobertura Abrangente**: De fundamentos do TensorFlow até GenAI e Agentes LLM
4. **Estrutura Pedagógica**: Cada módulo tem notebooks de "labs" (com TODOs para praticar) e "solutions" (com código completo)
5. **Datasets Reais**: Trabalha com datasets grandes e realistas (NYC Taxi com 1 bilhão de registros, MovieLens, etc.)

---

## Estrutura do Repositório

```
asl-ml-immersion/
├── notebooks/               # 18 módulos organizados por tópico
│   ├── introduction_to_tensorflow/
│   ├── launching_into_ml/
│   ├── feature_engineering/
│   ├── building_production_ml_systems/
│   ├── docker_and_kubernetes/
│   ├── end-to-end-structured/
│   ├── image_models/
│   ├── text_models/
│   ├── time_series_prediction/
│   ├── recommendation_systems/
│   ├── kubeflow_pipelines/
│   ├── tfx_pipelines/
│   ├── model_monitoring/
│   ├── responsible_ai/
│   ├── uncertainty_aware_models/
│   ├── reinforcement_learning/
│   ├── multi_modal/
│   └── vertex_genai/
├── scripts/                 # Scripts de setup e configuração
├── kernels/                 # Kernels personalizados
├── scaffolds/               # Templates para aplicações
└── requirements.txt         # Dependências do projeto
```

---

# Módulos Detalhados

## Módulo 1: Introduction to TensorFlow

**Caminho**: `notebooks/introduction_to_tensorflow/`

**Estrutura**: 5 notebooks de labs + 5 notebooks de soluções

### Conteúdo

Este módulo estabelece as fundações essenciais do TensorFlow 2.x e Keras, preparando você para desenvolver modelos de deep learning de forma profissional.

#### Notebooks

1. **1_core_tensorflow.ipynb**
   - Operações fundamentais com tensores (constantes, variáveis, shapes)
   - Interoperabilidade com NumPy
   - Diferenciação automática com `tf.GradientTape`
   - Implementação de regressão linear do zero usando gradient descent
   - Broadcasting e operações matriciais

2. **2_dataset_api.ipynb**
   - API `tf.data` para pipelines de dados eficientes
   - Leitura e parsing de arquivos CSV
   - Operações: `map`, `filter`, `batch`, `prefetch`, `shuffle`
   - Otimização de performance com prefetching e paralelização
   - Cache e repetição de datasets

3. **3_keras_sequential_api_vertex.ipynb**
   - Construção de redes neurais profundas com Keras Sequential API
   - Definição de camadas (Dense, Dropout, BatchNormalization)
   - Compilação de modelos (optimizers, loss functions, metrics)
   - Treinamento com callbacks (TensorBoard, ModelCheckpoint, EarlyStopping)
   - Deploy de modelos no Vertex AI para predições online

4. **4_keras_functional_api.ipynb**
   - Keras Functional API para arquiteturas mais complexas
   - Criação de grafos de computação não-sequenciais
   - Multiple inputs e multiple outputs
   - Compartilhamento de camadas
   - Modelos com skip connections

5. **tensors-variables.ipynb**
   - Diferenças entre tensores e variáveis
   - Imutabilidade vs mutabilidade
   - Uso de variáveis para pesos treináveis
   - Operações in-place

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Manipular tensores e realizar operações matemáticas complexas no TensorFlow
- Criar pipelines de dados eficientes e escaláveis com `tf.data`
- Construir, compilar e treinar redes neurais usando APIs Sequential e Functional
- Implementar custom training loops com `tf.GradientTape`
- Monitorar treinamento com TensorBoard
- Exportar modelos no formato SavedModel
- Fazer deploy de modelos no Vertex AI e criar endpoints de predição

### Tecnologias

- TensorFlow 2.x
- Keras
- tf.data API
- TensorBoard
- Vertex AI Predictions
- BigQuery (para dados)

### Dataset Principal

NYC Taxi Fare Prediction (usado em vários exemplos)

---

## Módulo 2: Launching into ML

**Caminho**: `notebooks/launching_into_ml/`

**Estrutura**: 3 notebooks principais + 5 notebooks suplementares (labs e soluções)

### Conteúdo

Este módulo ensina as práticas fundamentais para iniciar qualquer projeto de Machine Learning: exploração de dados, criação de baselines, e estabelecimento de processos reproduzíveis.

#### Notebooks Principais

1. **1_explore_data.ipynb**
   - Acesso a datasets públicos no BigQuery
   - Análise exploratória de dados (EDA)
   - Visualização com Seaborn e Matplotlib
   - Estatísticas descritivas
   - Identificação de outliers e padrões
   - Queries SQL otimizadas para big data

2. **2_first_model.ipynb**
   - Estabelecimento de baselines (modelo simples, média, mediana)
   - Primeira implementação de modelo ML
   - Métricas de avaliação (RMSE, MAE, R²)
   - Comparação com baseline
   - Debugging de problemas comuns
   - Feature engineering inicial

3. **3_repeatable_splitting.ipynb**
   - Importância da reprodutibilidade em ML
   - Estratégias de splitting (train/validation/test)
   - Uso de `FARM_FINGERPRINT` para splits determinísticos
   - Evitar data leakage
   - Splits estratificados e temporais
   - Validação cruzada

#### Notebooks Suplementares

4. **decision_trees_and_random_Forests_in_Python.ipynb**
   - Algoritmos de árvore de decisão
   - Random Forests
   - Feature importance
   - Hyperparameter tuning para árvores

5. **improve_data_quality.ipynb**
   - Detecção de missing values
   - Estratégias de imputação
   - Detecção e tratamento de outliers
   - Validação de dados

6. **intro_linear_regression.ipynb**
   - Fundamentos de regressão linear
   - Least squares
   - Interpretação de coeficientes
   - Diagnósticos de regressão

7. **intro_logistic_regression.ipynb**
   - Regressão logística para classificação
   - Função sigmoid
   - Interpretação de probabilidades
   - Métricas de classificação

8. **python.BQ_explore_data.ipynb**
   - Integração Python-BigQuery
   - Query de grandes volumes de dados
   - Otimização de custos no BigQuery

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Executar análise exploratória de dados em datasets massivos usando BigQuery
- Criar visualizações efetivas para entender padrões nos dados
- Estabelecer baselines significativos para comparação
- Implementar estratégias de splitting reproduzíveis
- Identificar e corrigir problemas de qualidade de dados
- Calcular e interpretar métricas de avaliação apropriadas
- Prevenir data leakage e overfitting
- Entender o tradeoff bias-variance

### Tecnologias

- BigQuery
- BigQuery ML
- Pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn

### Dataset Principal

**NYC Taxi Fare Prediction**
- 1+ bilhão de registros no BigQuery
- Tabela pública: `nyc-tlc.yellow.trips`
- Problema: Prever a tarifa de táxi baseado em características da viagem
- Features: pickup/dropoff location, datetime, passenger count, etc.

---

## Módulo 3: Feature Engineering

**Caminho**: `notebooks/feature_engineering/`

**Estrutura**: 5 notebooks de labs + 5 notebooks de soluções

### Conteúdo

Este módulo cobre técnicas avançadas de feature engineering, desde abordagens básicas até pipelines de produção escaláveis usando TensorFlow Transform.

#### Notebooks

1. **1_bqml_basic_feat_eng.ipynb**
   - Feature engineering dentro do BigQuery
   - Transformações SQL para features
   - Normalização e scaling em SQL
   - One-hot encoding com SQL
   - Criação de features derivadas
   - ML.FEATURE_INFO para análise

2. **2_bqml_adv_feat_eng.ipynb**
   - Feature crosses em BigQuery ML
   - Bucketization avançada
   - ML.BUCKETIZE para discretização
   - Embeddings em BigQuery ML
   - Tratamento de features categóricas de alta cardinalidade
   - Feature interaction em escala

3. **3_keras_basic_feat_eng.ipynb**
   - Keras preprocessing layers
   - Normalização com `Normalization` layer
   - Discretização com `Discretization` layer
   - String lookup com `StringLookup` e `IntegerLookup`
   - Hashing de categorias
   - Integração de preprocessing no modelo

4. **4_keras_adv_feat_eng.ipynb**
   - Feature crosses com `HashedCrossing` layer
   - Embeddings com `Embedding` layer
   - Dimensionamento apropriado de embeddings
   - Pré-processamento de texto
   - Feature engineering para diferentes tipos de dados
   - Adaptação de camadas de preprocessing

5. **5_tftransform_taxifare.ipynb**
   - TensorFlow Transform (TFT) para produção
   - Criação de `preprocessing_fn`
   - Apache Beam para processamento distribuído
   - Análise de estatísticas de dados
   - Schema inference e validation
   - Consistência entre treinamento e serving
   - Deploy de pipelines de transformação no Dataflow

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Implementar feature engineering escalável no BigQuery
- Criar feature crosses para capturar interações
- Usar embeddings para features categóricas
- Construir preprocessing layers no Keras
- Desenvolver pipelines de transformação com TensorFlow Transform
- Garantir consistência entre training e serving
- Processar grandes volumes de dados com Apache Beam
- Fazer deploy de pipelines no Google Cloud Dataflow
- Evitar training-serving skew

### Conceitos-Chave

**Feature Crosses**: Combinação de duas ou mais features para capturar interações não-lineares
- Exemplo: `[latitude_bucket X longitude_bucket]` captura localização geográfica

**Embeddings**: Representações densas de features categóricas em espaço contínuo
- Reduz dimensionalidade
- Captura similaridade semântica
- Tamanho típico: `cardinalidade^0.25`

**TensorFlow Transform**:
- Preprocessamento consistente
- Estatísticas calculadas uma vez no training
- Reutilizadas no serving
- Elimina training-serving skew

### Tecnologias

- BigQuery ML
- TensorFlow Keras preprocessing layers
- TensorFlow Transform (TFT)
- Apache Beam
- Google Cloud Dataflow
- tf.data API

### Datasets

- NYC Taxi (continuação)
- Exemplos com dados tabulares diversos

---

## Módulo 4: Building Production ML Systems

**Caminho**: `notebooks/building_production_ml_systems/`

**Estrutura**: 5 notebooks de labs + 5 notebooks de soluções

### Conteúdo

Este módulo ensina como escalar sistemas de ML para produção usando Vertex AI, incluindo treinamento distribuído, hyperparameter tuning, e streaming de dados.

#### Notebooks

1. **0_export_data_from_bq_to_gcs.ipynb**
   - Exportação eficiente de dados do BigQuery para GCS
   - Formatos de arquivo (CSV, Parquet, TFRecord, Avro)
   - Particionamento de dados
   - Otimização de custos de storage
   - Validação de exportação

2. **1_training_at_scale_vertex.ipynb**
   - Estruturação de código de training como Python package
   - Criação de `setup.py` e estrutura de módulos
   - Submissão de training jobs para Vertex AI
   - Configuração de máquinas (CPUs, GPUs, TPUs)
   - Treinamento distribuído
   - Monitoramento de jobs
   - Logs e debugging em cloud

3. **2_hyperparameter_tuning_vertex.ipynb**
   - Hyperparameter tuning no Vertex AI
   - Estratégias de busca (Grid, Random, Bayesian)
   - Definição de espaço de busca
   - Uso de `cloudml-hypertune` para reportar métricas
   - Análise de resultados de tuning
   - Seleção de melhores configurações
   - Parallel trial execution

4. **4a_streaming_data_training_vertex.ipynb**
   - Pipelines de dados em streaming com Pub/Sub
   - Processamento de streams com Dataflow
   - Treinamento incremental
   - Windowing e aggregation
   - Online learning patterns

5. **4b_streaming_data_inference_vertex.ipynb**
   - Inferência em tempo real
   - Batch vs online prediction
   - Latência e throughput
   - Auto-scaling de endpoints
   - Monitoring de predições
   - A/B testing de modelos

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Estruturar código de ML como Python packages profissionais
- Submeter training jobs para Vertex AI Training Service
- Configurar e executar hyperparameter tuning em escala
- Implementar pipelines de streaming data
- Fazer deploy de modelos para serving
- Configurar auto-scaling e load balancing
- Monitorar performance de modelos em produção
- Implementar estratégias de A/B testing
- Gerenciar custos de cloud computing

### Arquitetura de Production ML System

```
[BigQuery/GCS] → [Vertex AI Training] → [Model Registry] → [Vertex AI Endpoints] → [Applications]
       ↓                    ↓                                         ↓
   [Dataflow]      [HyperTune Service]                       [Monitoring]
```

### Tecnologias

- Vertex AI Training
- Vertex AI Predictions
- Google Cloud Storage
- Cloud Pub/Sub
- Dataflow (Apache Beam)
- Docker
- cloudml-hypertune
- TensorBoard profiling

### Conceitos de Production ML

- **Training-Serving Skew**: Diferenças entre dados de training e serving
- **Model Versioning**: Gerenciamento de múltiplas versões de modelos
- **Canary Deployments**: Deploy gradual de novos modelos
- **Shadow Mode**: Teste de modelos sem impacto em produção
- **Blue-Green Deployment**: Switch instantâneo entre versões

---

## Módulo 5: Docker and Kubernetes

**Caminho**: `notebooks/docker_and_kubernetes/`

**Estrutura**: 3 notebooks de labs + 3 notebooks de soluções

### Conteúdo

Este módulo cobre containerização e orquestração, habilidades essenciais para deploy de modelos ML em produção.

#### Notebooks

1. **1_intro_docker.ipynb**
   - Fundamentos de containers Docker
   - Escrita de Dockerfiles eficientes
   - Multi-stage builds para otimização
   - Docker build, run, exec, logs
   - Networking e volumes
   - Push para Artifact Registry
   - Best practices de segurança

2. **2_intro_k8s.ipynb**
   - Arquitetura Kubernetes (pods, nodes, clusters)
   - Deployments e ReplicaSets
   - Services (ClusterIP, NodePort, LoadBalancer)
   - ConfigMaps e Secrets
   - kubectl comandos essenciais
   - YAML manifests
   - Namespaces e resource quotas

3. **3_k8s_hello_node.ipynb**
   - Deploy de aplicação no GKE
   - Scaling horizontal e vertical
   - Rolling updates e rollbacks
   - Health checks (liveness, readiness)
   - Load balancing
   - Monitoring com Cloud Monitoring
   - Logs com Cloud Logging

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Criar containers Docker para aplicações ML
- Escrever Dockerfiles otimizados
- Fazer build e push de imagens para registries
- Entender arquitetura Kubernetes
- Fazer deploy de aplicações no GKE
- Configurar scaling automático
- Gerenciar updates e rollbacks
- Implementar health checks
- Configurar networking e service discovery
- Debugar containers e pods

### Dockerfile para ML - Exemplo

```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY model/ ./model/
COPY app.py .
EXPOSE 8080
CMD ["python", "app.py"]
```

### Kubernetes para ML - Use Cases

- **Model Serving**: Deploy de modelos como microservices
- **Batch Prediction**: Jobs Kubernetes para inferência em lote
- **Training Jobs**: Treinamento distribuído com Kubernetes
- **Feature Stores**: Sistemas de serving de features
- **MLOps Pipelines**: Kubeflow e outras ferramentas

### Tecnologias

- Docker
- Kubernetes
- Google Kubernetes Engine (GKE)
- Artifact Registry
- kubectl
- YAML

---

## Módulo 6: End-to-End Structured Data

**Caminho**: `notebooks/end-to-end-structured/`

**Estrutura**: 11 notebooks de labs + 11 notebooks de soluções

### Conteúdo

Este módulo demonstra um fluxo de trabalho completo de ML para dados estruturados, comparando múltiplas abordagens (AutoML, BigQuery ML, Keras) e arquiteturas (Linear, DNN, Wide & Deep).

#### Notebooks

1. **1a_explore_data_babyweight.ipynb**
   - Análise exploratória do dataset de peso de bebês
   - Distribuições de features
   - Correlações
   - Missing values
   - Outlier detection

2. **1b_prepare_data_babyweight.ipynb**
   - Limpeza de dados
   - Feature engineering específico do domínio
   - Criação de features derivadas
   - Handling de missing data
   - Data validation

3. **2_automl_tables_babyweight_vertex.ipynb**
   - Uso de Vertex AI AutoML Tables
   - Upload de dataset
   - Configuração de AutoML training
   - Model explanation (feature importance)
   - Deploy automático
   - Comparação com modelos manuais

4. **3a_bqml_baseline_babyweight.ipynb**
   - Modelo linear baseline com BigQuery ML
   - `CREATE MODEL` syntax
   - `ML.EVALUATE` e `ML.PREDICT`
   - Feature preprocessing em SQL
   - Simplicidade e velocidade do BQML

5. **3b_bqml_linear_transform_babyweight.ipynb**
   - Transformações avançadas no BigQuery ML
   - `TRANSFORM` clause
   - Feature crosses em BQML
   - Polynomial features

6. **3c_bqml_dnn_babyweight.ipynb**
   - Deep Neural Networks em BigQuery ML
   - Configuração de arquitetura DNN
   - Hyperparameters no BQML
   - Comparação Linear vs DNN

7. **4a_sample_babyweight.ipynb**
   - Sampling strategies
   - Stratified sampling
   - Balanceamento de datasets
   - Redução de dados para prototipagem

8. **4b_keras_dnn_babyweight.ipynb**
   - DNN customizado com Keras
   - Arquitetura de rede profunda
   - Regularization (Dropout, L1/L2)
   - Batch normalization
   - Custom metrics

9. **4c_keras_wide_and_deep_babyweight.ipynb**
   - Implementação da arquitetura Wide & Deep
   - Wide component: memorização de features específicas
   - Deep component: generalização
   - Combinação de componentes
   - Use cases para Wide & Deep

10. **5a_train_keras_vertex_babyweight.ipynb**
    - Treinamento do modelo Keras no Vertex AI
    - Custom training job
    - Hyperparameter tuning
    - Model registry integration

11. **5b_deploy_keras_vertex_babyweight.ipynb**
    - Deploy para Vertex AI Endpoints
    - Online prediction
    - Batch prediction
    - Monitoring setup
    - Performance testing

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Executar um projeto de ML do início ao fim
- Comparar diferentes ferramentas e abordagens
- Escolher a ferramenta apropriada para cada caso
- Implementar arquiteturas avançadas (Wide & Deep)
- Usar AutoML efetivamente
- Balancear simplicidade (BQML) vs flexibilidade (Keras)
- Fazer deploy e servir modelos
- Avaliar tradeoffs de diferentes approaches

### Comparação de Abordagens

| Abordagem | Tempo de Dev | Flexibilidade | Performance | Escalabilidade |
|-----------|--------------|---------------|-------------|----------------|
| AutoML Tables | Baixo | Baixa | Alta | Alta |
| BigQuery ML | Baixo | Média | Média-Alta | Muito Alta |
| Keras Custom | Alto | Muito Alta | Dependente | Alta |

### Arquitetura Wide & Deep

```
Input Features
    ↓
    ├─────────────────┬─────────────────┐
    ↓                 ↓                 ↓
Wide Path      Deep Path (DNN)    Combined
(Linear)       Hidden Layers      Output Layer
    ↓                 ↓                 ↓
    └─────────────────┴─────────────────┘
                      ↓
                  Predictions
```

**Wide**: Memoriza feature combinations específicas
**Deep**: Generaliza patterns complexos

### Tecnologias

- Vertex AI AutoML Tables
- BigQuery ML
- TensorFlow/Keras
- Vertex AI Training & Predictions
- Wide & Deep Networks

### Dataset

**Natality Data (Baby Weight Prediction)**
- Dataset público do BigQuery
- Predição de peso de bebês ao nascer
- Features: idade da mãe, semanas de gestação, gravidez múltipla, etc.
- Problema de regressão

---

## Módulo 7: Image Models

**Caminho**: `notebooks/image_models/`

**Estrutura**: 17 notebooks de labs + 19 notebooks de soluções

### Conteúdo

Este é um dos módulos mais extensos, cobrindo desde CNNs básicas até modelos generativos state-of-the-art como Stable Diffusion.

#### Notebooks - Fundamentos

1. **1_mnist_linear.ipynb**
   - Classificação MNIST com modelo linear
   - Baseline performance
   - Limitações de modelos lineares para imagens
   - Flatten vs convolutional approaches

2. **2_mnist_models_vertex.ipynb**
   - CNNs do zero para MNIST
   - Camadas Conv2D, MaxPooling2D
   - Arquiteturas progressivamente mais complexas
   - Treinamento no Vertex AI
   - Comparação de arquiteturas

3. **3_tf_hub_transfer_learning.ipynb**
   - Transfer learning com TensorFlow Hub
   - Modelos pré-treinados (MobileNet, ResNet, Inception, EfficientNet)
   - Feature extraction vs fine-tuning
   - Quando usar cada approach
   - Custom classification heads

4. **4_tpu_training.ipynb**
   - Treinamento acelerado com TPUs
   - TPU strategy scope
   - Otimizações específicas de TPU
   - Comparação de performance GPU vs TPU
   - Best practices para TPU training

5. **5_fashion_mnist_class.ipynb**
   - Fashion MNIST classification
   - Arquiteturas mais profundas
   - Data augmentation
   - Regularização

#### Notebooks - Técnicas Avançadas

6. **tfrecords_tfdata.ipynb**
   - Formato TFRecord para eficiência
   - Serialização de imagens
   - Parsing de TFRecords
   - Otimização de data pipelines
   - Sharding e distribuição

7. **serving.ipynb**
   - Model serving patterns
   - TensorFlow Serving
   - Preprocessing para serving
   - Batching de requests
   - Performance optimization

#### Notebooks - Modelos Generativos

8. **autoencoder_anomaly_detection.ipynb**
   - Arquitetura de autoencoders
   - Encoder-decoder structure
   - Bottleneck representation
   - Anomaly detection usando reconstruction error
   - Applications em detecção de fraude e QA

9. **variational_autoencoder.ipynb**
   - VAEs e o reparameterization trick
   - KL divergence loss
   - Latent space interpolation
   - Geração de novas imagens
   - Posterior inference

10. **conditional_gan.ipynb**
    - GANs condicionais (cGAN)
    - Arquitetura Generator-Discriminator
    - Conditional generation
    - Training stability techniques
    - Generating specific classes

11. **deepconv_gan.ipynb**
    - Deep Convolutional GANs (DCGAN)
    - Convolutional generator
    - Strided convolutions vs pooling
    - Batch normalization
    - Training tricks (label smoothing, etc.)

12. **diffusion_model.ipynb**
    - Diffusion models fundamentals
    - Forward diffusion (adding noise)
    - Reverse diffusion (denoising)
    - Score matching
    - Comparison com GANs

13. **stable_diffusion_dreambooth.ipynb**
    - Fine-tuning Stable Diffusion
    - DreamBooth technique
    - Personalização de modelos
    - Training com poucas imagens
    - Text-to-image generation

#### Notebooks - Computer Vision Tasks

14. **classification_automl_vision.ipynb**
    - AutoML Vision para classificação
    - Upload de datasets
    - Automated architecture search
    - Deployment rápido
    - Edge deployment

15. **object_detection_automl_vertex.ipynb**
    - AutoML Object Detection
    - Bounding box annotation
    - COCO format
    - Multi-class detection
    - IoU metrics

16. **object_detection_od_api.ipynb**
    - TensorFlow Object Detection API
    - Pre-trained models (YOLO, SSD, Faster R-CNN)
    - Custom object detection
    - Transfer learning para detection
    - Non-maximum suppression

17. **unet_segmentation_vertex.ipynb**
    - Arquitetura U-Net para segmentação
    - Encoder-decoder com skip connections
    - Pixel-wise classification
    - Dice coefficient loss
    - Medical imaging applications

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Construir CNNs do zero e entender componentes
- Usar transfer learning efetivamente
- Treinar em TPUs para speedup significativo
- Implementar data augmentation
- Construir modelos generativos (VAE, GAN, Diffusion)
- Fine-tunar Stable Diffusion
- Realizar object detection e segmentação
- Usar AutoML Vision
- Otimizar data pipelines com TFRecords
- Servir modelos de imagem em produção

### Arquiteturas-Chave

**CNN Básica**:
```
Input → Conv2D → ReLU → MaxPool → Conv2D → ReLU → MaxPool → Flatten → Dense → Output
```

**U-Net**:
```
                Encoder Path
Input → Conv → Pool → Conv → Pool → Bottleneck
   ↓                                    ↓
   └─→ Skip Connection ─→ UpConv → Concat → Conv → Output
```

**GAN**:
```
Noise → Generator → Fake Images ─┐
                                 ↓
Real Images ──────→ Discriminator → Real/Fake Classification
                                 ↑
                        Backprop both networks
```

### Tecnologias

- TensorFlow/Keras
- TensorFlow Hub
- TPUs
- TFRecord format
- AutoML Vision
- TensorFlow Object Detection API
- Stable Diffusion
- DreamBooth
- OpenCV

### Datasets

- MNIST (handwritten digits)
- Fashion MNIST
- ImageNet (via TF Hub models)
- COCO (object detection)
- Custom datasets

---

## Módulo 8: Text Models

**Caminho**: `notebooks/text_models/`

**Estrutura**: 10 notebooks de labs + 11 notebooks de soluções

### Conteúdo

Este módulo cobre NLP desde o básico (Word2Vec) até transformers e BERT, incluindo classificação, geração, e question answering.

#### Notebooks

1. **load_text.ipynb**
   - Loading text data de várias fontes
   - Text preprocessing pipeline
   - Tokenização básica
   - Remoção de stopwords
   - Stemming e lemmatization
   - Normalização de texto

2. **word2vec.ipynb**
   - Treinamento de Word2Vec do zero
   - Skip-gram vs CBOW
   - Negative sampling
   - Análise de embeddings
   - Similaridade semântica
   - Analogias (king - man + woman = queen)
   - Visualização com t-SNE

3. **keras_for_text_classification.ipynb**
   - Classificação de texto com RNNs
   - Embedding layers
   - LSTM e GRU cells
   - Bidirectional RNNs
   - Sentiment analysis (IMDB dataset)
   - Padding e truncation

4. **keras_for_text_classification_tokenizer.ipynb**
   - Tokenização customizada
   - TextVectorization layer
   - Vocabulary building
   - Out-of-vocabulary handling
   - Character-level vs word-level

5. **reusable_embeddings_vertex.ipynb**
   - Embeddings pré-treinados (GloVe, Word2Vec)
   - Transfer learning para texto
   - Freezing vs fine-tuning embeddings
   - Custom embedding layers
   - Embedding dim considerations

6. **classify_text_with_bert.ipynb**
   - Fine-tuning BERT
   - Tokenização com BERT tokenizer
   - [CLS] e [SEP] tokens
   - Attention masks
   - Learning rate scheduling
   - Task-specific heads
   - Performance vs classical approaches

7. **rnn_encoder_decoder.ipynb**
   - Arquitetura sequence-to-sequence
   - Encoder-decoder com attention
   - Teacher forcing
   - Inference com beam search
   - Neural machine translation example

8. **text_generation.ipynb**
   - Geração de texto com RNNs
   - Character-level generation
   - Temperature sampling
   - Nucleus (top-p) sampling
   - Generating coherent text
   - Applications (autocomplete, creative writing)

9. **text_generation_using_transformers.ipynb**
   - Transformer architecture
   - Self-attention mechanism
   - Multi-head attention
   - Positional encoding
   - GPT-style generation
   - Comparison com RNNs

10. **automl_for_text_classification_vertex.ipynb**
    - AutoML Natural Language
    - Automated text classification
    - Entity extraction
    - Sentiment analysis
    - Deploy rápido

11. **question_answering_rnn.ipynb** (solutions only)
    - QA com RNNs
    - Context-question pairs
    - Span prediction
    - Attention over context

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Preprocessar e tokenizar texto efetivamente
- Treinar word embeddings do zero
- Construir classificadores de texto com RNNs e CNNs
- Fine-tunar BERT para tarefas específicas
- Implementar sequence-to-sequence models
- Gerar texto com RNNs e Transformers
- Entender e implementar attention mechanisms
- Usar AutoML para NLP
- Deploy de modelos NLP

### Evolução das Arquiteturas NLP

**2013-2017: RNNs/LSTMs**
- Sequencial processing
- Problemas com longas sequências
- Vanishing gradients

**2017+: Transformers**
- Parallel processing
- Self-attention
- Melhor em long-range dependencies
- Base para BERT, GPT, etc.

### Atenção Mechanism

```
Query: "O que você quer saber?"
Key: "Sobre o que você tem informação?"
Value: "A informação em si"

Attention(Q,K,V) = softmax(QK^T / √d_k) V
```

### Tecnologias

- TensorFlow/Keras
- TensorFlow Text
- TensorFlow Hub
- BERT
- Transformers
- Word2Vec/GloVe
- AutoML Natural Language
- Vertex AI

### Datasets

- IMDB Movie Reviews (sentiment analysis)
- AG News
- Custom text data

---

## Módulo 9: Time Series Prediction

**Caminho**: `notebooks/time_series_prediction/`

**Estrutura**: 4 notebooks (2 opcionais + 2 principais)

### Conteúdo

Este módulo ensina técnicas específicas para dados temporais, desde métodos estatísticos (ARIMA) até deep learning (LSTMs).

#### Notebooks

1. **1_optional_data_exploration.ipynb**
   - Análise exploratória de séries temporais
   - Decomposição (trend, seasonality, residuals)
   - Stationarity testing (ADF test)
   - ACF e PACF plots
   - Identificação de padrões

2. **2_optional_feature_engineering.ipynb**
   - Lag features
   - Rolling windows (mean, std, min, max)
   - Exponential moving averages
   - Date/time features (day of week, month, holidays)
   - Cyclic encoding (sin/cos for time)
   - Differencing para stationarity

3. **3_modeling_bqml.ipynb**
   - Time series no BigQuery ML
   - ARIMA models
   - ARIMA_PLUS (auto ARIMA)
   - Seasonal decomposition
   - Holiday effects
   - ML.FORECAST function
   - Anomaly detection

4. **4_modeling_keras.ipynb**
   - LSTMs para forecasting
   - Window generator para sequences
   - Multi-step forecasting
   - Multi-variate time series
   - Encoder-decoder para forecasting
   - Attention para time series

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Analisar e visualizar time series data
- Testar stationarity e aplicar transformações
- Criar features temporais significativas
- Implementar ARIMA models
- Construir LSTMs para forecasting
- Fazer previsões multi-step
- Trabalhar com séries multivariadas
- Detectar anomalias em séries temporais
- Escolher entre métodos estatísticos e deep learning

### Quando Usar Cada Approach

**ARIMA / BigQuery ML**:
- Séries univariadas
- Forte componente sazonal
- Interpretabilidade importante
- Dados limitados
- Necessidade de velocidade

**LSTMs / Deep Learning**:
- Múltiplas séries temporais
- Muitas features exógenas
- Padrões complexos não-lineares
- Grande volume de dados
- Necessidade de capturar long-term dependencies

### Window Generator Pattern

```python
# Para LSTM: transformar [batch, time, features] corretamente
window_size = 24  # olhar 24 horas passadas
def make_window(data):
    X = data[:-1]  # input window
    y = data[-1]   # prediction target
    return X, y
```

### Tecnologias

- BigQuery ML
- TensorFlow/Keras
- Pandas time series
- statsmodels (ARIMA)
- LSTMs

### Exemplos de Aplicações

- Previsão de demanda
- Previsão de preços de ações
- Previsão de consumo de energia
- Detecção de anomalias
- Manutenção preditiva

---

## Módulo 10: Recommendation Systems

**Caminho**: `notebooks/recommendation_systems/`

**Estrutura**: 4 notebooks de labs + 4 notebooks de soluções

### Conteúdo

Este módulo cobre as principais abordagens de sistemas de recomendação, desde métodos baseados em conteúdo até collaborative filtering e hybrid systems.

#### Notebooks

1. **1_content_based_by_hand.ipynb**
   - Content-based filtering do zero
   - Feature extraction de items
   - Similarity metrics (cosine, euclidean)
   - User profiles
   - Recommendation ranking
   - Cold start para novos users

2. **2_als_bqml.ipynb**
   - Collaborative filtering com BigQuery ML
   - Matrix Factorization
   - Alternating Least Squares (ALS)
   - ML.RECOMMEND function
   - Implicit feedback
   - Avaliação de recomendações

3. **3_als_bqml_hybrid.ipynb**
   - Hybrid recommendation systems
   - Combinando content-based + collaborative
   - Weighted hybrid approaches
   - Feature augmentation
   - Cascade e switching methods
   - Addressing cold start

4. **tfrs_basic_retrieval.ipynb**
   - TensorFlow Recommenders (TFRS)
   - Two-tower model
   - Query tower (user)
   - Candidate tower (item)
   - Dot product similarity
   - Approximate nearest neighbors
   - Scalable retrieval

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Implementar content-based recommendation
- Construir collaborative filtering com matrix factorization
- Usar BigQuery ML para recomendações em escala
- Criar hybrid recommendation systems
- Usar TensorFlow Recommenders
- Implementar two-tower retrieval models
- Avaliar sistemas de recomendação (precision@k, recall@k, NDCG)
- Lidar com cold start problem
- Fazer retrieval eficiente com approximate nearest neighbors

### Tipos de Recommendation Systems

**1. Content-Based**
```
User likes Item A → Find Items similar to A → Recommend
```
- Pros: Não precisa de outros usuários, explainability
- Cons: Limited diversity, precisa de boas features

**2. Collaborative Filtering**
```
User similar to other Users → Recommend what they liked
```
- Pros: Descobre novos patterns, sem need de item features
- Cons: Cold start, sparsity

**3. Hybrid**
```
Combine content-based + collaborative
```
- Pros: Best of both worlds
- Cons: Mais complexo

### Matrix Factorization

```
R (users x items) ≈ U (users x k) × V (k x items)

Onde k << min(users, items)

User_i embedding × Item_j embedding ≈ Rating_ij
```

### Two-Tower Architecture

```
User Features → User Tower (DNN) → User Embedding
                                         ↓
                                    Dot Product → Score
                                         ↓
Item Features → Item Tower (DNN) → Item Embedding
```

### Tecnologias

- BigQuery ML
- TensorFlow Recommenders (TFRS)
- Matrix Factorization
- ALS algorithm
- Approximate Nearest Neighbors

### Dataset

**MovieLens 20M**
- 20 milhões de ratings
- 138,000 users
- 27,000 movies
- Benchmark standard para recommender systems

### Métricas de Avaliação

- **Precision@K**: Dos top K recomendados, quantos são relevantes?
- **Recall@K**: Dos itens relevantes, quantos estão nos top K?
- **NDCG**: Normalized Discounted Cumulative Gain
- **MAP**: Mean Average Precision
- **Coverage**: Porcentagem de items que são recomendados
- **Diversity**: Variedade nas recomendações

---

## Módulo 11: Kubeflow Pipelines

**Caminho**: `notebooks/kubeflow_pipelines/`

**Estrutura**: Subdiretórios walkthrough/, pipelines/, cicd/

### Conteúdo

Este módulo ensina orquestração de ML workflows usando Kubeflow Pipelines no Vertex AI.

#### Notebooks

1. **kfp_walkthrough_vertex.ipynb** (walkthrough/)
   - Introdução ao KFP
   - Conceitos básicos: pipeline, component, step
   - KFP DSL (Domain Specific Language)
   - Pipeline decorators
   - Compilação de pipelines
   - Execução no Vertex AI

2. **kfp_pipeline_vertex_lightweight.ipynb** (pipelines/)
   - Lightweight Python components
   - Function-based components com @component
   - Input/Output typing
   - Component I/O artifacts
   - Pipeline parameters
   - Conditional execution

3. **kfp_pipeline_vertex_prebuilt.ipynb** (pipelines/)
   - Google Cloud Pipeline Components
   - Pre-built components para Vertex AI:
     - CustomTrainingJobOp
     - ModelDeployOp
     - ModelUploadOp
     - EndpointCreateOp
   - Orchestration de training + deployment
   - Reutilização de components

4. **kfp_pipeline_vertex_automl_online_predictions.ipynb** (pipelines/)
   - Pipeline completo com AutoML
   - Dataset import
   - AutoML training
   - Model evaluation
   - Deploy para online prediction
   - Testing de endpoints

5. **kfp_pipeline_vertex_automl_batch_predictions.ipynb** (pipelines/)
   - Batch prediction pipelines
   - Large-scale inference
   - Output to BigQuery/GCS
   - Scheduled pipelines

6. **kfp_cicd_vertex.ipynb** (cicd/)
   - CI/CD para ML pipelines
   - Cloud Build integration
   - Automated testing de pipelines
   - Version control de pipelines
   - Triggered execution

7. **Challenge Labs 1-3** (pipelines/)
   - Hands-on challenges
   - Build complete pipelines
   - Debug issues
   - Optimization

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Estruturar ML workflows como pipelines
- Criar lightweight Python components
- Usar pre-built Vertex AI components
- Orquestrar treinamento, tuning, e deployment
- Implementar conditional logic em pipelines
- Configurar CI/CD para ML
- Versionar e gerenciar pipelines
- Debugar pipeline failures
- Monitorar execuções de pipeline
- Agendar pipelines recorrentes

### Anatomia de um KFP Component

```python
from kfp.v2.dsl import component, Input, Output, Dataset, Model

@component(
    base_image="python:3.9",
    packages_to_install=["pandas", "sklearn"]
)
def train_model(
    input_data: Input[Dataset],
    model: Output[Model],
    n_estimators: int = 100
):
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier

    # Training logic
    ...
```

### Pipeline Completo - Exemplo

```python
from kfp.v2 import dsl

@dsl.pipeline(name="ml-pipeline")
def ml_pipeline(project_id: str, region: str):
    # 1. Data prep
    data_op = prepare_data()

    # 2. Training
    train_op = train_model(
        data=data_op.outputs["dataset"]
    )

    # 3. Evaluation
    eval_op = evaluate_model(
        model=train_op.outputs["model"]
    )

    # 4. Conditional deploy
    with dsl.Condition(
        eval_op.outputs["accuracy"] > 0.8
    ):
        deploy_model(
            model=train_op.outputs["model"]
        )
```

### Tecnologias

- Kubeflow Pipelines v2
- Vertex AI Pipelines
- Docker
- YAML
- Cloud Build
- Artifact Registry

### Benefícios de Pipelines

- **Reprodutibilidade**: Mesmos inputs → mesmos outputs
- **Modularidade**: Components reutilizáveis
- **Escalabilidade**: Execução distribuída
- **Monitoring**: Tracking de cada step
- **Versionamento**: Git para código + registro de execuções
- **Collaboration**: Sharing de components

---

## Módulo 12: TFX Pipelines

**Caminho**: `notebooks/tfx_pipelines/`

**Estrutura**: Subdiretórios walkthrough/, pipeline/, cicd/, guided_projects/

### Conteúdo

TFX (TensorFlow Extended) é o framework de produção do Google para ML pipelines end-to-end, incluindo data validation, transform, training, analysis, e deployment.

#### Notebooks

1. **tfx_walkthrough_vertex.ipynb** (walkthrough/)
   - Overview de TFX architecture
   - TFX components:
     - ExampleGen (data ingestion)
     - StatisticsGen (data statistics)
     - SchemaGen (schema inference)
     - ExampleValidator (data validation)
     - Transform (feature engineering)
     - Trainer (model training)
     - Tuner (hyperparameter tuning)
     - Evaluator (model evaluation)
     - Pusher (model deployment)
   - Interactive Context para desenvolvimento

2. **tfx_pipeline_vertex.ipynb** (pipeline/)
   - Pipeline TFX completo
   - Configuração de cada component
   - ML Metadata tracking
   - Artifact lineage
   - Pipeline orchestration no Vertex AI

3. **tfx_cicd_vertex.ipynb** (cicd/)
   - CI/CD para TFX pipelines
   - Testing de components
   - Automated pipeline deployment
   - Version control strategies

4. **tfx_guided_project_vertex.ipynb** (guided_projects/)
   - Projeto guiado completo
   - Best practices
   - Production considerations

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Entender a arquitetura TFX
- Usar TFX components para cada estágio do ML lifecycle
- Implementar data validation com TFDV
- Criar transforms com TensorFlow Transform
- Treinar modelos integrados ao TFX
- Avaliar modelos com TFMA
- Deploy com model validation
- Gerenciar ML Metadata
- Construir pipelines de produção robustos
- Debugar TFX pipelines

### TFX Components Detalhados

**1. ExampleGen**
```python
example_gen = CsvExampleGen(input_base=data_root)
```
- Ingere dados de várias fontes
- Splits em train/eval
- Outputs em TFRecord format

**2. StatisticsGen + SchemaGen**
```python
statistics_gen = StatisticsGen(
    examples=example_gen.outputs['examples']
)
schema_gen = SchemaGen(
    statistics=statistics_gen.outputs['statistics']
)
```
- Gera estatísticas descritivas
- Infere schema automaticamente
- Base para validation

**3. ExampleValidator**
```python
example_validator = ExampleValidator(
    statistics=statistics_gen.outputs['statistics'],
    schema=schema_gen.outputs['schema']
)
```
- Detecta anomalias (missing values, out-of-range, etc.)
- Training-serving skew detection
- Data drift detection

**4. Transform**
```python
transform = Transform(
    examples=example_gen.outputs['examples'],
    schema=schema_gen.outputs['schema'],
    module_file=preprocessing_fn_file
)
```
- Feature engineering em escala
- Consistência training/serving
- Salva transform graph

**5. Trainer**
```python
trainer = Trainer(
    module_file=trainer_module_file,
    examples=transform.outputs['transformed_examples'],
    transform_graph=transform.outputs['transform_graph'],
    schema=schema_gen.outputs['schema'],
    train_args=...,
    eval_args=...
)
```
- Treina o modelo
- Integra com transform
- Outputs SavedModel

**6. Evaluator**
```python
evaluator = Evaluator(
    examples=example_gen.outputs['examples'],
    model=trainer.outputs['model'],
    baseline_model=model_resolver.outputs['model']
)
```
- Avalia métricas
- Compara com baseline
- Model blessing (aprovação)

**7. Pusher**
```python
pusher = Pusher(
    model=trainer.outputs['model'],
    model_blessing=evaluator.outputs['blessing'],
    push_destination=...
)
```
- Deploy para produção
- Conditional em blessing
- Versioning automático

### TFX no Vertex AI

```python
from tfx.orchestration.kubeflow.v2 import kubeflow_v2_dag_runner

runner = kubeflow_v2_dag_runner.KubeflowV2DagRunner(
    config=kubeflow_v2_dag_runner.KubeflowV2DagRunnerConfig(),
    output_filename='pipeline.json'
)

runner.run(pipeline)
```

### Tecnologias

- TensorFlow Extended (TFX)
- TensorFlow Data Validation (TFDV)
- TensorFlow Transform (TFT)
- TensorFlow Model Analysis (TFMA)
- ML Metadata (MLMD)
- Apache Beam
- Vertex AI Pipelines

### Comparação: KFP vs TFX

| Aspecto | KFP | TFX |
|---------|-----|-----|
| Flexibilidade | Alta | Média |
| TensorFlow Integration | Manual | Nativa |
| Data Validation | Manual | Automática (TFDV) |
| Transform | Custom | TFT built-in |
| Model Analysis | Custom | TFMA built-in |
| Learning Curve | Média | Alta |
| Best For | Qualquer framework | TensorFlow projects |

---

## Módulo 13: Model Monitoring

**Caminho**: `notebooks/model_monitoring/`

**Estrutura**: 1 notebook de solution

### Conteúdo

Monitoramento contínuo de modelos em produção para detectar degradação de performance.

#### Notebook

1. **model_monitoring_vertex.ipynb**
   - Setup de Vertex AI Model Monitoring
   - Training-serving skew detection
   - Prediction drift monitoring
   - Feature attribution drift
   - Alerting configuration
   - Monitoring dashboards
   - Remediation strategies

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Configurar monitoring para deployed models
- Detectar training-serving skew
- Monitorar data drift
- Monitorar prediction drift
- Configurar alerts
- Interpretar monitoring dashboards
- Definir thresholds apropriados
- Responder a model degradation

### Tipos de Drift

**1. Training-Serving Skew**
```
Dados de training ≠ Dados de serving
```
- Causas: Bugs em preprocessing, diferentes data sources
- Detecção: Comparação de distribuições

**2. Data Drift**
```
Dados de serving mudando ao longo do tempo
```
- Causas: Mudanças no mundo real, sazonalidade
- Detecção: Comparação com baseline

**3. Prediction Drift**
```
Distribuição de predições mudando
```
- Pode indicar data drift ou model issues
- Monitora outputs do modelo

**4. Concept Drift**
```
Relação entre features e target mudando
```
- Mais difícil de detectar sem ground truth
- Requer feedback loop

### Monitoring Configuration

```python
monitoring_job = aiplatform.ModelDeploymentMonitoringJob.create(
    display_name="monitoring-job",
    endpoint=endpoint,
    objective_configs=[
        aiplatform.ModelMonitoringObjectiveConfig(
            target_field="target",
            training_dataset=training_dataset,
            training_prediction_skew_detection_config={
                "skew_thresholds": {
                    "feature1": 0.3,
                    "feature2": 0.5
                }
            },
            prediction_drift_detection_config={
                "drift_thresholds": {
                    "feature1": 0.3,
                    "feature2": 0.5
                }
            }
        )
    ],
    alert_config=aiplatform.AlertConfig(
        user_emails=["admin@example.com"],
        notification_channels=["projects/.../notificationChannels/..."]
    ),
    sampling_strategy=...,
    schedule_config=...
)
```

### Métricas de Drift

- **Jensen-Shannon Divergence**: Medida de diferença entre distribuições
- **L-infinity Distance**: Máxima diferença entre distribuições
- **Chi-squared Test**: Teste estatístico para diferenças

### Tecnologias

- Vertex AI Model Monitoring
- Cloud Logging
- Cloud Monitoring
- Alert Policies

### Best Practices

1. **Establish Baseline**: Monitore training data distribution
2. **Set Appropriate Thresholds**: Balance entre false positives/negatives
3. **Monitor Key Features**: Não todas features são igualmente importantes
4. **Regular Review**: Dashboards semanalmente/mensalmente
5. **Automated Alerts**: Para drift significativo
6. **Feedback Loop**: Collect ground truth quando possível

---

## Módulo 14: Responsible AI

**Caminho**: `notebooks/responsible_ai/`

**Estrutura**: Subdiretórios explainable_ai/, fairness/, privacy/, safety/

### Conteúdo

Este módulo cobre práticas essenciais para AI responsável: explicabilidade, fairness, privacidade e segurança.

#### Explainable AI (5 notebooks)

1. **integrated_gradients.ipynb**
   - Integrated Gradients method
   - Feature attribution
   - Visualização de importância
   - Interpretação de decisões
   - Comparação com outras methods

2. **xai_image_saliency.ipynb**
   - Saliency maps para imagens
   - Gradient-based visualization
   - Identifying relevant pixels
   - CAM (Class Activation Maps)
   - Grad-CAM

3. **xai_image_vertex.ipynb**
   - Vertex AI Explainable AI
   - Integrated Gradients no Vertex
   - XRAI (eXplanation with Ranked Area Integrals)
   - Serving models com explanations
   - Visualization tools

4. **xai_text_with_lit.ipynb**
   - Language Interpretability Tool (LIT)
   - Interactive exploration de NLP models
   - Attention visualization
   - Counterfactual examples
   - Local explanations

#### Fairness (1 notebook)

5. **min_diff_keras.ipynb**
   - Bias detection em datasets
   - Fairness metrics (demographic parity, equal opportunity)
   - Min Diff technique para mitigação
   - Balancing fairness vs accuracy
   - Evaluation across groups

#### Privacy (1 notebook)

6. **privacy_dpsgd.ipynb**
   - Differential Privacy fundamentals
   - DP-SGD (Differentially Private SGD)
   - Privacy budget (epsilon, delta)
   - Privacy-utility tradeoff
   - TensorFlow Privacy library

#### Safety (1 notebook)

7. **gemini_safety_ratings.ipynb**
   - LLM safety considerations
   - Safety categories (hate speech, violence, etc.)
   - Safety ratings e thresholds
   - Content filtering
   - Gemini safety settings

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Gerar feature attributions com Integrated Gradients
- Criar saliency maps para visão
- Usar Vertex AI Explainable AI
- Explorar NLP models com LIT
- Detectar bias em models
- Implementar Min Diff para fairness
- Aplicar differential privacy
- Configurar safety filters para LLMs
- Balancear explicabilidade, fairness, privacy, accuracy

### Integrated Gradients - Conceito

```
Attribution(x, x') = (x - x') × ∫(α=0 to 1) ∂F(x' + α(x - x')) / ∂x dα

Onde:
- x: input atual
- x': baseline input (e.g., imagem preta)
- F: modelo
```

### Fairness Metrics

**Demographic Parity**
```
P(ŷ=1 | group=A) = P(ŷ=1 | group=B)
```

**Equal Opportunity**
```
P(ŷ=1 | y=1, group=A) = P(ŷ=1 | y=1, group=B)
```

**Equalized Odds**
```
Equal opportunity + Equal false positive rates
```

### Differential Privacy

**Definição**:
```
P[M(D) ∈ S] ≤ e^ε × P[M(D') ∈ S] + δ

Onde:
- D e D' diferem em um registro
- ε: privacy budget (menor = mais privado)
- δ: probabilidade de failure
```

**DP-SGD**: Adiciona noise calibrado aos gradients durante training

### Tecnologias

- Vertex AI Explainable AI
- Integrated Gradients
- Language Interpretability Tool (LIT)
- TensorFlow Privacy
- Gemini Safety Filters
- Min Diff (fairness)

### Responsible AI Principles

1. **Fairness**: Models não devem discriminar grupos
2. **Explainability**: Decisões devem ser compreensíveis
3. **Privacy**: Proteger dados sensíveis dos usuários
4. **Safety**: Prevenir harmful outputs
5. **Accountability**: Clear ownership e auditability
6. **Transparency**: Documentar capabilities e limitações

---

## Módulo 15: Uncertainty Aware Models

**Caminho**: `notebooks/uncertainty_aware_models/`

**Estrutura**: 2 notebooks de labs + 2 notebooks de soluções

### Conteúdo

Modelos que quantificam sua própria incerteza, essencial para decisões críticas.

#### Notebooks

1. **uncertainty_awareness_in_deep_learning.ipynb**
   - Tipos de incerteza (aleatoric vs epistemic)
   - Monte Carlo Dropout
   - Bayesian Neural Networks
   - Deep Ensembles
   - Calibration de probabilidades
   - Confidence intervals

2. **uncertainty_quantification_with_sngp_bert.ipynb**
   - Spectral-normalized Neural Gaussian Process (SNGP)
   - SNGP architecture
   - Aplicação ao BERT
   - Out-of-distribution detection
   - Uncertainty-aware predictions

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Diferenciar aleatoric e epistemic uncertainty
- Implementar MC Dropout para uncertainty estimation
- Construir Bayesian neural networks
- Usar deep ensembles
- Implementar SNGP
- Calibrar probabilidades
- Usar uncertainty para decision making
- Detectar out-of-distribution samples

### Tipos de Incerteza

**Aleatoric Uncertainty**
- Incerteza nos dados
- Irredutível (mesmo com mais dados)
- Exemplo: Imagem borrada

**Epistemic Uncertainty**
- Incerteza no modelo
- Redutível com mais dados
- Exemplo: Região do espaço com poucos exemplos

### Monte Carlo Dropout

```python
# Training: use dropout
model.fit(X, y, dropout=0.5)

# Inference: múltiplas forward passes com dropout
predictions = []
for _ in range(100):
    pred = model(X, training=True)  # dropout ativo
    predictions.append(pred)

mean = np.mean(predictions, axis=0)
std = np.std(predictions, axis=0)  # uncertainty!
```

### SNGP Architecture

```
Input → Spectral Normalization → DNN → Gaussian Process Layer → Output (mean + variance)
```

**Benefits**:
- Uncertainty estimation sem múltiplas forward passes
- Melhor out-of-distribution detection
- Computationalmente eficiente

### Calibration

**Problema**: P(ŷ=1) = 0.8 não significa 80% de confiança real

**Solution**: Calibration (e.g., Platt scaling, temperature scaling)

```python
# Temperature Scaling
logits = model(x)
calibrated_probs = softmax(logits / T)  # T > 1 makes model less confident
```

### Tecnologias

- TensorFlow Probability
- Monte Carlo methods
- Bayesian Neural Networks
- SNGP
- BERT

### Applications

- **Medical Diagnosis**: "High uncertainty → refer to human expert"
- **Autonomous Driving**: "Uncertain → slow down"
- **Financial**: "Uncertain → more conservative"
- **Active Learning**: "Query labels for high uncertainty samples"

---

## Módulo 16: Reinforcement Learning

**Caminho**: `notebooks/reinforcement_learning/`

**Estrutura**: 1 notebook de lab + 1 notebook de solution

### Conteúdo

Introdução ao aprendizado por reforço com focus em contextual bandits.

#### Notebook

1. **contextual_bandits_with_tf_agents.ipynb**
   - RL fundamentals (agent, environment, reward)
   - Multi-armed bandits
   - Contextual bandits
   - Exploration vs exploitation
   - Epsilon-greedy policy
   - Thompson Sampling
   - TF-Agents framework
   - Application: personalized recommendations

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Entender conceitos básicos de RL
- Formular problemas como bandits
- Implementar contextual bandit algorithms
- Usar TF-Agents library
- Balancear exploration vs exploitation
- Avaliar policies (regret analysis)
- Aplicar RL a recommendation systems

### RL Fundamentals

```
Agent → Action → Environment
  ↑                    ↓
  └─── Reward + State ─┘
```

**Goal**: Maximizar reward cumulativo

### Multi-Armed Bandits

**Problema**: K slot machines, cada com reward distribution desconhecida. Qual jogar?

**Contextual Bandits**: Decisão depende do context (features)

```
Context (user features) → Policy → Action (item) → Reward (click/no click)
```

### Exploration vs Exploitation

**Exploitation**: Escolher ação com maior expected reward (baseado em conhecimento atual)

**Exploration**: Tentar ações menos conhecidas para aprender mais

**Epsilon-Greedy**:
```
With probability ε: explore (random action)
With probability 1-ε: exploit (best known action)
```

**Thompson Sampling**: Bayesian approach, samples from posterior distributions

### TF-Agents

```python
from tf_agents.bandits.agents import lin_ucb_agent
from tf_agents.environments import tf_py_environment

# Environment
env = tf_py_environment.TFPyEnvironment(BanditEnvironment())

# Agent
agent = lin_ucb_agent.LinearUCBAgent(
    time_step_spec=env.time_step_spec(),
    action_spec=env.action_spec()
)

# Training loop
for _ in range(num_iterations):
    time_step = env.current_time_step()
    action_step = agent.policy.action(time_step)
    next_time_step = env.step(action_step.action)
    agent.train(experience)
```

### Tecnologias

- TF-Agents
- TensorFlow

### Applications

- Personalized recommendations
- Dynamic pricing
- Clinical trials
- Online advertising
- Content optimization

---

## Módulo 17: Multi-Modal

**Caminho**: `notebooks/multi_modal/`

**Estrutura**: 1 notebook de lab + 1 notebook de solution

### Conteúdo

Modelos que combinam múltiplas modalidades, especificamente visão e linguagem.

#### Notebook

1. **image_captioning.ipynb**
   - Image captioning task
   - CNN encoder para imagens (feature extraction)
   - RNN/Transformer decoder para texto
   - Attention mechanism
   - Cross-modal attention
   - Training strategies
   - Evaluation metrics (BLEU, CIDEr, METEOR)
   - Attention visualization

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Construir encoder-decoder architectures
- Combinar CNNs e RNNs/Transformers
- Implementar attention para visão
- Gerar natural language descriptions de imagens
- Avaliar image captioning models
- Visualizar attention weights
- Entender cross-modal learning

### Arquitetura Image Captioning

```
Image → CNN Encoder → Visual Features
                          ↓
                     Attention ←── Decoder Hidden State
                          ↓
          RNN/Transformer Decoder → Text Tokens
```

### Attention Mechanism

```python
# Attention over image features
attention_weights = softmax(
    score(decoder_hidden, encoder_outputs)
)
context_vector = sum(attention_weights * encoder_outputs)

# Use context para próximo token
next_token = decoder(context_vector, previous_token)
```

### Evaluation Metrics

**BLEU (Bilingual Evaluation Understudy)**
- N-gram overlap entre gerado e referência
- BLEU-1, BLEU-2, BLEU-4

**CIDEr (Consensus-based Image Description Evaluation)**
- TF-IDF weighted n-gram similarity
- Específico para image captioning

**METEOR**
- Considera synonyms e stemming
- Mais correlacionado com human judgment

### Tecnologias

- TensorFlow/Keras
- CNNs (ResNet, Inception, EfficientNet)
- RNNs (LSTM, GRU) ou Transformers
- Attention mechanisms

### Datasets

- MS COCO (Common Objects in Context)
- Flickr30k
- Conceptual Captions

### Extensions

- **Visual Question Answering (VQA)**: Image + Question → Answer
- **Image-Text Retrieval**: Find images for text or vice versa
- **Video Captioning**: Temporal modeling
- **Multi-modal Transformers**: CLIP, DALL-E, etc.

---

## Módulo 18: Vertex GenAI

**Caminho**: `notebooks/vertex_genai/`

**Estrutura**: 11 notebooks de labs + 14 notebooks de soluções

### Conteúdo

Módulo abrangente sobre IA Generativa, cobrindo prompt engineering, RAG, fine-tuning, e agents com Gemini.

#### Notebooks - Fundamentals

1. **gemini_prompt_engineering.ipynb**
   - Prompt design principles
   - Zero-shot vs few-shot prompting
   - Chain-of-thought prompting
   - System instructions
   - Temperature e outras configurações
   - Best practices

2. **gemini_for_multimodal_prompting.ipynb**
   - Text + image inputs
   - Multi-modal understanding
   - Image analysis com Gemini
   - Video understanding
   - Document understanding

3. **gemini_function_calling.ipynb**
   - Function calling setup
   - Defining tools
   - Function schemas
   - Tool use patterns
   - Multi-turn conversations com tools
   - Error handling

4. **semantic_matching_with_gemini.ipynb**
   - Text embeddings
   - Semantic similarity
   - Vector representations
   - Clustering e classification
   - Use cases (duplicate detection, semantic search)

#### Notebooks - RAG e Vector Search

5. **semantic_search_with_vector_search.ipynb**
   - Vertex AI Vector Search
   - Index creation
   - ANN (Approximate Nearest Neighbors)
   - Hybrid search (dense + sparse)
   - Scaling to billions of vectors

6. **retrieval_augmented_generation.ipynb**
   - RAG architecture
   - Document chunking strategies
   - Embedding de documents
   - Retrieval de context relevante
   - Prompting com retrieved context
   - Citation e grounding

#### Notebooks - Fine-Tuning e Evaluation

7. **vertex_llm_tuning_with_gemini.ipynb**
   - Supervised fine-tuning de Gemini
   - Dataset preparation
   - Training configuration
   - Evaluation de fine-tuned models
   - Quando fine-tunar vs prompt engineering

8. **gen_ai_evaluation_service.ipynb**
   - LLM evaluation frameworks
   - Metrics: relevance, coherence, fluency, safety
   - Pointwise e pairwise evaluation
   - G-Eval (LLM-based evaluation)
   - Human evaluation integration

#### Notebooks - AI Agents

9. **building_agent_with_adk.ipynb**
   - Agent Development Kit (ADK)
   - Agent architecture
   - Tool use e function calling
   - Multi-step reasoning
   - Agent loops

10. **building_agent_langgraph.ipynb**
    - LangGraph framework
    - State machines para agents
    - Graph-based agent workflows
    - Conditional edges
    - Human-in-the-loop

11. **grounding_vertex_agent_builder_with_gemini.ipynb**
    - Grounding agents com external knowledge
    - Vertex Agent Builder
    - Data stores integration
    - Grounding em real-time data
    - Reducing hallucinations

#### Notebooks - Frameworks e Optimization

12. **gemini_langchain_components.ipynb**
    - LangChain integration com Gemini
    - Chains e LCEL (LangChain Expression Language)
    - Memory e context management
    - Callbacks e streaming

13. **prompt_management_and_context_caching.ipynb**
    - Prompt versioning
    - Template management
    - Context caching para eficiência
    - Cost optimization
    - Latency reduction

14. **deployment_adk_agent.ipynb**
    - Deploying agents to production
    - Cloud Run deployment
    - API wrapping
    - Monitoring agents
    - Scaling considerations

### Objetivos de Aprendizagem

Ao completar este módulo, você será capaz de:
- Engenharia de prompts avançada
- Usar Gemini para tarefas multi-modal
- Implementar function calling
- Construir RAG systems
- Usar Vector Search em escala
- Fine-tunar Gemini models
- Avaliar outputs de LLMs
- Criar AI agents com ADK e LangGraph
- Ground agents em knowledge bases
- Usar LangChain efetivamente
- Otimizar custos com context caching
- Fazer deploy de aplicações GenAI

### RAG Architecture

```
User Query
    ↓
Embedding Model
    ↓
Vector Search → Retrieved Documents
    ↓
Query + Documents → LLM (Gemini)
    ↓
Grounded Response + Citations
```

### Agent Loop

```
1. Receive Task
2. Reasoning (planejar próximos steps)
3. Action (usar tools/functions)
4. Observation (receber resultados)
5. Repeat 2-4 até task complete
6. Return final answer
```

### Prompt Engineering Patterns

**Zero-Shot**
```
Classify: "The movie was amazing!" → Positive
```

**Few-Shot**
```
Examples:
"Great!" → Positive
"Terrible" → Negative

Classify: "Not bad" → ?
```

**Chain-of-Thought**
```
Question: 25 + 37 = ?
Let's think step by step:
1. 20 + 30 = 50
2. 5 + 7 = 12
3. 50 + 12 = 62
Answer: 62
```

### Technologies

- Gemini API (Pro, Flash, Ultra)
- Vertex AI
- Vector Search
- LangChain
- LangGraph
- Agent Development Kit (ADK)
- Embedding Models

### Use Cases

- Chatbots e virtual assistants
- Document QA systems
- Code generation e debugging
- Content creation
- Data analysis e insights
- Customer support automation
- Research assistants

---

# Tecnologias Principais do Curso

## Core ML Frameworks

### TensorFlow/Keras
- Framework principal do curso
- TensorFlow 2.x com eager execution
- Keras como API high-level
- tf.data para data pipelines
- TensorBoard para visualization

### Scikit-learn
- Modelos clássicos de ML
- Preprocessing utilities
- Metrics e evaluation

### PyTorch
- Uso limitado, alguns notebooks
- Comparação com TensorFlow

## Google Cloud Platform

### Vertex AI
- **Vertex AI Workbench**: Jupyter notebooks gerenciados
- **Vertex AI Training**: Training jobs distribuídos
- **Vertex AI Predictions**: Model serving (online e batch)
- **Vertex AI Pipelines**: Orquestração de workflows
- **Vertex AI AutoML**: Automated ML para várias modalidades
- **Vertex AI Explainable AI**: Feature attributions
- **Vertex AI Model Monitoring**: Drift detection
- **Vertex AI Vector Search**: Similarity search em escala
- **Vertex AI Agent Builder**: Construção de agents

### BigQuery
- Data warehouse serverless
- SQL analytics em petabytes
- BigQuery ML para in-database ML
- Public datasets

### Google Cloud Storage (GCS)
- Object storage para datasets
- Model artifacts storage
- Pipeline intermediates

### Dataflow
- Apache Beam managed service
- Streaming e batch processing
- TensorFlow Transform execution

### Cloud Build
- CI/CD pipelines
- Docker image building
- Automated deployments

### Kubernetes Engine (GKE)
- Container orchestration
- Model serving at scale
- Kubeflow deployment

### Pub/Sub
- Message queue service
- Streaming data ingestion
- Event-driven architectures

### Artifact Registry
- Docker image registry
- Python package repository
- Model storage

## ML Operations

### Kubeflow Pipelines (KFP)
- ML workflow orchestration
- Component-based architecture
- Version 2 DSL
- Integration com Vertex AI

### TensorFlow Extended (TFX)
- Production ML pipelines
- Data validation (TFDV)
- Transform (TFT)
- Model analysis (TFMA)
- ML Metadata (MLMD)

### Docker
- Containerização
- Custom training containers
- Reproducible environments

### ML Metadata
- Lineage tracking
- Artifact management
- Experiment tracking

## Specialized Libraries

### TensorFlow Hub
- Pre-trained models
- Reusable embeddings
- Transfer learning

### TensorFlow Transform (TFT)
- Feature engineering at scale
- Training-serving consistency
- Apache Beam integration

### TensorFlow Data Validation (TFDV)
- Schema inference
- Anomaly detection
- Statistics generation

### TensorFlow Model Analysis (TFMA)
- Model evaluation
- Slicing analysis
- Fairness metrics

### TensorFlow Recommenders (TFRS)
- Recommendation systems
- Two-tower models
- Retrieval e ranking

### TensorFlow Probability
- Probabilistic modeling
- Bayesian neural networks
- Uncertainty quantification

### TF-Agents
- Reinforcement learning
- Bandits e RL algorithms
- Environment simulation

### TensorFlow Text
- Text preprocessing
- Tokenization
- Text-specific operations

## GenAI Stack

### Gemini
- Google's flagship LLM
- Multi-modal capabilities
- Function calling
- Grounding

### LangChain
- LLM application framework
- Chains e agents
- Memory management
- Tool integration

### LangGraph
- Agent workflow graphs
- State machines
- Complex agent behaviors

### Agent Development Kit (ADK)
- Google's agent framework
- Production-ready agents
- Integration com Vertex AI

## Data & Visualization

### Pandas
- Data manipulation
- DataFrames
- Data analysis

### NumPy
- Numerical computing
- Array operations
- Mathematical functions

### Matplotlib
- Static plotting
- Customizable visualizations

### Seaborn
- Statistical visualizations
- High-level plotting API
- Beautiful defaults

### TensorBoard
- Training visualization
- Metric tracking
- Model graph visualization
- Profiling

---

# Progressão Sugerida de Aprendizado

## Fase 1: Fundamentos (Semanas 1-3)

### Módulo 1: Introduction to TensorFlow
**Tempo estimado**: 1 semana
- Fundações essenciais de TensorFlow
- Keras APIs
- Deploy básico

### Módulo 2: Launching into ML
**Tempo estimado**: 1 semana
- Exploração de dados
- Baselines e métricas
- Data splitting

### Módulo 3: Feature Engineering
**Tempo estimado**: 1 semana
- Feature crosses
- Embeddings
- TensorFlow Transform

## Fase 2: Produção e Escala (Semanas 4-6)

### Módulo 4: Building Production ML Systems
**Tempo estimado**: 1.5 semanas
- Training at scale
- Hyperparameter tuning
- Streaming data

### Módulo 5: Docker and Kubernetes
**Tempo estimado**: 0.5 semana
- Containerização
- Kubernetes basics
- GKE deployment

### Módulo 6: End-to-End Structured Data
**Tempo estimado**: 1 semana
- Workflow completo
- Comparação de abordagens
- Wide & Deep

## Fase 3: Modelos Especializados (Semanas 7-10)

### Módulo 7: Image Models
**Tempo estimado**: 2 semanas
- CNNs
- Transfer learning
- Generative models
- Object detection

### Módulo 8: Text Models
**Tempo estimado**: 1.5 semanas
- Word embeddings
- RNNs e Transformers
- BERT fine-tuning

### Módulo 9: Time Series Prediction
**Tempo estimado**: 0.5 semana
- ARIMA
- LSTMs para forecasting

### Módulo 10: Recommendation Systems
**Tempo estimado**: 1 semana
- Matrix factorization
- Two-tower models
- Hybrid approaches

## Fase 4: MLOps Avançado (Semanas 11-13)

### Módulo 11: Kubeflow Pipelines
**Tempo estimado**: 1.5 semanas
- KFP fundamentals
- Component creation
- CI/CD

### Módulo 12: TFX Pipelines
**Tempo estimado**: 1.5 semanas
- TFX architecture
- Data validation
- Production pipelines

### Módulo 13: Model Monitoring
**Tempo estimado**: 0.5 semana
- Drift detection
- Alerting
- Monitoring dashboards

## Fase 5: Tópicos Avançados (Semanas 14-16)

### Módulo 14: Responsible AI
**Tempo estimado**: 1 semana
- Explainability
- Fairness
- Privacy

### Módulo 15: Uncertainty Aware Models
**Tempo estimado**: 0.5 semana
- Uncertainty quantification
- SNGP

### Módulo 16: Reinforcement Learning
**Tempo estimado**: 0.5 semana
- Contextual bandits
- TF-Agents

### Módulo 17: Multi-Modal
**Tempo estimado**: 0.5 semana
- Image captioning
- Cross-modal learning

### Módulo 18: Vertex GenAI
**Tempo estimado**: 2 semanas
- Prompt engineering
- RAG systems
- Fine-tuning
- AI Agents

---

# Datasets Utilizados

## Públicos no BigQuery

1. **NYC Taxi Trips** (`nyc-tlc.yellow.trips`)
   - 1+ bilhão de registros
   - Predição de tarifa
   - Feature engineering exercises

2. **Natality Data** (Baby Weight)
   - Dataset público de nascimentos
   - Predição de peso ao nascer
   - Dados estruturados

## Datasets de Benchmark

3. **MNIST**
   - Handwritten digits (70k imagens)
   - Classificação básica de imagens

4. **Fashion MNIST**
   - 70k imagens de roupas
   - 10 classes

5. **IMDB Reviews**
   - 50k movie reviews
   - Sentiment analysis binário

6. **MovieLens 20M**
   - 20 milhões de ratings
   - Sistemas de recomendação

7. **MS COCO**
   - Object detection
   - Image captioning
   - Segmentation

## Datasets Gerados

8. **Synthetic Data**
   - Vários notebooks usam dados sintéticos
   - Exemplos didáticos

---

# Setup e Requisitos

## Ambiente Recomendado

### Google Cloud
- Conta GCP com billing enabled
- Projeto GCP configurado
- APIs habilitadas:
  - Vertex AI API
  - BigQuery API
  - Cloud Storage API
  - Dataflow API
  - Container Registry API
  - Kubernetes Engine API

### Vertex AI Workbench
- Instance recomendada:
  - Machine type: n1-standard-4 ou superior
  - GPUs: Opcional para maioria dos labs (recomendado para alguns)
  - Disk: 100GB+
  - TensorFlow pre-installed image

## Installation

```bash
# Clone repository
git clone https://github.com/GoogleCloudPlatform/asl-ml-immersion.git
cd asl-ml-immersion

# Setup no CloudShell (habilita APIs)
./scripts/setup_on_cloudshell.sh

# No Vertex Workbench Instance
git clone https://github.com/GoogleCloudPlatform/asl-ml-immersion.git
cd asl-ml-immersion
export PATH=$PATH:~/.local/bin
make install
```

## Dependências Principais

```
tensorflow>=2.12
tensorflow-hub
tensorflow-datasets
tensorflow-transform
tensorflow-model-analysis
tensorflow-data-validation
keras
google-cloud-aiplatform
google-cloud-bigquery
google-cloud-storage
kfp>=2.0
tfx
pandas
numpy
matplotlib
seaborn
scikit-learn
```

## Custos Esperados

**Estimativas** (variam por uso):
- Vertex AI Workbench: ~$50-100/mês (se deixado ligado 24/7)
- Vertex AI Training: ~$1-10 por job (depende de machine type e duração)
- BigQuery: Maioria das queries no free tier (1TB/mês grátis)
- Cloud Storage: Cents por GB/mês
- **Total estimado para curso completo**: $200-500 (assumindo uso eficiente)

**Dicas para Economizar**:
- Shutdown Workbench Instance quando não estiver usando
- Use preemptible VMs para training
- Delete resources após uso
- Use BigQuery slot commitments se uso pesado

---

# Estrutura de Cada Notebook

## Formato Labs
Cada notebook de "lab" contém:

```python
# TODO: Preencha o código aqui
def train_model():
    # TODO: Defina o modelo
    model = ...

    # TODO: Compile o modelo
    model.compile(...)

    # TODO: Treine o modelo
    model.fit(...)

    return model
```

## Formato Solutions
Notebooks de "solutions" contêm:
- Código completo e funcional
- Comentários explicativos
- Melhores práticas
- Outputs dos exercícios

## Seções Típicas

1. **Setup**: Imports, configuração de GCP
2. **Load Data**: Carregar e explorar dados
3. **Preprocess**: Feature engineering
4. **Model Definition**: Arquitetura
5. **Training**: Training loop
6. **Evaluation**: Métricas e análise
7. **Deploy**: (quando aplicável)
8. **Exercises**: TODOs para praticar

---

# Competências Desenvolvidas

Ao completar este curso, você terá competências em:

## ML Fundamentals
- Supervised learning (classification, regression)
- Unsupervised learning (clustering, embeddings)
- Deep learning architectures
- Model evaluation e metrics

## Domain Expertise
- Computer Vision (CNNs, object detection, segmentation, generative models)
- Natural Language Processing (RNNs, Transformers, BERT)
- Time Series (ARIMA, LSTMs)
- Recommender Systems (collaborative filtering, content-based)
- Reinforcement Learning (bandits)

## Engineering
- Python programming
- TensorFlow/Keras
- SQL (BigQuery)
- Docker & Kubernetes
- Git version control

## Production ML
- Feature engineering at scale
- Model training in cloud
- Hyperparameter tuning
- Model deployment e serving
- Monitoring e alerting
- CI/CD for ML

## MLOps
- ML pipelines (KFP, TFX)
- Workflow orchestration
- Experiment tracking
- Model versioning
- A/B testing

## Cloud Platform
- Google Cloud Platform services
- Vertex AI ecosystem
- BigQuery for ML
- Managed services usage
- Cost optimization

## Responsible AI
- Model explainability
- Fairness e bias mitigation
- Privacy preservation
- Safety considerations

## GenAI
- Prompt engineering
- RAG systems
- Fine-tuning LLMs
- AI agents
- Multi-modal models

---

# Certificações e Continuação

## Certificações Recomendadas

Após completar este curso, você estará preparado para:

1. **Google Cloud Professional ML Engineer**
   - Certificação oficial do Google Cloud
   - Cobre Vertex AI, MLOps, production ML

2. **TensorFlow Developer Certificate**
   - Certificação do TensorFlow
   - Prova habilidades práticas

## Próximos Passos

### Projetos Práticos
- Escolha um problema real
- Aplique o workflow completo
- Deploy em produção
- Documente o processo

### Contribuições Open Source
- Contribua para TensorFlow
- Crie components para KFP/TFX
- Compartilhe notebooks

### Especializações
- Deep Reinforcement Learning
- Advanced Computer Vision
- Advanced NLP/LLMs
- ML System Design

### Comunidade
- Google Cloud Community
- TensorFlow Forum
- Kaggle Competitions
- ML papers and research

---

# Recursos Adicionais

## Documentação Oficial
- [Vertex AI Documentation](https://cloud.google.com/vertex-ai/docs)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [BigQuery ML Documentation](https://cloud.google.com/bigquery-ml/docs)

## Cursos Relacionados
- Google Cloud Skills Boost
- Coursera Machine Learning Engineering for Production (MLOps)
- Fast.ai Practical Deep Learning

## Livros Recomendados
- "Hands-On Machine Learning" - Aurélien Géron
- "Deep Learning" - Goodfellow, Bengio, Courville
- "Machine Learning Design Patterns" - Lakshmanan, Robinson, Munn

## Papers Importantes
- "Attention Is All You Need" (Transformers)
- "BERT: Pre-training of Deep Bidirectional Transformers"
- "Deep Residual Learning for Image Recognition" (ResNet)
- "Wide & Deep Learning for Recommender Systems"

---

# Conclusão

O **ASL ML Immersion** é um curso extremamente abrangente que cobre todo o espectro de Machine Learning moderno, desde fundamentos até técnicas avançadas de GenAI. Com forte ênfase em produção e MLOps, este curso prepara você não apenas para construir modelos, mas para deployá-los e mantê-los em sistemas de escala empresarial.

## Diferenciais do Curso

1. **Production-First**: Foco em sistemas reais, não apenas notebooks
2. **Cloud-Native**: Deep integration com Google Cloud Platform
3. **Hands-On**: 200+ notebooks práticos
4. **Abrangente**: 18 módulos cobrindo todas as principais áreas
5. **Atualizado**: Inclui GenAI e técnicas state-of-the-art
6. **Estruturado**: Labs + Solutions para aprendizado efetivo

## Para Quem É Este Curso

**Ideal para**:
- Engenheiros de software querendo entrar em ML
- Data Scientists querendo aprender produção
- ML Engineers querendo dominar GCP
- Desenvolvedores buscando especialização em AI

**Pré-requisitos**:
- Python programming
- Matemática básica (álgebra linear, cálculo, estatística)
- Familiaridade com cloud computing (desejável)
- Vontade de aprender e experimentar

## ROI do Curso

**Investimento de Tempo**: ~200-250 horas
**Custos GCP**: ~$200-500
**Retorno**: Habilidades para posições de ML Engineer com salários de $120k-200k+

---

**Este curso representa uma das mais completas jornadas de Machine Learning disponíveis, combinando teoria sólida, prática extensiva, e preparação para o mundo real de ML em produção.**
