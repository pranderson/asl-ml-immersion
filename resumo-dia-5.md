# Resumo do Dia 5 - ASL ML Immersion

**Data:** 14 de Novembro de 2025

---

## Introdução

O quinto dia cobriu dois tópicos fundamentais para produção de modelos em escala: **Hyperparameter Tuning com Vertex AI Vizier** (parte que faltava do Dia 4) e **Redes Neurais Convolucionais Avançadas** com foco em **Transfer Learning e Fine-tuning**. A sessão foi novamente dividida entre Concepcion Diaz (Hyperparameter Tuning) e Oleksandr Saienko (CNNs e Transfer Learning).

---

## Partes do Dia

### Parte 1: Hyperparameter Tuning at Scale (Concepcion Diaz)
**Notebook:** `01-hpt/2_hyperparameter_tuning_vertex.ipynb`

Completando o tópico de Training at Scale, abordando como automatizar a busca pelos melhores hiperparâmetros usando Google Vizier e Vertex AI.

### Parte 2: Convolutional Neural Networks - Revisão e Aprofundamento (Oleksandr Saienko)
**Notebooks:** `02-cnn/2_mnist_CNN.ipynb`, `02-cnn/3_transfer_learning_fine_tuning.ipynb`

Revisão de CNNs, implementação prática, e introdução a Transfer Learning, Fine-tuning e MediaPipe para deployment em dispositivos edge.

---

## 📊 30 Key Takeaways

### Hyperparameter Tuning

1. **Hiperparâmetros** são valores definidos ANTES do treinamento (ex: learning rate, batch size)
2. **Parâmetros** são os pesos aprendidos DURANTE o treinamento (via backpropagation)
3. Escolher hiperparâmetros errados pode causar treinamento muito lento ou resultados subótimos
4. **Grid Search** testa todas as combinações possíveis (lento, caro, mas garante encontrar o melhor)
5. **Random Search** seleciona combinações aleatoriamente (mais rápido, mas pode perder o melhor)
6. **Bayesian Optimization** usa conhecimento de trials anteriores para escolher próximos valores
7. **Google Vizier** é o serviço do Vertex AI que automatiza hyperparameter tuning
8. Vizier usa **Bayesian Optimization por padrão**, mas também suporta Grid e Random Search
9. Para usar Vizier, é necessário **reportar métricas** durante o treinamento
10. A biblioteca `hypertune` (ou callbacks Keras) é usada para reportar métricas ao Vizier

### Configuração de Hyperparameter Tuning

11. Quatro etapas para hyperparameter tuning: (1) preparar código, (2) reportar métricas, (3) definir CustomJob, (4) envolver em HyperparameterTuningJob
12. Hiperparâmetros devem ser expostos como **argumentos de linha de comando** (via `argparse`)
13. A métrica reportada deve ter o **mesmo nome exato** em `metric_spec` e no código de treinamento
14. `max_trial_count` define quantos modelos diferentes serão treinados
15. `parallel_trial_count` define quantos modelos treinam simultaneamente

### Tipos de Parâmetros e Escalas

16. **DoubleParameterSpec**: valores flutuantes (ex: learning rate = 0.0001 a 0.1)
17. **IntegerParameterSpec**: valores inteiros (ex: nbuckets = 10 a 25)
18. **DiscreteParameterSpec**: conjunto limitado de valores (ex: batch_size = [16, 64, 128])
19. **CategoricalParameterSpec**: valores categóricos (strings)
20. **Escala logarítmica** (`scale="log"`) é ideal para learning rate

### CNNs - Revisão e Aprofundamento

21. CNNs são divididas em duas partes: **Backbone** (feature extraction) e **Classifier** (dense layers)
22. O **Backbone** contém camadas Conv2D e MaxPooling2D
23. Camadas convolucionais compartilham pesos (kernel), resultando em poucos parâmetros treináveis
24. Camadas de MaxPooling não têm parâmetros treináveis (apenas operação matemática)
25. CNNs criam **hierarquia de features**: primeiras camadas = bordas simples, últimas = padrões complexos

### Transfer Learning e Fine-tuning

26. **Transfer Learning**: reutilizar modelo pré-treinado como extrator de features (backbone congelado)
27. **Fine-tuning**: treinar o backbone junto com novas camadas (descongelar pesos)
28. Modelos pré-treinados economizam tempo, dados e recursos computacionais
29. **ImageNet** (1M imagens, 1000 classes) é o dataset mais usado para pré-treinar modelos de visão
30. **MobileNet** é otimizado para dispositivos edge (leve, rápido, eficiente)

---

## Conceitos Importantes para Memorizar

### 1. Três Métodos de Hyperparameter Tuning

| Método | Como funciona | Prós | Contras | Quando usar |
|--------|---------------|------|---------|-------------|
| **Grid Search** | Testa TODAS as combinações possíveis | Garante encontrar o melhor dentro do espaço de busca | Muito lento e caro | Poucos hiperparâmetros (<3), orçamento ilimitado |
| **Random Search** | Seleciona combinações aleatoriamente até `max_trial_count` | Mais rápido que Grid Search | Pode perder a melhor combinação | Espaço de busca grande, tempo limitado |
| **Bayesian Optimization** | Usa resultados de trials anteriores para escolher próximos valores inteligentemente | Requer menos trials, encontra bom resultado | Trials sequenciais são mais lentos (mas mais eficientes) | Espaço de busca grande, muitos hiperparâmetros |

**Exemplo:** 2 hiperparâmetros com 4 valores cada
- Grid Search: 4 × 4 = **16 modelos** (testa todos)
- Random Search com max_trial_count=6: **6 modelos** (aleatórios)
- Bayesian Optimization com max_trial_count=6: **6 modelos** (inteligentes, depois do 1º)

### 2. Bayesian Optimization - Como Funciona

```
Trial 1: Seleção ALEATÓRIA
  ↓
  Treina modelo, monitora métricas
  ↓
Trial 2: Usa conhecimento do Trial 1 para escolher hiperparâmetros
  ↓
  Treina modelo, monitora métricas
  ↓
Trial 3: Usa conhecimento dos Trials 1 e 2
  ↓
  ... e assim por diante
  ↓
Trial N: Combinação ótima encontrada
```

**Parallel trials:**
- Se `parallel_trial_count=1`: Totalmente sequencial (melhor para Bayesian)
- Se `parallel_trial_count=2`: Primeiros 2 trials aleatórios, depois usa conhecimento
- Se `parallel_trial_count>1`: Perde eficiência do Bayesian, mas termina mais rápido

### 3. Quatro Etapas para Hyperparameter Tuning no Vertex AI

#### Etapa 1: Preparar Código (Hyperparameters como argumentos)

```python
# task.py
import argparse
from trainer import model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Hiperparâmetros como argumentos de linha de comando
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--nbuckets", type=int, default=10)
    parser.add_argument("--nnsize", default="32 8")

    # Outros argumentos (data paths, output_dir)
    parser.add_argument("--train_data_path", required=True)
    parser.add_argument("--eval_data_path", required=True)
    parser.add_argument("--output_dir", default=os.getenv("AIP_MODEL_DIR"))

    args, _ = parser.parse_known_args()
    hparams = args.__dict__

    model.train_and_evaluate(hparams)
```

**Importante:** `output_dir` usa `AIP_MODEL_DIR` que o Vertex AI ajusta automaticamente com trial ID.

#### Etapa 2: Reportar Métricas

**Opção A: Usando `hypertune` library (qualquer framework)**

```python
# model.py
import hypertune

# Instanciar HyperTune
hpt = hypertune.HyperTune()

# Durante treinamento (a cada época ou no final)
hpt.report_hyperparameter_tuning_metric(
    hyperparameter_metric_tag="val_rmse",  # Nome da métrica
    metric_value=validation_rmse,          # Valor da métrica
    global_step=epoch                      # Step atual
)
```

**Opção B: Usando Keras Callback**

```python
# model.py
import hypertune

hpt = hypertune.HyperTune()

class HPTCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        global hpt
        hpt.report_hyperparameter_tuning_metric(
            hyperparameter_metric_tag="val_rmse",
            metric_value=logs["val_root_mean_squared_error"],
            global_step=epoch,
        )

# Adicionar callback ao model.fit
history = model.fit(
    trainds,
    validation_data=evalds,
    epochs=num_evals,
    callbacks=[HPTCallback()],  # <-- Adiciona callback
)
```

#### Etapa 3: Definir CustomJob

```python
from google.cloud import aiplatform

base_path = f"gs://{BUCKET}/taxifare"
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# Argumentos que NÃO são hiperparâmetros (fixos)
args = [
    "--eval_data_path", f"{base_path}/data/taxi-valid*",
    "--train_data_path", f"{base_path}/data/taxi-train*",
    "--num_examples_to_train_on", "50000",
    "--num_evals", "20",
    "--nnsize", "32 8",
]

worker_pool_specs = [{
    "machine_spec": {
        "machine_type": "n1-standard-4",
    },
    "replica_count": 1,
    "python_package_spec": {
        "executor_image_uri": "us-docker.pkg.dev/vertex-ai/training/tf-cpu.2-17.py310:latest",
        "package_uris": [f"{base_path}/taxifare_trainer-0.1.tar.gz"],
        "python_module": "trainer.task",
        "args": args,
    },
}]

custom_job = aiplatform.CustomJob(
    display_name="custom_job",
    worker_pool_specs=worker_pool_specs,
    staging_bucket=f"{base_path}/staging",
    base_output_dir=f"{base_path}/trained_model_{timestamp}",  # <-- Trial ID será adicionado aqui
)
```

#### Etapa 4: Envolver em HyperparameterTuningJob

```python
from google.cloud.aiplatform import hyperparameter_tuning as hpt

hpt_job = aiplatform.HyperparameterTuningJob(
    display_name=f"taxifare_{timestamp}",
    custom_job=custom_job,

    # Métrica a otimizar (DEVE corresponder ao nome reportado no código)
    metric_spec={
        "val_rmse": "minimize",  # ou "maximize" para accuracy
    },

    # Definir hiperparâmetros e seus ranges
    parameter_spec={
        "lr": hpt.DoubleParameterSpec(min=0.0001, max=0.1, scale="log"),
        "nbuckets": hpt.IntegerParameterSpec(min=10, max=25, scale="linear"),
        "batch_size": hpt.DiscreteParameterSpec(values=[16, 64, 128], scale="linear"),
    },

    # Configuração de trials
    max_trial_count=8,        # Máximo de modelos a treinar
    parallel_trial_count=2,   # Quantos em paralelo
)

# Submeter job
hpt_job.run(sync=False)  # sync=False retorna imediatamente
```

**Visualizar no console:**
```
Vertex AI → Training → Hyperparameter tuning jobs
```

### 4. Especificação de Parâmetros - Tipos e Escalas

```python
from google.cloud.aiplatform import hyperparameter_tuning as hpt

parameter_spec = {
    # Double (float) - Escala logarítmica (ideal para learning rate)
    "lr": hpt.DoubleParameterSpec(
        min=0.0001,
        max=0.1,
        scale="log"  # ou "linear", "reverse_log"
    ),

    # Integer - Escala linear
    "nbuckets": hpt.IntegerParameterSpec(
        min=10,
        max=25,
        scale="linear"
    ),

    # Discrete (lista de valores específicos)
    "batch_size": hpt.DiscreteParameterSpec(
        values=[16, 32, 64, 128],
        scale="linear"
    ),

    # Categorical (strings)
    "optimizer": hpt.CategoricalParameterSpec(
        values=["adam", "sgd", "rmsprop"]
    ),
}
```

**Tipos de escala:**
- **`linear`**: Valores distribuídos uniformemente (1, 2, 3, 4, 5...)
- **`log`**: Valores distribuídos logaritmicamente (0.001, 0.01, 0.1, 1.0...)
- **`reverse_log`**: Valores próximos ao máximo são mais espaçados

**Quando usar cada escala:**
- Learning rate: `log` (valores pequenos são muito diferentes, ex: 0.001 vs 0.01)
- Batch size: `linear` ou `discrete`
- Number of layers/neurons: `linear`

### 5. CNNs - Estrutura e Hierarquia de Features

#### Arquitetura Típica de CNN

```
Input Image (28×28×1)
    ↓
[FEATURE EXTRACTION PART - BACKBONE]
    ↓
Conv2D(16 filters, 3×3) → ReLU
    ↓ (28×28×16)
MaxPooling2D(2×2)
    ↓ (14×14×16)
Conv2D(32 filters, 3×3) → ReLU
    ↓ (14×14×32)
MaxPooling2D(2×2)
    ↓ (7×7×32)
Conv2D(64 filters, 3×3) → ReLU
    ↓ (7×7×64)
MaxPooling2D(2×2)
    ↓ (3×3×64)
[CLASSIFICATION PART - HEAD]
    ↓
Flatten()
    ↓ (576)
Dense(128) → ReLU
    ↓
Dropout(0.2)
    ↓
Dense(10) → Softmax
    ↓
Output (10 classes)
```

#### Hierarquia de Features Aprendidas

```
Camada 1 (Conv2D #1):
    Features simples: bordas horizontais, bordas verticais, ângulos simples

Camada 2 (Conv2D #2):
    Features intermediárias: combinações de linhas, curvas, texturas simples

Camada 3 (Conv2D #3):
    Features complexas: formas, partes de objetos (olhos, rodas, etc.)

Camadas Densas (Classifier):
    Combinam features complexas para classificação final
```

**Visualização:**
```
Layer 1: ─ │ ╱ ╲  (linhas e ângulos)
Layer 2: ○ □ △    (formas básicas)
Layer 3: 👁 🚗 🐱  (partes de objetos)
Dense:   🐕 🚙 😊  (objetos completos)
```

### 6. Dropout em Treinamento vs Inferência

**Durante Treinamento:**
```python
# Dropout(0.2) desativa 20% dos neurônios ALEATORIAMENTE a cada batch
Batch 1: Neurônios [1, 3, 7, 15] desativados
Batch 2: Neurônios [2, 5, 12, 18] desativados
Batch 3: Neurônios [0, 4, 9, 14] desativados
# ... continua assim
```

**Durante Inferência:**
```python
# TODOS os neurônios são usados
# Pesos são automaticamente ajustados pela fórmula:
weight_inference = weight_training * (1 - dropout_rate)

# Se dropout_rate = 0.2:
weight_inference = weight_training * 0.8
```

**Frameworks fazem isso automaticamente!** Você não precisa implementar nada.

```python
# Treinamento
model.fit(X_train, y_train, epochs=10)  # Dropout ativo

# Inferência
model.predict(X_new)  # Dropout desativado automaticamente
```

### 7. Convolução - Parâmetros e Operação

#### Exemplo de Convolução 2D

```
Input: 5×5 image (1 canal)          Kernel: 3×3
┌─────────┐                         ┌───────┐
│ 1 2 3 4 5 │                       │ 1 0 -1 │
│ 6 7 8 9 0 │                       │ 2 0 -2 │
│ 1 2 3 4 5 │                       │ 1 0 -1 │
│ 6 7 8 9 0 │                       └───────┘
│ 1 2 3 4 5 │
└─────────┘

Operação (primeira posição):
┌─────┐
│ 1 2 3 │
│ 6 7 8 │  ⊗  Kernel  =  (1×1) + (2×0) + (3×-1) + (6×2) + (7×0) + (8×-2) + (1×1) + (2×0) + (3×-1)
│ 1 2 3 │                = 1 + 0 - 3 + 12 + 0 - 16 + 1 + 0 - 3 = -8
└─────┘

Deslizar kernel por toda a imagem → Feature Map (output)
```

#### Parâmetros da Camada Conv2D

```python
Conv2D(
    filters=16,              # Número de kernels (canais de saída)
    kernel_size=3,           # Tamanho do kernel (3×3)
    strides=1,               # Passo ao mover kernel (default=1)
    padding='same',          # 'same' mantém tamanho, 'valid' reduz
    activation='relu',       # Função de ativação
    input_shape=(28, 28, 3)  # Apenas na primeira camada
)
```

**Cálculo de parâmetros:**
```
Parâmetros = (kernel_height × kernel_width × input_channels + 1) × num_filters

Exemplo: Conv2D(16 filters, 3×3, input=28×28×3)
Parâmetros = (3 × 3 × 3 + 1) × 16 = (27 + 1) × 16 = 448
```

**Comparação: Conv2D vs Dense**
```
Dense(128) com input 784:
Parâmetros = 784 × 128 + 128 = 100,480

Conv2D(16, 3×3) com input 28×28×1:
Parâmetros = (3 × 3 × 1 + 1) × 16 = 160

CNN tem MUITO menos parâmetros! (compartilha pesos)
```

#### Padding - Same vs Valid

```
Input: 5×5, Kernel: 3×3, Stride: 1

VALID (sem padding):
┌─────────┐
│ 1 2 3 4 5 │  →  Output: 3×3
│ 6 7 8 9 0 │      (5 - 3 + 1 = 3)
│ 1 2 3 4 5 │
│ 6 7 8 9 0 │
│ 1 2 3 4 5 │
└─────────┘

SAME (com padding):
  ┌───────────┐
  │ 0 0 0 0 0 0 0 │
  │ 0 1 2 3 4 5 0 │  →  Output: 5×5
  │ 0 6 7 8 9 0 0 │      (mesmo tamanho)
  │ 0 1 2 3 4 5 0 │
  │ 0 6 7 8 9 0 0 │
  │ 0 1 2 3 4 5 0 │
  │ 0 0 0 0 0 0 0 │
  └───────────┘
    (adiciona zeros nas bordas)
```

### 8. MaxPooling2D - Redução de Dimensionalidade

```
Input: 4×4 feature map
┌─────────┐
│ 1  3  2  4 │
│ 5  6  8  7 │
│ 9  2  3  1 │
│ 0  4  5  2 │
└─────────┘

MaxPooling2D(pool_size=2, strides=2):

┌─────┐       ┌─────┐
│ 1  3 │ → 6  │ 2  4 │ → 8
│ 5  6 │       │ 8  7 │
└─────┘       └─────┘
  max           max

┌─────┐       ┌─────┐
│ 9  2 │ → 9  │ 3  1 │ → 5
│ 0  4 │       │ 5  2 │
└─────┘       └─────┘
  max           max

Output: 2×2
┌─────┐
│ 6  8 │
│ 9  5 │
└─────┘

Redução: 4×4 → 2×2 (75% dos dados eliminados!)
```

**Código:**
```python
MaxPooling2D(
    pool_size=2,  # Tamanho da janela (2×2)
    strides=2,    # Passo (default = pool_size)
    padding='valid'
)
```

**Parâmetros treináveis:** **0** (é apenas uma operação matemática)

### 9. Transfer Learning - Conceitos Fundamentais

#### O que é Transfer Learning?

```
Modelo Pré-treinado (ImageNet)
    ↓
Remover camadas de classificação (1000 classes)
    ↓
Manter Backbone (feature extraction)
    ↓
Adicionar novas camadas de classificação (N classes do seu dataset)
    ↓
Treinar apenas as novas camadas (congelar backbone)
```

**Vantagens:**
- Requer **menos dados** (centenas vs milhões)
- **Mais rápido** (treina apenas classifier)
- **Melhor performance** (features já são boas)
- **Menos custo computacional**

**Quando usar:**
- Dataset pequeno (<10k imagens)
- Imagens similares ao dataset de pré-treino
- Recursos computacionais limitados
- Prazo apertado

#### ImageNet - O Dataset Padrão

```
ImageNet (ILSVRC):
- 1.2 milhões de imagens
- 1.000 classes
- Objetos diversos: animais, veículos, objetos do dia a dia, etc.

ImageNet-21k (maior):
- 14 milhões de imagens
- 21.000 classes
```

**Por que ImageNet?**
- Features genéricas aprendidas (bordas, texturas, formas)
- Transferível para muitos domínios (gatos, carros, flores, etc.)
- Modelos pré-treinados disponíveis publicamente

#### Onde "cortar" a rede?

```
Modelo Pré-treinado (ResNet50 no ImageNet):

Input (224×224×3)
    ↓
[FEATURE EXTRACTION - REUTILIZAR ✓]
Conv2D blocks (múltiplas camadas)
    ↓ ← CORTAR AQUI!
[CLASSIFICATION - DESCARTAR ✗]
GlobalAveragePooling2D
Dense(1000, softmax)  ← 1000 classes do ImageNet
    ↓
Output (1000 classes)

---

Novo Modelo (Transfer Learning):

Input (224×224×3)
    ↓
[FEATURE EXTRACTION - FROZEN/CONGELADO]
ResNet50 Backbone (pesos pré-treinados)
backbone.trainable = False
    ↓
[NEW CLASSIFICATION - TREINAR]
GlobalAveragePooling2D
Dense(128, relu)
Dropout(0.2)
Dense(5, softmax)  ← 5 classes (flores)
    ↓
Output (5 classes)
```

### 10. Transfer Learning vs Fine-tuning

| Aspecto | Transfer Learning (Feature Extraction) | Fine-tuning |
|---------|----------------------------------------|-------------|
| **Backbone (Conv layers)** | Congelado (`trainable=False`) | Descongelado (`trainable=True`) |
| **Classifier (Dense layers)** | Treinado do zero | Treinado do zero |
| **Pesos do backbone** | Não mudam | Ajustados levemente |
| **Learning rate** | Normal (ex: 0.001) | Muito baixo (ex: 0.00001) |
| **Risco de overfitting** | Baixo | Médio/Alto |
| **Performance** | Boa | Melhor (com cuidado) |
| **Velocidade** | Muito rápida | Mais lenta |
| **Dados necessários** | Centenas | Milhares |
| **Quando usar** | Dataset pequeno, imagens similares | Dataset médio/grande, imagens específicas |

#### Transfer Learning (Feature Extraction)

```python
# Carregar backbone pré-treinado
backbone = keras_hub.models.Backbone.from_preset(
    "mobilenet_v3_large_100_imagenet_21k"
)

# CONGELAR o backbone
backbone.trainable = False  # <-- Pesos não serão atualizados

model = keras.Sequential([
    keras.Input(shape=(224, 224, 3)),
    keras.layers.Rescaling(1.0/255),
    backbone,  # Feature extractor (congelado)
    keras.layers.GlobalMaxPooling2D(),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(5, activation='softmax'),  # Nova camada
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_ds, epochs=10, validation_data=eval_ds)
```

**Parâmetros:**
```
Total params: 3,005,765
Trainable params: 4,805      ← Apenas classifier
Non-trainable params: 3,000,960  ← Backbone congelado
```

#### Fine-tuning

```python
# Carregar backbone pré-treinado
backbone = keras_hub.models.Backbone.from_preset(
    "mobilenet_v3_large_100_imagenet_21k"
)

# NÃO congelar (fine-tuning)
# backbone.trainable = True  ← Default, não precisa declarar

model = keras.Sequential([
    keras.Input(shape=(224, 224, 3)),
    keras.layers.Rescaling(1.0/255),
    backbone,  # Feature extractor (trainable)
    keras.layers.GlobalMaxPooling2D(),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(5, activation='softmax',
                       kernel_regularizer=keras.regularizers.l2(0.0001)),
])

# Learning rate MUITO BAIXO para não destruir pesos pré-treinados
optimizer = keras.optimizers.Adam(learning_rate=0.00001)

model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_ds, epochs=10, validation_data=eval_ds)
```

**Parâmetros:**
```
Total params: 3,005,765
Trainable params: 3,005,765  ← Backbone + classifier
Non-trainable params: 0
```

**Risco: Catastrophic Forgetting!**

```
Learning Rate muito alto (ex: 0.01):
    ↓
Gradientes grandes alteram drasticamente os pesos pré-treinados
    ↓
Modelo "esquece" features aprendidas no ImageNet
    ↓
Performance PIOR que Transfer Learning!

Learning Rate adequado (ex: 0.0001 ou menos):
    ↓
Gradientes pequenos fazem ajustes finos nos pesos
    ↓
Modelo adapta features para o novo domínio SEM esquecer conhecimento prévio
    ↓
Performance MELHOR que Transfer Learning!
```

### 11. Learning Rate Schedule para Fine-tuning

**Problema:**
- Learning rate constante pode ser muito alto (catastrophic forgetting)
- Learning rate constante pode ser muito baixo (treino lento, não converge)

**Solução: Learning Rate Schedule (Warmup + Decay)**

#### Fases do Schedule

```
Phase 1: WARMUP (10% dos steps)
    Learning rate: 0 → 0.001 (aumenta gradualmente)
    Por quê? Evita mudanças bruscas nos pesos pré-treinados

Phase 2: DECAY (90% dos steps)
    Learning rate: 0.001 → 0 (diminui gradualmente, cosine decay)
    Por quê? Ajuste fino progressivamente menor para convergência suave
```

#### Implementação com Cosine Decay

```python
epochs = 10
steps_per_epoch = tf.data.experimental.cardinality(train_ds).numpy()
num_train_steps = steps_per_epoch * epochs
num_warmup_steps = int(0.1 * num_train_steps)  # 10% para warmup

scheduler = keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=0.0,      # Começa de zero
    decay_steps=num_train_steps,
    warmup_target=0.001,             # Aumenta até 0.001 durante warmup
    warmup_steps=num_warmup_steps,
)

optimizer = keras.optimizers.Adam(learning_rate=scheduler)
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
```

**Visualização do Schedule:**
```
LR
 |
0.001 |     ╱‾‾‾╲___
      |    ╱        ╲___
      |   ╱             ╲___
      |  ╱                  ╲___
    0 | ╱                       ╲___
      |_________________________________
      0   10%              100%   Steps
          ↑                         ↑
      Warmup End              Training End
```

**Comparação de Resultados:**

| Método | Learning Rate | Train Acc | Val Acc | Overfitting? |
|--------|---------------|-----------|---------|--------------|
| Simple CNN (do zero) | 0.001 (Adam) | 75% | 45% | SIM (muito) |
| Transfer Learning (frozen) | 0.001 (Adam) | 85% | 80% | Pouco |
| Fine-tuning (sem schedule) | 0.001 (Adam) | 95% | 78% | SIM |
| Fine-tuning (com schedule) | Cosine Decay | 92% | 88% | Mínimo |

### 12. MobileNet - Arquitetura para Edge

**Por que MobileNet?**
- Otimizado para **dispositivos móveis** e **edge** (smartphones, IoT, embarcados)
- **Leve**: ~3M parâmetros (vs ResNet50 ~25M, VGG16 ~138M)
- **Rápido**: Menos operações (FLOPs)
- **Eficiente**: Usa Depthwise Separable Convolutions

**Variantes:**
```
MobileNetV1: Primeira versão (2017)
MobileNetV2: Inverted Residuals + Linear Bottlenecks (2018)
MobileNetV3: AutoML + Squeeze-and-Excitation (2019) ← Mais usado
```

**Carregar do Keras Hub:**
```python
backbone = keras_hub.models.Backbone.from_preset(
    "mobilenet_v3_large_100_imagenet_21k"
)
# Parâmetros: ~3M
# Pré-treinado em ImageNet-21k (14M imagens, 21k classes)
```

**Outras opções disponíveis:**
```python
# ResNet (clássico, robusto)
keras_hub.models.Backbone.from_preset("resnet_50_imagenet")

# EfficientNet (ótimo custo-benefício)
keras_hub.models.Backbone.from_preset("efficientnet_b0_imagenet")

# ViT - Vision Transformer (state-of-the-art, mas pesado)
keras_hub.models.Backbone.from_preset("vit_base_patch16_224_imagenet")
```

### 13. Repositórios de Modelos Pré-treinados

| Repositório | Descrição | Modelos Populares | URL |
|-------------|-----------|-------------------|-----|
| **Keras Hub** | Hub oficial do Keras/TensorFlow | MobileNet, ResNet, EfficientNet, ViT, BERT | [keras.io/keras_hub](https://keras.io/keras_hub/) |
| **Hugging Face** | Maior repositório, multi-framework | BERT, GPT, CLIP, Stable Diffusion | [huggingface.co/models](https://huggingface.co/models) |
| **TensorFlow Hub** | Hub do TensorFlow (antigo) | MobileNet, Inception, BERT | [tfhub.dev](https://tfhub.dev/) |
| **PyTorch Hub** | Hub do PyTorch | ResNet, YOLO, GPT | [pytorch.org/hub](https://pytorch.org/hub/) |
| **Model Garden (Vertex AI)** | Modelos otimizados para GCP | Diversos, fácil deploy | Vertex AI Console |

**Como escolher um modelo?**
1. **Tamanho do dataset**: Pequeno → Transfer Learning, Grande → Fine-tuning ou do zero
2. **Recursos computacionais**: Limitados → MobileNet/EfficientNet, Ilimitados → ResNet/ViT
3. **Latência**: Tempo real → MobileNet, Batch → ResNet
4. **Accuracy vs Speed**: High accuracy → ViT/EfficientNet, High speed → MobileNet

---

## Comparações Importantes

### 1. Grid Search vs Random Search vs Bayesian Optimization

```
Cenário: 2 hiperparâmetros, 4 valores cada = 16 combinações possíveis

┌─────────────────────────────────────┐
│ Grid Search                         │
│ Testa TODAS as 16 combinações       │
│ ✓ Garante encontrar o melhor        │
│ ✗ Muito caro (16 modelos)           │
│ Tempo: ~16 horas (1h por modelo)    │
└─────────────────────────────────────┘

┌─────────────────────────────────────┐
│ Random Search (max_trial_count=6)   │
│ Testa 6 combinações ALEATÓRIAS      │
│ ✓ Mais rápido (6 modelos)           │
│ ✗ Pode perder a melhor combinação   │
│ Tempo: ~6 horas                      │
└─────────────────────────────────────┘

┌─────────────────────────────────────┐
│ Bayesian Optimization (trials=6)    │
│ Trial 1: Aleatório                  │
│ Trials 2-6: Inteligentes            │
│ ✓ Encontra próximo do melhor        │
│ ✓ Eficiente (6 modelos)             │
│ Tempo: ~6 horas (pode ser sequencial)│
└─────────────────────────────────────┘
```

### 2. Parallel Trials - Impacto no Bayesian Optimization

| Configuração | Como funciona | Prós | Contras |
|--------------|---------------|------|---------|
| `parallel_trial_count=1` | Totalmente sequencial: Trial 1 → espera → Trial 2 → espera → ... | Bayesian funciona perfeitamente, cada trial aprende do anterior | Mais lento (tempo real) |
| `parallel_trial_count=2` | Trials 1-2 aleatórios em paralelo → Trials 3-4 usam conhecimento → ... | Equilíbrio entre velocidade e eficiência | Primeiros 2 trials são desperdiçados (aleatórios) |
| `parallel_trial_count=8` | Todos os 8 trials rodam em paralelo (aleatórios) | Muito mais rápido | Bayesian não funciona, equivalente a Random Search |

**Recomendação:**
- Dataset pequeno, tempo disponível: `parallel_trial_count=1`
- Dataset médio, prazo apertado: `parallel_trial_count=2 ou 3`
- Dataset grande, muitos recursos: `parallel_trial_count` maior (mas perde benefício Bayesian)

### 3. Transfer Learning vs Fine-tuning vs Training from Scratch

| Aspecto | Training from Scratch | Transfer Learning | Fine-tuning |
|---------|----------------------|-------------------|-------------|
| **Dataset necessário** | Milhões de imagens | Centenas | Milhares |
| **Tempo de treino** | Dias/Semanas | Minutos/Horas | Horas |
| **Pesos iniciais** | Aleatórios | Pré-treinados (congelados) | Pré-treinados (ajustáveis) |
| **Parâmetros treináveis** | Todos (~25M) | Apenas classifier (~5k) | Todos (~25M) |
| **Learning rate** | Normal (0.001) | Normal (0.001) | Muito baixo (0.0001) |
| **Risco de overfitting** | Alto (se poucos dados) | Baixo | Médio (se LR inadequado) |
| **Accuracy (dataset pequeno)** | Ruim (~50%) | Boa (~80%) | Melhor (~88%) |
| **Accuracy (dataset grande)** | Melhor (~95%) | Boa (~85%) | Excelente (~92%) |
| **Custo computacional** | Muito alto | Baixo | Médio |
| **Quando usar** | Dataset enorme, domínio muito específico | Dataset pequeno, poucos recursos | Dataset médio, tempo disponível |

### 4. Modelos Pré-treinados Populares

| Modelo | Parâmetros | ImageNet Top-1 Acc | Latência (mobile) | Uso ideal |
|--------|------------|-------------------|-------------------|-----------|
| **MobileNetV3-Small** | 1.5M | 67.5% | ~10ms | Dispositivos muito limitados |
| **MobileNetV3-Large** | 3.0M | 75.2% | ~15ms | Smartphones, edge |
| **EfficientNet-B0** | 5.3M | 77.1% | ~20ms | Equilíbrio geral |
| **ResNet50** | 25.6M | 76.1% | ~50ms | Servidor, cloud |
| **EfficientNet-B7** | 66M | 84.3% | ~200ms | Alta accuracy, batch processing |
| **ViT-Base** | 86M | 84.5% | ~300ms | State-of-the-art, pesquisa |

**Como escolher:**
- Smartphone/Edge: MobileNetV3
- Cloud com latência baixa: EfficientNet-B0
- Cloud com alta accuracy: EfficientNet-B7 ou ViT
- Baseline rápido: ResNet50 (mais conhecido)

### 5. Keras Hub vs TensorFlow Hub vs Hugging Face

| Aspecto | Keras Hub | TensorFlow Hub | Hugging Face |
|---------|-----------|----------------|--------------|
| **Framework** | Keras 3 (TensorFlow, PyTorch, JAX) | TensorFlow apenas | Multi-framework |
| **Facilidade de uso** | Muito fácil | Médio | Fácil |
| **Modelos de visão** | Muitos | Muitos (legado) | Alguns |
| **Modelos de texto** | BERT, GPT, etc. | BERT (legado) | MUITOS (especialidade) |
| **Documentação** | Excelente | Boa (desatualizada) | Excelente |
| **Comunidade** | Crescente | Grande (legado) | Enorme |
| **Integração GCP** | Ótima | Ótima | Boa |
| **Quando usar** | Projetos Keras novos | Projetos TF legado | Modelos de texto, Stable Diffusion |

---

## Checklist de Implementação

### Hyperparameter Tuning com Vertex AI

- [ ] **Preparar código de treinamento**
  - [ ] Refatorar em Python package (trainer/model.py, trainer/task.py)
  - [ ] Expor hiperparâmetros como argumentos de linha de comando (argparse)
  - [ ] Usar `os.getenv("AIP_MODEL_DIR")` para output_dir
  - [ ] Testar localmente com diferentes valores de hiperparâmetros

- [ ] **Configurar reporte de métricas**
  - [ ] Instalar `cloudml-hypertune`: adicionar ao setup.py ou requirements.txt
  - [ ] Importar: `import hypertune`
  - [ ] Instanciar: `hpt = hypertune.HyperTune()`
  - [ ] Reportar métrica (opção A - manual):
    ```python
    hpt.report_hyperparameter_tuning_metric(
        hyperparameter_metric_tag="val_rmse",
        metric_value=validation_rmse,
        global_step=epoch
    )
    ```
  - [ ] OU criar callback Keras (opção B):
    ```python
    class HPTCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            hpt.report_hyperparameter_tuning_metric(...)
    ```

- [ ] **Criar source distribution package**
  - [ ] Criar `setup.py` com `find_packages()`
  - [ ] Gerar `.tar.gz`: `python setup.py sdist --formats=gztar`
  - [ ] Copiar para GCS: `gsutil cp dist/*.tar.gz gs://bucket/path/`

- [ ] **Definir CustomJob**
  - [ ] Criar `worker_pool_specs` com machine_type
  - [ ] Especificar `executor_image_uri` (prebuilt container)
  - [ ] Apontar para `package_uris` no GCS
  - [ ] Definir `args` (argumentos FIXOS, não hiperparâmetros)
  - [ ] Configurar `base_output_dir` (trial ID será adicionado automaticamente)

- [ ] **Criar HyperparameterTuningJob**
  - [ ] Definir `metric_spec`: nome da métrica e goal (minimize/maximize)
  - [ ] Garantir que nome da métrica == nome reportado no código
  - [ ] Definir `parameter_spec`:
    - [ ] DoubleParameterSpec para floats (ex: lr)
    - [ ] IntegerParameterSpec para inteiros (ex: nbuckets)
    - [ ] DiscreteParameterSpec para valores específicos (ex: batch_size)
    - [ ] Escolher escala: "log" para LR, "linear" para outros
  - [ ] Configurar `max_trial_count` (quantos modelos treinar)
  - [ ] Configurar `parallel_trial_count` (1-3 para Bayesian eficiente)

- [ ] **Submeter e monitorar**
  - [ ] Submeter: `hpt_job.run(sync=False)`
  - [ ] Monitorar no console: Vertex AI → Training → Hyperparameter tuning jobs
  - [ ] Aguardar conclusão (pode levar horas dependendo de `max_trial_count`)
  - [ ] Identificar melhor trial e seus hiperparâmetros
  - [ ] Retreinar modelo final com melhores hiperparâmetros

### Transfer Learning e Fine-tuning

- [ ] **Preparar dataset de imagens**
  - [ ] Organizar em estrutura de diretórios (class_a/, class_b/, ...)
  - [ ] Redimensionar imagens para tamanho fixo (ex: 224×224)
  - [ ] Criar datasets com `image_dataset_from_directory`:
    ```python
    train_ds, eval_ds = keras.utils.image_dataset_from_directory(
        directory, validation_split=0.2, subset="both",
        image_size=(224, 224), batch_size=32
    )
    ```

- [ ] **Baseline: Simple CNN do zero**
  - [ ] Construir CNN simples (2-3 Conv2D + MaxPooling + Dense)
  - [ ] Adicionar `Rescaling(1.0/255)` como primeira camada
  - [ ] Treinar por 10 epochs
  - [ ] Registrar accuracy (será baseline para comparação)
  - [ ] Observar overfitting (train acc >> val acc)

- [ ] **Transfer Learning (Feature Extraction)**
  - [ ] Escolher modelo pré-treinado (ex: MobileNetV3)
  - [ ] Carregar backbone do Keras Hub:
    ```python
    backbone = keras_hub.models.Backbone.from_preset(
        "mobilenet_v3_large_100_imagenet_21k"
    )
    ```
  - [ ] **CONGELAR** o backbone: `backbone.trainable = False`
  - [ ] Construir modelo:
    ```python
    model = keras.Sequential([
        keras.Input(shape=(224, 224, 3)),
        keras.layers.Rescaling(1.0/255),
        backbone,  # Congelado
        keras.layers.GlobalMaxPooling2D(),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(num_classes, activation='softmax')
    ])
    ```
  - [ ] Verificar parâmetros: `model.summary()` → poucos trainable params
  - [ ] Compilar com optimizer padrão: `Adam(learning_rate=0.001)`
  - [ ] Treinar por 10 epochs
  - [ ] Comparar com baseline: deve ser MUITO melhor

- [ ] **Fine-tuning (sem Learning Rate Schedule)**
  - [ ] Carregar backbone novamente (não congelar)
  - [ ] Construir modelo (mesmo código, mas `backbone.trainable = True`)
  - [ ] Verificar parâmetros: TODOS são trainable
  - [ ] Compilar com optimizer padrão
  - [ ] Treinar por 10 epochs
  - [ ] Observar: train acc alta, mas val acc não melhora (overfitting)

- [ ] **Fine-tuning (com Learning Rate Schedule)**
  - [ ] Calcular número de steps:
    ```python
    steps_per_epoch = tf.data.experimental.cardinality(train_ds).numpy()
    num_train_steps = steps_per_epoch * epochs
    num_warmup_steps = int(0.1 * num_train_steps)  # 10%
    ```
  - [ ] Criar Cosine Decay scheduler:
    ```python
    scheduler = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0,
        decay_steps=num_train_steps,
        warmup_target=0.001,
        warmup_steps=num_warmup_steps
    )
    ```
  - [ ] Criar optimizer com scheduler:
    ```python
    optimizer = keras.optimizers.Adam(learning_rate=scheduler)
    ```
  - [ ] Compilar modelo com novo optimizer
  - [ ] Treinar por 10 epochs
  - [ ] Comparar: deve ter MELHOR val acc e menos overfitting

- [ ] **Comparar resultados**
  - [ ] Plotar accuracy vs epochs para todos os métodos
  - [ ] Identificar melhor abordagem para seu dataset
  - [ ] Salvar melhor modelo: `model.save()` ou `model.export()`

### Extras: MediaPipe para Edge Deployment

- [ ] **Explorar MediaPipe Studio**
  - [ ] Acessar: [mediapipe-studio.webapps.google.com](https://mediapipe-studio.webapps.google.com/)
  - [ ] Testar modelos pré-construídos (image classification, object detection)
  - [ ] Ver exemplos de código para Android, iOS, Web, Python

- [ ] **Treinar modelo customizado**
  - [ ] Usar notebook de customização do MediaPipe
  - [ ] Aplicar transfer learning em modelo leve (EfficientNet, MobileNet)
  - [ ] Exportar para TFLite (otimizado para mobile)
  - [ ] Aplicar quantização (reduzir tamanho do modelo)

- [ ] **Integrar em aplicação**
  - [ ] Seguir código de exemplo para plataforma alvo
  - [ ] Testar latência e accuracy no dispositivo real
  - [ ] Ajustar trade-off (accuracy vs speed) se necessário

---

## Próximos Passos

1. **Modelos para Sequências (Text/NLP)** - Próximo tópico
2. **OCR (Optical Character Recognition)** - Combinação de CNN + Sequence models
3. **Detecção de Objetos** - YOLO, VLM (Visual Language Models)
4. **Segmentação de Imagens** - Para extrair máscaras precisas
5. **Séries Temporais** - LSTMs, Transformers

---

## Recursos Adicionais

### Documentação Oficial

- [Vertex AI Hyperparameter Tuning](https://cloud.google.com/vertex-ai/docs/training/hyperparameter-tuning-overview)
- [Google Vizier Paper](https://ai.google/research/pubs/pub46180)
- [Keras Hub Documentation](https://keras.io/keras_hub/)
- [Keras Hub Presets (modelos disponíveis)](https://keras.io/keras_hub/presets/)
- [Transfer Learning Guide - Keras](https://keras.io/guides/transfer_learning/)
- [MediaPipe Documentation](https://developers.google.com/mediapipe)

### Papers e Artigos

- [MobileNetV3 Paper](https://arxiv.org/abs/1905.02244)
- [EfficientNet Paper](https://arxiv.org/abs/1905.11946)
- [Vision Transformer (ViT) Paper](https://arxiv.org/abs/2010.11929)
- [Bayesian Optimization for Hyperparameter Tuning](https://cloud.google.com/blog/products/gcp/hyperparameter-tuning-cloud-machine-learning-engine-using-bayesian-optimization)

### Tutoriais Práticos

- [Keras Hub Transfer Learning Tutorial](https://keras.io/examples/vision/image_classification_with_keras_hub/)
- [MediaPipe Model Maker Tutorial](https://developers.google.com/mediapipe/solutions/model_maker)
- [Vertex AI HPT Tutorial (oficial)](https://cloud.google.com/vertex-ai/docs/training/using-hyperparameter-tuning)

### Repositórios de Modelos

- **Keras Hub:** [keras.io/keras_hub](https://keras.io/keras_hub/)
- **Hugging Face:** [huggingface.co/models](https://huggingface.co/models)
- **TensorFlow Hub:** [tfhub.dev](https://tfhub.dev/)
- **Model Garden (Vertex AI):** Vertex AI Console → Model Garden

### Comandos Úteis

```bash
# Hyperparameter Tuning (gcloud)
gcloud ai hp-tuning-jobs create \
  --region=us-central1 \
  --display-name=JOB_NAME \
  --config=config.yaml \
  --max-trial-count=10 \
  --parallel-trial-count=2

# Listar jobs de HPT
gcloud ai hp-tuning-jobs list --region=us-central1

# Ver detalhes de um job
gcloud ai hp-tuning-jobs describe JOB_ID --region=us-central1

# Instalar dependências para HPT
pip install cloudml-hypertune

# Baixar modelo do Keras Hub (Python)
import keras_hub
backbone = keras_hub.models.Backbone.from_preset("mobilenet_v3_large_100_imagenet_21k")
```

---

## Debugging e Troubleshooting

### Problema 1: Métrica não reportada no HPT Job

**Sintoma:** HPT job roda, mas não aparece métrica no console

**Causas possíveis:**
- Nome da métrica no código ≠ nome em `metric_spec`
- Não instalou `cloudml-hypertune`
- Não chamou `hpt.report_hyperparameter_tuning_metric()`

**Diagnóstico:**
```bash
# Ver logs do trial
gcloud ai custom-jobs stream-logs JOB_ID --region=us-central1

# Procurar por erros com "hypertune"
```

**Solução:**
```python
# Verificar que os nomes são EXATAMENTE iguais

# No código:
hpt.report_hyperparameter_tuning_metric(
    hyperparameter_metric_tag="val_rmse",  # ← Este nome
    ...
)

# No HyperparameterTuningJob:
metric_spec={
    "val_rmse": "minimize",  # ← Deve ser IDÊNTICO
}
```

### Problema 2: Trials sempre aleatórios (Bayesian não funciona)

**Sintoma:** Todos os trials parecem aleatórios, performance não melhora

**Causa:** `parallel_trial_count` muito alto

**Solução:**
```python
# Reduzir parallel_trial_count
hpt_job = aiplatform.HyperparameterTuningJob(
    ...
    max_trial_count=10,
    parallel_trial_count=2,  # ← Não mais que 2-3 para Bayesian eficiente
)
```

### Problema 3: Transfer Learning não melhora performance

**Sintomas:**
- Accuracy do transfer learning ~igual ao baseline
- Val acc muito baixa (~50%)

**Causas possíveis:**
1. Esqueceu de adicionar `Rescaling(1.0/255)` → pixels em [0,255] ao invés de [0,1]
2. Backbone não foi carregado corretamente
3. Dataset muito diferente do ImageNet

**Diagnóstico:**
```python
# Verificar se backbone foi carregado
print(backbone.summary())  # Deve mostrar muitas camadas

# Verificar parâmetros
model.summary()
# Non-trainable params deve ser ~3M (MobileNet)
# Trainable params deve ser <10k (apenas classifier)

# Verificar se imagens estão normalizadas
for images, labels in train_ds.take(1):
    print("Min:", images.numpy().min())  # Deve ser ~0.0
    print("Max:", images.numpy().max())  # Deve ser ~1.0
```

**Solução:**
```python
# Garantir rescaling ANTES do backbone
model = keras.Sequential([
    keras.Input(shape=(224, 224, 3)),
    keras.layers.Rescaling(1.0/255),  # ← IMPORTANTE!
    backbone,
    ...
])
```

### Problema 4: Fine-tuning piora performance (Catastrophic Forgetting)

**Sintomas:**
- Transfer learning: val acc = 80%
- Fine-tuning: val acc = 60% (PIOR!)

**Causa:** Learning rate muito alto

**Solução:**
```python
# Usar learning rate MUITO baixo
optimizer = keras.optimizers.Adam(learning_rate=0.00001)  # ← 100x menor

# OU usar learning rate schedule
scheduler = keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=0.0,
    decay_steps=num_train_steps,
    warmup_target=0.0001,  # Máximo 0.0001, não 0.001
    warmup_steps=num_warmup_steps
)
```

### Problema 5: Fine-tuning overfitting severo

**Sintomas:**
- Train acc: 99%
- Val acc: 70%
- Gap muito grande

**Causas:**
- Dataset muito pequeno para fine-tuning
- Sem regularização suficiente

**Soluções:**
1. Adicionar/aumentar Dropout:
```python
keras.layers.Dropout(0.5)  # Aumentar de 0.2 para 0.5
```

2. Adicionar L2 regularization:
```python
keras.layers.Dense(
    num_classes,
    activation='softmax',
    kernel_regularizer=keras.regularizers.l2(0.001)  # ← Adicionar
)
```

3. Voltar para Transfer Learning (congelar backbone):
```python
backbone.trainable = False  # ← Congelar novamente
```

4. Data augmentation:
```python
data_augmentation = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),
    keras.layers.RandomRotation(0.1),
    keras.layers.RandomZoom(0.1),
])

model = keras.Sequential([
    keras.Input(shape=(224, 224, 3)),
    data_augmentation,  # ← Adicionar
    keras.layers.Rescaling(1.0/255),
    backbone,
    ...
])
```

### Problema 6: "Preset not found" ao carregar modelo do Keras Hub

**Sintoma:**
```python
backbone = keras_hub.models.Backbone.from_preset("mobilenet_v3...")
# ValueError: Unknown preset: mobilenet_v3...
```

**Causa:** Nome do preset incorreto ou versão do Keras Hub desatualizada

**Solução:**
```bash
# Atualizar Keras Hub
pip install --upgrade keras-hub

# Ver presets disponíveis
python -c "import keras_hub; print(keras_hub.models.Backbone.presets.keys())"

# Ou consultar documentação
# https://keras.io/keras_hub/presets/
```

### Problema 7: Memória insuficiente durante fine-tuning

**Sintoma:**
```
ResourceExhaustedError: OOM when allocating tensor
```

**Causas:**
- Batch size muito grande
- Modelo muito grande (backbone + classifier)
- GPU/RAM limitada

**Soluções:**
```python
# 1. Reduzir batch size
BATCH_SIZE = 16  # ao invés de 32 ou 64

# 2. Usar modelo menor
backbone = keras_hub.models.Backbone.from_preset(
    "mobilenet_v3_small_100_imagenet"  # Small ao invés de Large
)

# 3. Usar mixed precision (GPU)
keras.mixed_precision.set_global_policy('mixed_float16')

# 4. Gradient accumulation (simular batch size maior)
# (requer código customizado de training loop)
```

### Problema 8: Learning Rate Schedule não visível no gráfico

**Sintoma:** Gráfico de LR schedule aparece vazio ou erro

**Causa:** Número de steps calculado incorretamente

**Solução:**
```python
# Verificar cardinality do dataset
steps_per_epoch = tf.data.experimental.cardinality(train_ds).numpy()
print(f"Steps per epoch: {steps_per_epoch}")  # Deve ser > 0

# Se retornar -1 ou -2 (unknown), calcular manualmente
num_samples = len(list(pathlib.Path(data_dir).glob("*/*/*.jpg")))
steps_per_epoch = num_samples // BATCH_SIZE

num_train_steps = steps_per_epoch * epochs
num_warmup_steps = int(0.1 * num_train_steps)

# Plotar
import matplotlib.pyplot as plt
lr_values = [scheduler(step) for step in range(num_train_steps)]
plt.plot(lr_values)
plt.show()
```

### Problema 9: HPT Job muito lento (trials sequenciais)

**Sintoma:** Trials rodando um por vez, demora muito

**Causa:** `parallel_trial_count=1` (sequencial)

**Trade-off:**
- Sequential (parallel=1): Bayesian eficiente, mas lento
- Parallel (parallel>1): Mais rápido, mas menos eficiente

**Solução:**
```python
# Aumentar parallel_trial_count para 2-4
hpt_job = aiplatform.HyperparameterTuningJob(
    ...
    parallel_trial_count=3,  # ← 3 trials em paralelo
)

# OU usar Random Search ao invés de Bayesian
# (no gcloud command, adicionar: --algorithm=RANDOM)
```

### Problema 10: Resultados de Fine-tuning instáveis

**Sintoma:** A cada execução, val acc varia muito (70%, 85%, 65%...)

**Causas:**
- Inicialização aleatória dos pesos do classifier
- Learning rate schedule inconsistente
- Dataset muito pequeno

**Soluções:**
```python
# 1. Fixar random seed
import numpy as np
import tensorflow as tf
import random

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# 2. Usar validation_split com seed fixo
train_ds, eval_ds = keras.utils.image_dataset_from_directory(
    directory,
    validation_split=0.2,
    subset="both",
    seed=SEED,  # ← Fixar seed
    ...
)

# 3. Treinar múltiplas vezes e pegar média
results = []
for i in range(5):
    model = build_model()  # Reconstruir modelo
    history = model.fit(...)
    results.append(history.history['val_accuracy'][-1])

print(f"Mean val acc: {np.mean(results):.2f} ± {np.std(results):.2f}")
```

---

## Observações Finais

### Progressão de Aprendizado em Visão Computacional

```
Dia 4: Fundamentos de CNNs
    → Linear Model (90%)
    → DNN (97%)
    → Simple CNN (99%) ← Implementado do zero

Dia 5: Transfer Learning e Fine-tuning
    → Transfer Learning (80% com poucos dados)
    → Fine-tuning (88% com LR schedule)
    → MediaPipe (deploy em edge)

Próximos Dias:
    → Object Detection (YOLO, Faster R-CNN)
    → Image Segmentation (U-Net, Mask R-CNN)
    → Vision Transformers (ViT)
```

### Quando Usar Cada Abordagem

**Training from Scratch:**
- ✅ Dataset enorme (>1M imagens)
- ✅ Domínio muito específico (ex: imagens médicas raras)
- ✅ Recursos computacionais ilimitados
- ❌ Dataset pequeno
- ❌ Prazo apertado

**Transfer Learning (Frozen Backbone):**
- ✅ Dataset pequeno (<10k imagens)
- ✅ Imagens similares ao ImageNet (objetos do dia a dia)
- ✅ Recursos limitados
- ✅ Prazo apertado
- ❌ Imagens muito diferentes do ImageNet

**Fine-tuning:**
- ✅ Dataset médio (10k-100k imagens)
- ✅ Quer maximizar performance
- ✅ Tem tempo para experimentos
- ✅ Domínio específico mas relacionado ao ImageNet
- ❌ Dataset muito pequeno (risco de overfitting)

### Boas Práticas de Hyperparameter Tuning

1. **Começar com poucos trials** (max_trial_count=5) para testar configuração
2. **Usar Bayesian Optimization** por padrão (mais eficiente)
3. **Paralelizar moderadamente** (parallel_trial_count=2-3)
4. **Monitorar métricas** desde o início (verificar se estão sendo reportadas)
5. **Definir ranges razoáveis** (não muito amplos, baseados em experiência)
6. **Escala logarítmica para LR** (valores pequenos são muito diferentes)
7. **Guardar resultados** de todos os trials para análise posterior

### Estratégia Recomendada para Projeto Real

```
Fase 1: Baseline (1 dia)
    → Treinar simple CNN do zero
    → Estabelecer accuracy baseline (~50-70%)

Fase 2: Transfer Learning (1 dia)
    → Testar múltiplos backbones (MobileNet, ResNet, EfficientNet)
    → Congelar backbone, treinar apenas classifier
    → Escolher melhor modelo (~75-85%)

Fase 3: Fine-tuning (2-3 dias)
    → Descongelar backbone do melhor modelo
    → Experimentar learning rate schedules
    → Aplicar data augmentation
    → Atingir melhor performance (~85-95%)

Fase 4: Hyperparameter Tuning (2-3 dias)
    → Automatizar busca com Vertex AI Vizier
    → Encontrar hiperparâmetros ótimos
    → Retreinar modelo final

Fase 5: Deploy (1-2 dias)
    → Exportar para formato apropriado (SavedModel, TFLite)
    → Testar em ambiente de produção
    → Monitorar performance
```

---

**Nota:** Este resumo cobre aproximadamente 4 horas de conteúdo do dia 5, completando os tópicos de Hyperparameter Tuning e aprofundando em Transfer Learning e Fine-tuning.
