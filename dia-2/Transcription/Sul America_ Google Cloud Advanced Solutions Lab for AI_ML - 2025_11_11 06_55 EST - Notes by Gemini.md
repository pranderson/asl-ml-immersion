# 📝 Anotações

11 de nov. de 2025

## Sul America: Google Cloud Advanced Solutions Lab for AI/ML

Convidados [Concepcion Diaz](mailto:condiaz@google.com) [Oleksandr Saienko](mailto:osaienko@google.com) [Daniela Kwaks](mailto:dkwaks@google.com) [ASL Operations](mailto:asl-operations@google.com) [Danilo Jose de Castro Junior](mailto:danilo.junior@sulamerica.com.br) [Fabio Andreotti](mailto:fandreotti@google.com) [alexandre.neto@sulamerica.com.br](mailto:alexandre.neto@sulamerica.com.br) [allan.barbosa@sulamerica.com.br](mailto:allan.barbosa@sulamerica.com.br) [anderson.valerio@sulamerica.com.br](mailto:anderson.valerio@sulamerica.com.br) [felipe.barbosa@sulamerica.com.br](mailto:felipe.barbosa@sulamerica.com.br) [Hercules Guidone Junior](mailto:hercules.guidone@sulamerica.com.br) [luan.jesus@sulamerica.com.br](mailto:luan.jesus@sulamerica.com.br) [Matheus Azevedo Barbosa](mailto:matheus.barbosa@sulamerica.com.br) [rodrigo.perlin@sulamerica.com.br](mailto:rodrigo.perlin@sulamerica.com.br) [silvia.gomes@sulamerica.com.br](mailto:silvia.gomes@sulamerica.com.br) [pedro.abrantes@sulamerica.com.br](mailto:pedro.abrantes@sulamerica.com.br) [Sulamerica | ASL | \[v AMER - 25 - 003\]](mailto:vamer.25.003@asl.apps-eval.com) [herbert.murano@sulamerica.com.br](mailto:herbert.murano@sulamerica.com.br) ~~[Wanja Hvorov](mailto:wanjah@google.com)~~ ~~[Miriam Ramos](mailto:miriamramos@google.com)~~

Anexos [Sul America: Google Cloud Advanced Solutions Lab for AI/ML](https://www.google.com/calendar/event?eid=MGN1cDQ4Y201bHU2dG1pdGdobnUxNDVncThfMjAyNTExMTFUMTIwMDAwWiBrbWFuZnJlZG9uaWFAZ29vZ2xlLmNvbQ) 

Registros da reunião [Transcrição](?tab=t.r905wfinma05) 

### Resumo

Matheus Barbosa teve um problema de conexão com o cluster que foi resolvido com o auxílio de Concepcion Diaz, que o orientou a verificar o usuário e o *runtime*. Concepcion Diaz revisou conceitos de redes neurais, treinamento por *gradient descent*, e explicou a regressão logística para classificação binária, incluindo a função *Sigmoid*, a função de perda *Cross Entropy Loss* e a importância da matriz de confusão e otimização de métricas em cenários desbalanceados.  
O grupo trabalhou em exemplos práticos de classificação binária (diabetes), onde houve *overfitting*, e multiclasse (Fashion MNIST), utilizando a arquitetura sequencial com *Softmax* e a API Functional do Keras para arquiteturas mais complexas como *Wide and Deep*. Concepcion Diaz também demonstrou como salvar e carregar modelos, usar *callbacks* (*ModelCheckpoint*, *EarlyStopping*, *TensorBoard*) e introduziu a *Dataset API* para otimização de *pipelines* de dados em escala, incluindo *prefetch* e transformações paralelas.  
Silvia Claudino Martins Gomes, Danilo Castro, Anderson Valerio da Silva e Herbert tiveram dificuldades com o acesso ao *chat*, que foi resolvido com a ajuda de Anderson Valerio da Silva; Luan Jesus questionou sobre a normalização dos pixels, que Concepcion Diaz esclareceu ser para acelerar o aprendizado, e Concepcion Diaz detalhou os planos futuros, que incluem Engenharia de Características e a utilização do Vertex AI para treinamento e implantação em escala, o que exigirá familiaridade com Docker.

### Detalhes

*Tamanho das anotações: Padrão*

* **Suporte Técnico e Conexão** Matheus Barbosa teve um problema para conectar seu notebook ao cluster no dia anterior. Concepcion Diaz o ajudou a resolver o problema, solicitando que verificasse se estava logado com o usuário correto no Collab Enterprise e garantindo que o tempo de execução (runtime) estivesse conectado, o que resolveu o problema de conexão ([00:00:00](#00:00:00)).

* **Revisão de Redes Neurais e Treinamento** Concepcion Diaz revisou conceitos básicos de redes neurais, incluindo a camada de entrada (que não tem neurônios), as camadas ocultas (com função de ativação ReLU) e a camada de saída ([00:04:55](#00:04:55)) ([00:08:53](#00:08:53)). Ela também recapitulou o treinamento por *gradient descent*, que utiliza *forward pass* para calcular a previsão e *backpropagation* para atualizar os pesos, minimizando a função de perda. O conjunto de dados é dividido em treino, validação e teste, e um *epoch* é uma passagem completa por todos os exemplos de treino ([00:07:04](#00:07:04)).

* **Regressão Logística para Classificação Binária** Concepcion Diaz explicou que a regressão logística é usada para problemas de classificação binária (duas classes). Nesses casos, a camada de saída tem um único neurônio com a função de ativação *Sigmoid*, que garante que a saída seja um valor entre zero e um, interpretado como uma probabilidade ([00:08:53](#00:08:53)). A função de perda usada para a classificação é a *Cross Entropy Loss*, que penaliza mais severamente previsões incorretas em comparação com o *Mean Square Error* usado para regressão ([00:10:53](#00:10:53)).

* **Limiar de Decisão e Métricas de Classificação** A saída da rede neural para classificação binária é um valor de probabilidade entre 0 e 1, e é necessário definir um limiar (*threshold*), geralmente 0.5, para tomar a decisão binária (exemplo: aprovar ou não um empréstimo) ([00:14:56](#00:14:56)). Concepcion Diaz destacou a diferença entre *loss function* (usada para otimizar o treinamento) e *metrics* (usadas para avaliar o modelo em termos de negócios, como acurácia, precisão, *recall* e F1) ([00:17:01](#00:17:01)).

* **Matriz de Confusão e Otimização de Métricas** A matriz de confusão é crucial para avaliar modelos de classificação, diferenciando a realidade (rótulos) das previsões do modelo ([00:18:55](#00:18:55)). Concepcion Diaz discutiu as métricas de desempenho em cenários de dados desbalanceados, onde a acurácia pode não ser suficiente ([00:21:02](#00:21:02)). Ela explicou que a otimização de *precision* ou *recall* depende do caso de uso de negócios e qual tipo de erro (*false positive* ou *false negative*) é mais crítico de ser minimizado. No exemplo de diagnóstico de câncer, a minimização de *false negatives* (o modelo diz que está seguro, mas a pessoa tem câncer) é mais importante, o que requer maximizar o *recall* ([00:22:54](#00:22:54)).

* **Exemplo Prático de Classificação Binária (Diabetes)** O grupo começou a trabalhar em um problema prático de classificação binária usando o conjunto de dados Pima Indian Diabetes, que contém informações médicas para prever a diabetes ([00:26:44](#00:26:44)). Concepcion Diaz mostrou como inspecionar o conjunto de dados, verificar o balanceamento (que se mostrou desbalanceado) e analisar a correlação das características ([00:29:13](#00:29:13)).

* **Arquitetura do Modelo e Overfitting em Classificação Binária** Concepcion Diaz demonstrou a arquitetura da rede neural sequencial para o problema de diabetes, com uma camada de entrada de oito características e uma camada de saída com um único neurônio e função *Sigmoid* ([00:34:52](#00:34:52)). Ao compilar o modelo, foi usado o otimizador *Adam*, a perda *Binary Crossentropy* e a métrica *Accuracy*. O treinamento inicial, sem um conjunto de validação, resultou em 100% de acurácia no conjunto de treino, indicando claramente *overfitting* devido ao conjunto de dados ser pequeno e ter muitas épocas ([00:39:11](#00:39:11)). Ao avaliar o modelo no conjunto de teste, o desempenho foi muito ruim, confirmando o *overfitting* ([00:41:32](#00:41:32)).

* **Classificação Multiclasse e Funções de Ativação** Concepcion Diaz introduziu a classificação multiclasse, onde a saída pode pertencer a mais de duas classes. Para classes mutuamente exclusivas (exemplo: uma imagem só pode ser um animal), o número de neurônios na camada de saída é igual ao número de classes, e a função de ativação é *Softmax*, garantindo que a soma das probabilidades seja igual a um ([00:44:05](#00:44:05)). Para classes não mutuamente exclusivas (exemplo: uma imagem pode ter múltiplos animais), cada neurônio de saída usa a função *Sigmoid*, e é necessário um limiar para cada classe ([00:47:32](#00:47:32)). A escolha da função de perda depende se os rótulos estão codificados como inteiros (*Sparse Categorical Crossentropy*) ou *one-hot encoded* (*Categorical Crossentropy*) ([00:51:57](#00:51:57)).

* **Exemplo Prático de Classificação Multiclasse (Fashion MNIST)** O grupo começou a carregar o notebook para resolver um problema de classificação multiclasse usando o conjunto de dados Fashion MNIST, que consiste em imagens de 10 categorias diferentes de roupas. Concepcion Diaz mencionou que este conjunto de dados está disponível nas bibliotecas TensorFlow/Keras e, como se trata de imagens 28x28, a entrada deve ser transformada em um vetor de 784 números para a ANN tradicional ([00:51:57](#00:51:57)). Houve um problema na tentativa de Silvia Claudino Martins Gomes de acessar o notebook, pois ela estava tendo dificuldades para acessar o *chat* do grupo ([00:54:43](#00:54:43)).

* **Problemas de acesso a e-mail e chat** Silvia Claudino Martins Gomes perguntou sobre onde os emails estavam sendo recebidos e Danilo Castro e Anderson Valerio da Silva ajudaram a ela e a Herbert a acessar o chat ([00:58:07](#00:58:07)). Anderson Valerio da Silva enviou um link direto para o Teams de Silvia Claudino Martins Gomes, o que resolveu o problema de acesso ([00:59:23](#00:59:23)).

* **Preparação do conjunto de dados** Concepcion Diaz explicou que o conjunto de dados carregado contém 70.000 imagens, sendo 60.000 para treinamento e 10.000 para teste ([00:59:23](#00:59:23)). Eles destacaram a necessidade de criar um conjunto de validação, separando 5.000 exemplos do conjunto de treinamento, resultando em 55.000 para treinamento e 5.000 para validação ([01:01:58](#01:01:58)). Concepcion Diaz também mencionou a normalização dos valores de pixel, dividindo por 255 ([01:04:05](#01:04:05)).

* **Modelagem e Arquitetura Sequencial** Concepcion Diaz apresentou a criação de um modelo usando a API Sequential, começando com uma camada *Flatten* para transformar a entrada bidimensional (28x28 pixels) em um vetor de 784 números ([01:06:23](#01:06:23)). Eles conectaram isso a duas camadas *Dense* com 300 e 100 neurônios, respectivamente, e a camada de saída tinha 10 neurônios com ativação *softmax*. Luan Jesus perguntou se a divisão por 255 reduzia a escala da imagem, e Concepcion Diaz esclareceu que era apenas para normalizar os pixels, o que acelera o aprendizado ([01:08:59](#01:08:59)).

* **Treinamento e Avaliação do Modelo** O modelo foi compilado e treinado por 30 épocas usando dados de treinamento e validação ([01:08:59](#01:08:59)). Concepcion Diaz observou que, embora o sinal de *overfitting* não fosse claro, o *validation loss* começou a estabilizar em um determinado ponto ([01:11:37](#01:11:37)). A acurácia do modelo nos dados de teste, que o modelo nunca havia visto, foi de aproximadamente 87%, semelhante à acurácia do treinamento de 91% ([01:15:54](#01:15:54)).

* **Previsão e Saída do Modelo** Ao prever com exemplos de teste, o resultado de Concepcion Diaz foi um vetor de 10 neurônios, onde a soma das probabilidades era igual a um, indicando a probabilidade de pertencer a cada uma das 10 classes. Eles explicaram o uso de *AR max* para obter o índice do valor de maior probabilidade, mapeando-o para o nome da classe ([01:15:54](#01:15:54)). O modelo funcionou perfeitamente nos três exemplos testados, fazendo as previsões corretas ([01:18:05](#01:18:05)).

* **Introdução à API Funcional** Após uma pausa, Concepcion Diaz introduziu a API Functional do Keras como uma alternativa à API Sequential, necessária quando se tem múltiplos conjuntos de dados de entrada, caminhos de camadas diferentes para diferentes entradas, ou múltiplos *outputs* ([01:18:05](#01:18:05)). A principal diferença é que na API Functional, as camadas são definidas primeiro, e o modelo é definido depois, especificando quais camadas são de entrada e saída ([01:40:53](#01:40:53)).

* **Conectando Camadas na API Funcional** Concepcion Diaz detalhou que as conexões entre as camadas na API Functional são estabelecidas passando a camada anterior como um argumento da função que define a nova camada, ilustrando como criar um modelo com duas entradas e dois *outputs* ([01:43:28](#01:43:28)). Eles demonstraram como diferentes caminhos de camadas podem ser mesclados usando uma camada *Concatenate* ([01:45:28](#01:45:28)).

* **Arquitetura Wide and Deep** Concepcion Diaz descreveu as arquiteturas *Wide and Deep*, um cenário comum para a API Functional, projetado para combinar a capacidade de generalização de redes neurais profundas (*Deep*) com a capacidade de memorização de modelos de regressão linear (*Wide*) ([01:51:58](#01:51:58)). Eles explicaram que o modelo *Deep* usa camadas densas e ocultas, enquanto o modelo *Wide* conecta as entradas diretamente à saída, permitindo o melhor dos dois mundos ([01:53:56](#01:53:56)).

* **Combinação de Modelos (Deep & Wide)** Concepcion Diaz explicou a combinação dos modelos "Deep" e "Wide" para obter ambos os benefícios. Eles detalharam que recursos numéricos (com significado matemático) são passados pela parte "Deep" (redes neurais densas) do modelo, enquanto recursos categóricos (normalmente usando codificação one-hot) são passados pela parte "Wide" (regressão linear). A combinação final dos resultados visa gerar previsões em cenários e casos de uso específicos ([01:55:45](#01:55:45)).

* **Demonstração de APIs Keras (Sequential e Functional)** Concepcion Diaz compartilhou um notebook para resumir o que foi visto sobre as APIs Sequential e Functional do Keras, usando o conjunto de dados Fashion MNIST ([01:55:45](#01:55:45)). A discussão começou com o cenário resolvido usando a API Sequential, observando-se que a predição foi clara após o treinamento, embora o modelo básico só tenha sido treinado por cinco épocas, o que resultou em saídas menos definidas do que 30 épocas ([02:01:59](#02:01:59)). Concepcion Diaz demonstrou então a criação do mesmo modelo usando a API Functional, definindo a entrada, as camadas intermediárias (achatamento e densa) e a camada de saída ([02:03:36](#02:03:36)). Anderson Valerio da Silva acompanhou a discussão ([01:58:33](#01:58:33)).

* **Salvamento e Carregamento de Modelos** Concepcion Diaz explicou a importância de salvar um modelo treinado, uma vez que os parâmetros do modelo são treinados na memória e são perdidos se o notebook ou a máquina for reiniciada. Eles mostraram como salvar um \`model\_3\` treinado, serializando todos os milhares de parâmetros treinados em um formato exportável, e então como carregar o modelo salvo para predições. O salvamento pode ser feito localmente ou em um caminho remoto, como um bucket do Google Cloud Storage ([02:05:27](#02:05:27)).

* **Utilização de Callbacks (Checkpoint e Early Stopping)** Concepcion Diaz introduziu os callbacks, que podem ser passados como uma lista durante o treinamento do modelo. Eles demonstraram o \`ModelCheckpoint\` callback, que salva os pesos do modelo a cada época e pode sobrescrevê-los para garantir que o treinamento possa ser continuado a partir do último ponto de controle em caso de problemas ([02:07:34](#02:07:34)). O \`EarlyStopping\` callback também foi implementado, projetado para interromper o treinamento automaticamente se for detectado overfitting, usando um parâmetro de paciência para dar ao sistema algumas rodadas antes de parar ([02:17:11](#02:17:11)).

* **Callback TensorBoard para Visualização de Treinamento** Concepcion Diaz apresentou o callback TensorBoard, uma ferramenta gráfica para visualizar o processo de treinamento e comparar implementações de modelos. Para usar o TensorBoard, é necessário criar um diretório para salvar metadados durante o treinamento ([02:19:34](#02:19:34)). Eles explicaram a importância de criar um diretório independente para cada execução, anexando um timestamp, para permitir a comparação entre diferentes execuções ([02:22:05](#02:22:05)).

* **Lançamento e Comparação de Execuções do TensorBoard** Concepcion Diaz demonstrou como lançar uma instância do TensorBoard diretamente dentro do notebook usando um comando mágico, eliminando a necessidade de um terminal externo. Eles mostraram como o TensorBoard é configurado para acessar a pasta de metadados para gerar gráficos das métricas de treinamento e validação ([02:24:26](#02:24:26)). Posteriormente, eles criaram uma nova execução com uma arquitetura de modelo diferente (aumentando o número de neurônios nas camadas ocultas) para demonstrar a capacidade do TensorBoard de comparar várias execuções e visualizar ambos os conjuntos de gráficos simultaneamente ([02:27:02](#02:27:02)).

* **Introdução à Dataset API para Treinamento em Escala** Concepcion Diaz destacou que o treinamento com grandes volumes de dados requer pipelines de dados de entrada eficientes usando a Dataset API. Eles explicaram que essa API permite a criação de pipelines eficientes para lidar com grandes quantidades de dados que não cabem na memória ([02:31:17](#02:31:17)). A Dataset API é essencial para manipulação eficiente de dados, uso otimizado de hardware (separando o pré-processamento da CPU do treinamento da GPU), e funciona como um sistema ETL (Extrair, Transformar e Carregar) ([02:33:57](#02:33:57)).

* **Otimização do Pipeline de Dados: Pipelinamento de Software** Concepcion Diaz explicou que a ineficiência ocorre quando a CPU e a GPU esperam uma pela outra (a CPU espera que a GPU treine e a GPU espera que a CPU prepare o próximo lote). Para resolver isso, eles introduziram o conceito de *pipelinamento de software* usando a função \`prefetch\` da Dataset API, que permite que a CPU prepare o próximo lote de dados enquanto a GPU treina ([02:39:49](#02:39:49)). Concepcion Diaz recomendou usar o parâmetro \`autotune\` para que o sistema encontre automaticamente o melhor valor para o buffer de prefetch, otimizando o uso de recursos ([02:42:00](#02:42:00)).

* **Otimização do Pipeline de Dados: Transformações e Extração Paralelas** Concepcion Diaz descreveu como as transformações de dados, realizadas pela CPU, podem ser sequenciais por padrão. Eles apresentaram a *transformação paralela*, que modifica o CPU para realizar algumas transformações em paralelo, tornando-as mais rápidas, e o parâmetro \`num\_parallel\_calls\` também pode ser configurado com \`autotune\` para encontrar o melhor valor ([02:42:00](#02:42:00)). Eles também introduziram a *extração paralela* para a leitura de grandes conjuntos de dados divididos em vários arquivos, permitindo a leitura multithread de diferentes arquivos de entrada simultaneamente, o que é implementado com a função \`interleave\` e o \`autotune\` ([02:44:05](#02:44:05)).

* **Próximos Passos: Exercício Prático com Dataset API** Concepcion Diaz concluiu a discussão oferecendo um breve intervalo e indicando o próximo laboratório sobre a Dataset API. O exercício prático envolverá a criação de um Dataset API a partir de dados na memória e a leitura a partir do disco, com Concepcion Diaz dedicando 25 minutos para o exercício autônomo antes de revisar a solução ([02:47:59](#02:47:59)).

* **Otimização de Carregamento e Processamento de Dados com o Dataset API** Concepcion Diaz iniciou a discussão sobre como otimizar o carregamento e o processamento de dados usando o Dataset API, o qual pode ser usado com dados em memória e dados lidos do disco. Concepcion Diaz destacou que o TF data funciona com outros frameworks como JAX e PyTorch, além do TensorFlow. O sistema retorna um lote de exemplos, onde cada exemplo é um dicionário contendo as características (inputs) e o rótulo (output), no formato de características e rótulo ([02:53:43](#02:53:43)).

* **Criação de Dataset em Memória e Parâmetros** Concepcion Diaz demonstrou a criação de um dataset simples em memória, utilizando \`from transfer for slides\` do Dataset API, onde os dados são combinados em lotes de exemplos (input, output) ([03:21:22](#03:21:22)). Eles explicaram que é possível especificar o tamanho do lote (\`batch size\`) e o número de épocas, onde uma época representa uma passagem por todo o dataset. A opção \`drop reminder equal true\` garante que lotes incompletos no final da iteração sejam descartados ([03:23:29](#03:23:29)).

* **Leitura de Dados do Disco e Transformações** Concepcion Diaz abordou o cenário de produção, onde os dados são lidos do disco (por exemplo, arquivos CSV) e transformados em arquivos de dataset. O Dataset API cria um iterador que extrai lotes de exemplos para o treinamento ([03:25:29](#03:25:29)). Eles explicaram que o input dos dados lidos é expresso como um dicionário com o nome da característica e o valor para cada característica, e é necessário realizar transformações para formatar os dados como tuplas de características e rótulo para o treinamento ([03:27:21](#03:27:21)).

* **Embaralhamento (Shuffling) e Otimização de Performance** Concepcion Diaz explicou a necessidade de embaralhar (shuffling) os exemplos de dados durante o treinamento para evitar o processamento em ordem, o que é feito com a função \`suffeline\` ([03:29:50](#03:29:50)). Eles mostraram como usar a mesma função para treinamento (com shuffling) e validação (sem shuffling). Concepcion Diaz também mencionou a capacidade de usar funcionalidades como pipelining de software, leituras paralelas e transformações paralelas para melhorar a performance do Dataset API, exemplificando o uso do argumento \`number of parallel calls\` com \`autotune\` para executar transformações pesadas em paralelo ([03:32:21](#03:32:21)).

* **Resumo e Próximos Passos** Concepcion Diaz resumiu o trabalho com o Dataset API, reforçando que ele realiza um trabalho ETL (Extrair, Transformar, Carregar) e que os dados carregados na GPU estão sempre no formato de lote de características e rótulos ([03:42:28](#03:42:28)). Eles mencionaram que a equipe Keras está desenvolvendo uma nova biblioteca para tornar os *pipelines* de dados mais intuitivos. Olhando para o futuro, Concepcion Diaz informou que o próximo tópico será Engenharia de Características usando as camadas de pré-processamento Keras, incluindo normalização, one-hot encoding, feature cross e camadas de embedding ([03:37:15](#03:37:15)) ([03:45:17](#03:45:17)).

* **Treinamento e Implantação em Escala com Vertex AI** Concepcion Diaz detalhou os planos para utilizar o Vertex AI para treinamento e previsão em escala na nuvem, destacando que é obrigatório que o código de treinamento esteja em um contêiner (Docker) antes de submeter os trabalhos. Eles planejam abordar o Docker brevemente para familiarizar os participantes com contêineres. O processo no Vertex AI envolverá o salvamento do modelo treinado em um bucket do Google Cloud Storage e, em seguida, a implantação desse modelo em um endpoint usando o serviço Vertex AI Prediction ([03:47:42](#03:47:42)).

* **Recapitulação de Conceitos de Redes Neurais** Concepcion Diaz fez uma recapitulação dos tópicos já abordados, incluindo a criação de redes neurais com as APIs Sequential e Functional do Keras, e a resolução de problemas de regressão linear, classificação binária e classificação multiclasse. Eles revisaram as funções de perda apropriadas (Mean Squared Error para regressão, Categorical Crossentropy para classificação), funções de ativação (linear, sigmoid, softmax) e o uso de callbacks como checkpoint, early stopping e TensorBoard ([03:39:27](#03:39:27)).

### Próximas etapas sugeridas

- [ ] Alexandre Neto deve abrir o notebook chamado final concita fashion emnist multiclass e se conectar ao runtime para o problema de classificação multiclasse.  
- [ ] Silvia Claudino Martins Gomes deve aceitar o convite enviado para o seu e-mail ASL para ter acesso ao chat e aos notebooks.  
- [ ] Concepcion Diaz will começar a ver o \`feature engineering\` amanhã, usando as camadas de pré-processamento \`keras\` e discutindo \`feature cross\` e camadas de \`embedding\`.  
- [ ] Concepcion Diaz irá falar sobre o \`vertex AI\` após terminar a parte de \`feature engineering\`.  
- [ ] Concepcion Diaz irá explicar como treinar em escala usando o \`vertex AI training service\` e fazer o deploy na nuvem usando o \`vertex AI prediction service\`.  
- [ ] Concepcion Diaz irá cobrir uma breve introdução ao docker e como trabalhar com contêineres, pois é obrigatório ter o código de treinamento dentro de um contêiner antes de enviar o trabalho de treinamento e previsão.

*Revise as anotações do Gemini para checar se estão corretas. [Confira dicas e saiba como o Gemini faz anotações](https://support.google.com/meet/answer/14754931)*

*Please submit bugs via [buganizer](https://b.corp.google.com/issues/new?component=1419801&template=1877548&customFields=1362289%3AKD7hxdI3eyElkPHbkTeJDxIYOAIIigIgABgFCA&customFields=1464251%3Astandard) and provide feedback via a [breve pesquisa.](http://go/tnfm-feedback-form?confid=KD7hxdI3eyElkPHbkTeJDxIYOAIIigIgABgFCA&detailid=standard) Either link will grant you a shiny Moma badge.*

# 📖 Transcrição

11 de nov. de 2025

## Sul America: Google Cloud Advanced Solutions Lab for AI/ML \- Transcrição

### 00:00:00 {#00:00:00}

   
**Concepcion Diaz:** Good evening. Good morning for you.  
**Matheus Barbosa:** Good morning.  
**Rodrigo Perlin:** Hello.  
**Anderson Valerio da Silva:** Morning.  
**Silvia Claudino Martins Gomes:** Good morning.  
**Concepcion Diaz:** So, let's give five more minutes for the rest of the people to join and then let's start.  
**Danilo Jose de Castro Junior:** Morning.  
**Concepcion Diaz:** Morning.  
**Anderson Valerio da Silva:** Sir  
**Luan Jesus:** Hello. Good morning.  
**Concepcion Diaz:** Good morning.  
**Luan Jesus:** M.  
**Oleksandr Saienko:** Oh.  
**Concepcion Diaz:** Hello. I will give two more minutes and we will start. Good morning, Ole.  
**Oleksandr Saienko:** Morin.  
**Matheus Barbosa:** Can you help me while we while we wait?  
**Concepcion Diaz:** S No  
**Matheus Barbosa:** Eh, yesterday I had a problem connecting to my my notebook to the cluster. I don't know how can I say it but I had the problem in this connection. I tried but it never connected. So it was always it was always saying trying to reconnect never connecting.  
**Concepcion Diaz:** give me one second you are in the correct project  
**Matheus Barbosa:** know if I I should do anything in the settings or anything like that.  
**Concepcion Diaz:** so go one second to call enterprise.  
**Matheus Barbosa:** I'm sorry.  
**Concepcion Diaz:** go to the collab enterprise. Eh, yes click there.  
   
 

### 00:04:55 {#00:04:55}

   
**Matheus Barbosa:** here.  
**Concepcion Diaz:** And I want to be sure that you are log click on the M. I want to see the user that you are using.  
**Matheus Barbosa:** Mhm.  
**Concepcion Diaz:** Okay, you are using the correct user. So, never was connected.  
**Matheus Barbosa:** Yes, I I even try to see the the settings. I try to check the run time and it was Mhm.  
**Concepcion Diaz:** Yeah. No, and if you click create new run time. Okay. And click connect.  
**Matheus Barbosa:** connect. Ok. I tried to yesterday was showing that one that we created.  
**Concepcion Diaz:** Ja. So it seems that now work.  
**Matheus Barbosa:** I keep an ok.  
**Concepcion Diaz:** So you need to wait you need to wait like run time one second because I think now it will work. Perfect. Now you have it. Perfect. Thank you.  
**Matheus Barbosa:** Thank you very much.  
**Concepcion Diaz:** So let me share my screen. Cool. So yesterday we start to have fun talking about neural networks. We mention the basic concepts about neural networks. We mention the fact that we have the input layer that is not composed by neurons. only how we pass the input examples and working with an are one dimensional vectors then we have the different hidden layers with different neurons and in the hidden layers we used to have in each of the neurons at as activation function and then we have the output layer that depends on which kind of scenario we will be playing with we will have different kind of neurons in the output layer and we will have kind of activation  
   
 

### 00:07:04 {#00:07:04}

   
**Concepcion Diaz:** function we just work with a linear regression problem in which in the output layer we only have one unit neuron and the activation function was linear that means don't do anything also yesterday we talk about the fact about  
**Danilo Castro:** Ah.  
**Concepcion Diaz:** how these neural networks are trained and we talk about the gradient descent and the process of fit forward pass and badw propagation and we talk about that we pass input bat size of examples we calculate the predicted value we compare with the real value this is the loss function and in the bathw propagation we will update the weights to minimize the loss while we are repeating this process during multiple interactions also we mention the concept of that when we have a data set we will divide into training and validation but both of them will be used in the experimentation phase. And then we need to have another set that will be the test. And also we mention the fact that when we have the training set when we pass across all the training examples in the training data set this is what is call an epoc. So what we will be doing is taking bad size of examples every time to perform the fit forward pass and propagation to update the weights. So we already mentioned that we will be working with the sequential API and we see that how we create the model is we just specify that we want to use the sequential API and we can define the code in two different ways.  
   
 

### 00:08:53 {#00:08:53}

   
**Concepcion Diaz:** I can create here a list and here add all the different layers or I can create the object and then start to add all the different layers.  
**Matheus Barbosa:** Okay.  
**Concepcion Diaz:** So we already seen that in the input layer we need to specify the shape of the input data that here will be a value comma because one vector and when we are working with the hidden layers and the output layers all of them are dense layers in which we need to specify the number of neurons and when we are working at the hidden layer activation function will be rel and as I mention in the output layer depends on which kind of scenario will be one or another. So we already have seen a regression problem to predict a continuous number. We will start to see now a logistic regression problem in which the output can only belong to one of two different possible classes. When we are working with logistic regression is to solve binary classification problems. In this case the output layer will be again in the same way as linear regression will be composed of only one unique neuron. But the activation function that we will have in this output neuron is this activation function. This activation function is called sigmoid. And if we plot this activation function we will see that the property of the sigmoid activation function is that always independently of the range of the input data the output always will be a value between zer and one and the good point of this output is that we can consider this output as a probability output that is we can define this value as a probability to belong to class zero or class one.  
   
 

### 00:10:53 {#00:10:53}

   
**Concepcion Diaz:** And if we think about which is the expression of this function, this is the sigmoid function. So what's happen because what we will receive as input of this function will be the output from the neuron will be for sure all the previous input data multiplied by a width plus a bias. So this is why we have this expression. So you can see that this was the output of the linear model but we put this output over this function. So this is why we will have always the output between zer and one. And as I said we will always consider this output as a probability to belong to one class or another. And also we saw that when we are training a neural network when we do the fit for warp we don't modify the weights but we do the fit for pass to predict with the actual weights and compare with the actual value to define a loss function and then in the badw we update the weights to minimize this loss function what is happening is that when we are working with a regression problem we function mean square error but when we are working with classification classification problems we don't want to use mean square error as the l function that we want to minimize using gradient what we will use is another function that is this that is the cross entropy losos this is the loss function that we want to use to measure the difference between the predicted values and the real values and this is the loss that we will make the derivative of the loss per each of the weights to update each of the different weights.  
   
 

### 00:12:57

   
**Concepcion Diaz:** So imagine that you see this horrible function that is this cross entropy loss. If we think about the problem that we are focusing now that is a binary classification in a binary classification you can only belong to two possible classes class zero and class one. So because we mention that y is the label the reality the reality can be or zero or one and the predicted values will be y. So if I want to plot this function if we go to the scenarios in which the real label was zero you see that this term will disappear and we only have this term if I plot this we will have the blue line and if we see this blue line that is this function when The target is zero what is happening is when we are predicting values very near to the real value the loss is very small but when we are super grown because our predicted value is very near to the opposite class you see that the error grows in an exponential way. So this is why we want to use this kind of functions because penalize harder if you are very close to the grown selection. So this function penalize much harder than mean square error when you are very near to the grown prediction. And in the same way if we think about when the reality the label is one this term will disappear and we will have only this term. If I plot this log loss function I will have this green line.  
   
 

### 00:14:56 {#00:14:56}

   
**Concepcion Diaz:** So again when I am pretty sure of the correct class the loss is super small but when I am pretty sure of the incorrect class the laws grow in an exponential way. This is why the loss function that we are using by gradient descent is this cross entropyos and remember that as I mention because the last output layer always will be composed of one unique neuron that use the activation function as sigmoid always the output will be a value between and one like 0.63 0.7. So this now is our task to create to define the logic to say if this if this value belong to class one or class zero. That means when we create or we are working with a binary classification problem is for scenarios like I need to approve the loan or not. This mail is a spam or not this tumor is good or bad. But the output of the neural network will be a value between and this is why based on our business use case we need to define a threshold the logic like for example if the values are greater than 0.5 this belong to class one or that means that is a not spam male and if it's less than 0.5 depend on the case you can adj this thres so imagine that you work on a bank and you only want to approve loans in a very specific use cases so you can define a thres for example of 0.7 and for values greater than 0.7 the target will be one that will be I approved the loan and for values smaller than 0.7 the is zero decline the loan okay so this depends on the business logic and always we need to make this logic to perform the binary decision because always the output as I mention will be  
   
 

### 00:17:01 {#00:17:01}

   
**Matheus Barbosa:** M.  
**Concepcion Diaz:** a value betweener and also as I mentioned before we need to define the differ between L and why because The laws are what is using by gradient during the training process but a lot of time the loss function is not related with the business. So for example if I want to explain to my boss if my model is good enough or not I cannot say that I have a crossentropy function of 1.5 exponent min 3\. It will say what are you talking about? So this is why we need to define matrix. Matrics are what allow us to define if our good is if our model is good enough or not and this metric is related with the business are much more easy to understand. So when we are talking about classification problems we will have metrics like accuracy, precision, recall, F1. So all these kind of metrics are much more related with the business problems. What's happen when we are working with linear regression the loss function is min square error. A lot of time we don't define a metric because min square error is also something very easy to understand. So we can use the same laws as the metric but when we are working with a binary classification problem this crossentropy loss it's very hard to make a relationship with the business so this is why always to  
   
 

### 00:18:55 {#00:18:55}

   
**Matheus Barbosa:** Nossa, eu posso cobrar 3500 no Xbox. Hum. Posso cobrar 3500 no Xbox, que é o p  
**Felipe Barbosa Leite Fernandes:** Mateus.  
**Concepcion Diaz:** okay so remember the l function is what is used by gradient descent performance is training to be able to evaluate if our model is good enough or not is super easy to understand and is directly connected to the business goal and always when we are talking about the different metrics in classification problems we need to talk about the confusion matrics. So if I want to explain that I don't like this example to much let me open a new one. So imagine that we have a binary classification problem in which you pass a chest x-ray image and it needs to predict if the tumor ising orally. So what we have is in this axis we have the reality and the reality can be that you have cancer or that you don't have cancer. So this is the reality the label the information that we have from the past and in this other axis we will have the predictions done by the model.  
**Danilo Castro:** M.  
**Concepcion Diaz:** So the predictions that the model is performing are cancer or no cancer. So if we plot this you see that in this case when the model is working fine is when the predictions are the same as the reality. These are the truths.  
   
 

### 00:21:02 {#00:21:02}

   
**Concepcion Diaz:** So in this case the model predict that you have cancer and you have cancer and in this case the model predict that you have cancer and you don't have you don't have cancer. So these are true. And in these other cases the model is working grown. The model predict that you don't have cancer. This is a false. The model predict and you in reality has cancer and in this case the model predict that you have cancer and you don't have cancer. So in this case we have the positive class and in this case we have the negative class. So if we think about this performance this confusion matrics we have different kind of matrics that we can use when we have balance data that means the amount of cases in which I have positive and negative examples are similar then we can use accuracy. Accuracy is the total percentage that times that the model is correct. accuracy will positives plus negatives div by all the possible scenarios but happen if we are working with imbalance data we cannot use accuracy as a good performance metric because you can have accuracy very high but it's working very bad for the minority clas so for that kind of scenarios we precision and we have recall. So if we think about precision this is the formula of precision and this is the formula of recall. So what's happen?  
   
 

### 00:22:54 {#00:22:54}

   
**Concepcion Diaz:** We always try to minimize falses because we want to have as much positive as possible. But what's happen depends on how strict you are with the threshold. When you want to minimize false positives, normally you maxim you get more false negatives and the opposite when you want to minimize false negatives normally you can maximize you can have more false positives. So depends on which kind of falses are more important for your business use case to minimize. you want to use precision or recall. So if now I make you a question in this scenario because also when you optimize to obtain a higher precision recall will decrease and the opposite is the same if you want to train to optimize recall precision will decrease. So in this scenario, what do you think is much more important to minimize? False positives or false negatives?  
**Danilo Castro:** And by maximizing you mean you w to get wrong less false  
**Anderson Valerio da Silva:** False negativ.  
**Concepcion Diaz:** Exactly. So I want to get less false negatives or less false positives.  
**Matheus Barbosa:** In a case of cancer. I'm sorry. You can Yes.  
**Anderson Valerio da Silva:** negativ B and detect  
**Danilo Castro:** negative.  
**Pedro de Abrantes Fernandes:** Ja.  
**Concepcion Diaz:** Exactly. So in this case of scenario for me is much more important minimize false negatives.  
   
 

### 00:24:56

   
**Concepcion Diaz:** Why? Because false negatives means that the model tell to me that I am safe. I can go home but I can die because I have cancer. In contrast, false positive give me a super bad day because it said to me that I have cancer but I will continue doing more tests and at the end they will realize that I am healthy. So in this case for us is much more important minimize false negatives.  
**Anderson Valerio da Silva:** M.  
**Concepcion Diaz:** So if I minimize false negatives I need to maximize recall. So when I train this model I want to obtain the highest recall as possible but imagine I will I will make a super extreme example but imagine that I work for a healthc insurance company and imagine that in a healthc insurance company false positives is not good for them why because the model predict that you have cancer so they need to do much more test for you and you are healthy they are losing So in this  
**Anderson Valerio da Silva:** Ja.  
**Concepcion Diaz:** case imagine that they want to minimize false positives. So they want to maximize precision. So this is why I said depends on the scenario you want to minimize false negatives or false positives. But always when you want to minimize one kind of falses, you increase the other because you move the thresle to be more restrictive or less restrictive. Clear?  
**Danilo Castro:** Conita out of curiosity call like this precision and recall for this to what is the the naming choice here for using precision and recall  
   
 

### 00:26:44 {#00:26:44}

   
**Concepcion Diaz:** rec no call recall to be with you no idea precision common sens that amount of that is  
**Danilo Castro:** than you precision Yeah.  
**Concepcion Diaz:** correct but I don't really know why the name is exactly precision or recol so imagine that now we want to solve this diabetes classification problem so this is a very famous that is called the paima indian dair set that contains information from ladies in India that are older than 21 years old that based on a series of medical conditions in the examples we have a lot of ladies who has diabetes and ladies who doesn't have diabetes so we want to train a model so then when the model is already trained just passing this health care measurement from a lady the model is able to predict if it will have diabetes or not. So if you go to our project, our quicklaps project I already share the notebook in the chat that is called let me check exactly the name for this first notebook is con classify diabetes so go to our project go to vertex AI and insight of vertex AI remember when we are working with my notebooks we are going to collab enterprise and now I need to import the notebook is in the chat in in the in the chat that we have sir  
**Anderson Valerio da Silva:** Notebook.  
**Concepcion Diaz:** in the in the chat of Sudamerica. I share the slides and the notebooks.  
**Anderson Valerio da Silva:** Ah, ok. Ok. Diabet and also the data set.  
   
 

### 00:29:13 {#00:29:13}

   
**Concepcion Diaz:** Perfect. Exactly exor need to change my account because for restriction Google doesn't allow us to upload files in window second will change my project ja  
**Anderson Valerio da Silva:** Ok.  
**Luan Jesus:** I lost my connection be diabet Ok.  
**Concepcion Diaz:** yes So it's classify diabetes using AN solution  
**Anderson Valerio da Silva:** Diam.  
**Concepcion Diaz:** and when we are already connected we need to upload the dat to be able upload the dat we need to have a run time connected Come on. to much time perfect and I will upload the datet so let me know when all of you already load the notebook and the datet Perfect. Great. So as I mention it's a very famous data set from ladies of older than 21 years old and we have all these different inputs and the outputs is a binary classification problem zero or one if you have diabetes or you don't have diabetes so we import all the different libraries remember that we are having this error in collab enterprise. error disappear ok so I import the da in a pandas data frame and you see how in this case we have the data and we can consider all the different features as numerical features and we have the label that will be a binary classification problem with diabetes or not diabetes. So we can see the first rows, we can see the last rows and we see that we have all of them numerical features.  
   
 

### 00:33:01

   
**Concepcion Diaz:** We don't have nuls. We can have the distribution of each of the different features. And also here I want to see if we have a balance or unbalanced data set and we can see that is more an unbalanced data set because we have less amount of scenarios with non diabetes versus diabetes and also something that is very good when we are working with this scenarios of binary classification problem when we create a per plot that remember that a per plot will make the relationship pair of features is very good if we specify this parameter and we specify equal and the name of the label why because if I made that we will have the per plot created per each pair of of features and also we will be able to see difference because it will create one in blue and one in orange versus of diabetes or non diabetes. So we can see if the distribution of the data points has different statistical properties reflected with the target. So we can see here that pregnancy is much much more higher with the case of noniabetes versus diabetes. So we can see this kind of information. Also remember that I mentioned yesterday that when we made a per plot we make the pair plot per each pair of different feature relationship. But if I want to only make the per plot of a finit number of dimensions, I can specify them in a list and only be using the per plot across the ones that are in the list.  
   
 

### 00:34:52 {#00:34:52}

   
**Concepcion Diaz:** And here we can analyze this per plot. We can see the correlation and remember when we have the correlation is always a good practice to check the correlation of the features related with the outcome and for sure the biggest correlation is glucose because super related with diabetes. So what's happen here? We have together the features and the label we will separate the label that is just the last column. So this is the features and this is the label the target that are only numbers between zero and one because we have only numerical features we want to scale these values between minus one and one because some of them are working with different range of values and when we see later feature engineering we will see that they work better when they are working in the same range of values. So we normalize the data and here we are just separating in training and testing. So we are taking 80% for training, 20% for testing. And here we are creating the model. And look, if you look at here now, you can tell me which is the input layer. So the input layer will be one, two, 3, 4, 5, 6, 7, e features per each example. So this is why when we define the model architecture that this is the point that you need to understand better at this moment is something like this.  
   
 

### 00:36:38

   
**Concepcion Diaz:** I want to use the sequential API and look input save eight because we have eight features. So we have the input layer connected to a first hidden layer with 400 neurons. You see that activation function is rel then we have this output connected to another hidden layer with 400 neurons and now look the output layer only one unique neuron and the activation function is sigmoid gu alexandre  
**Alexandre Neto:** because I try to import it doesn't show me the option to do  
**Concepcion Diaz:** Can you share your screen? Ok. Now click on brows you already downloaded the notebook in your laptop.  
**Alexandre Neto:** No. Where is the  
**Concepcion Diaz:** Oh, it's because in the chat. So you remember that we create a chat for the course. Let me let me open a new window and I will show you.  
**Alexandre Neto:** I find Tem.  
**Concepcion Diaz:** So okay so here I have the slides for today. Eh I am not so let me one second. So I share in this in this for today the slides for today and we have the the notebooks.  
**Alexandre Neto:** Thank  
**Concepcion Diaz:** Perfect cool and as I mention look how in the output layer we have only one unic neuron and activation sigmoid. So here we define the model architecture and remember with the summary onas we are able to see the number the amount of parameters that we want to we need to train for this architecture that we just defined.  
   
 

### 00:39:11 {#00:39:11}

   
**Concepcion Diaz:** So you see here that we have to train 164000 parameters. Now when we have defined the model that I call it classifier we need to compile and when we compile we specify the optimizer the loss function and the matric so here optimizer Adam lost binary closentropy because classification problem and in this case we want to use asymmetric accuracy and now I want to train the model so here I am doing something grong By purpose if now I directly click classifier.fit that is that train the model and I just passing the training examples what is the thing that I can have here what is not something that I am doing here that yesterday I mentioned to you that is a good practice  
**Anderson Valerio da Silva:** about the callbacks check.  
**Concepcion Diaz:** can be one validation set here I am not having a validation set so I am saying train for 200 and I don't have any idea if we have overfeitting or not so what's happen  
**Pedro de Abrantes Fernandes:** the validation set.  
**Concepcion Diaz:** here we are working with a super small set if I pass the 200 times I am pretty sure that we will have overfeit because and are small amount of time we will memorize the examples. So you will see that here we are training the model look accuracy 100% this is not something normal okay so if we have this if now I want to test okay if I want to predict with my test examples look what I said always the output are vales betweener Juan Danilo sorry  
   
 

### 00:41:32 {#00:41:32}

   
**Danilo Castro:** No, your screen I think is stop sharing. Yeah, I was I was tagging along here with my own notebook, but just for you to Não.  
**Concepcion Diaz:** thank you very much for advice so here we have that I train the model but I don't specify the validation set and look how my accuracy is 100% now when I predict with 20% always this is what I mention to you that we need to define the logic because the output is a value betweener and one so now be our task define the threshold so imagine that for me the threshold is 0.5 will need threshold and happen if now i want to evaluate the model here we can see that the loss is going down per but look what i am doing here i am first calculating the confusion matrix but with the training data and later calculate the confusion matric with the test data and we will see how is very different why because we have overfeitting because if I calculate the confusion matrix for the training data look how many mistakes I have zero. modal confus examples the model never seen during training. Voilà. Ok. So this is a clear example here the matrix are very bad. This is a clear example of an overfitted model. And why is an overfitted model? Because we have a very small data set and we pass the examples multiple that means multiple times we pass the complete data set so the model start to memorize completely all the training examples.  
   
 

### 00:44:05 {#00:44:05}

   
**Concepcion Diaz:** Ok. Clear. Good. So we have seen now we know how to solve a linear regression problem and also a binary classification problem but now we will see the multicass classification So when we are working with multicass classification problem that means that the output can belong to more than one of from two classes. We can work with multiple different classes. So this is why in the output layer when we are working with binary classification problem we have only one neuron and we are working with sigmoid. But when we have multiple possible classes we will deal with different scenarios why something that you need to understand is that we already have seen binary classification but when we have a multi class classification because I see multiple ex multiple multiple students that make mistake with that we have mult classification problem we have input mut exclusive and the other scenario is when the output classes are non mutually exclusive what is the meaning of I tr neural networ to pred if I pass image of an animal imagine and need to predict if is a cat or is a or is a monkey or is a bird inutive that means in the image can only be one animal and if a cat can be a dog or a monkey or a bird and if a monkey cann be the other so in this case of scenario the number of output neurons in the output layer is equal to the number equ number possible is soft max that means the output of each of these neurons will go across a softmax activation function.  
   
 

### 00:47:32 {#00:47:32}

   
**Concepcion Diaz:** Why? Because the softmax activation function is an activation function that has the property that the sum of all these values needs to be equal to one. So when we have a multicass classification problem in the output layer we will have an independent neuron that represent the possibility to belong to this specific class. So all these neurons will provide as output the probability of that the item that is represented here is a cat or a dog or a monkey or a bird. with the property of this soft max activation function that the sum of all these probabilities is equal to one. So then how we will define which is the class at that this image belong the class with the highest probability and for sure the input can only belong to only one specific class but we can have an scenario in which the outputs are nonmutually exclusive imagine that in this case I can have an image like animals that contains a cat and a birt so have here my neural network and again here we have a neuron that represent each of the possible output classes but what's happen in this case when they are mutually exclusive the output can only belong to one neuron but in this case if I have a cut an monkey or I have a I want to have two neurons activated as the output layer. So when they are nonmutually exclusive what we will do is in each of these output neurons what we will have is sigmoid.  
   
 

### 00:49:39

   
**Concepcion Diaz:** So I can have C 0.8 0.01 monkey 0.3 and bird 0.7 I define the thres in 0.5 and image cut yes doc no monkey vert yes in contrast here when they are mutually exclusive we can only select the ones with the highest probability because the input can only belong to only one unique class. Clear that? Cool. So we will always have an independent neuron per possible output but if they can only belong to one unique class we will have soft max if they can be multicass and belong to multiple classes we will have sigmoid so if we have a regression problem we know that the output layer only one neuron activation function linear binary problem out layer neuron activation sigmoid and if we have a multilabel classification when you can only belong to one class number of neurons at the output layer 10 activation functions of max and when you can have multiple outputs number of neurons equ 10 and activation function sigid And why here I put this two cases? It depends on how the label exist in the datet and don't worry because we will see that in a practical scenario. Okay. So imagine that for example we create a model to predict if we have a cat a monkey a bird or a dog. If in the dat the label are cat number one, monkey number two, bird number three, dog number four, this is a label integer encoded.  
   
 

### 00:51:57 {#00:51:57}

   
**Concepcion Diaz:** So we will use this L function spars categorical crossentropy. If dat encoding that means we will have like that if a cat will be if a monkey will be ift will be and if will be if we have in the dat already the labels in one hot encoding we categorical crossentropy but if labels are not one encoding we use this function because this function perform the one encoding for us to be able to calculate the loss is the unique difference so now let's run a multiclass classification problem and in this case with mutually exclusive classes I already mention to you the emnist datet that are 28 by 28 images black and white that represent hungritten digits. So the version 2 that also are call the fashionnist it's again 28 by 28 images black and white but represent 10 different categories of closes. So these are the categories t-shirt troser pullover dress coat sandal shirt sneaker bag and ankle boot. So this is the kind of data we have but remember because we are working with an we are working with traditional an we cann pass two dimensional input data we need to transform into vectors of 784 numbers you remember that okol So let's go to not here. Let's go to your project and now open the load the final final concita fashion emnist multiclass.  
   
 

### 00:54:43 {#00:54:43}

   
**Concepcion Diaz:** And in this case we don't need to load the datet because the data set is a super common data set used in machine learning courses. So it already exist in size of the tensor flow and theas library. So let me know when all of you have the notebook already loaded and also you are connected to run.  
**Silvia Claudino Martins Gomes:** Is it in chat the notebook?  
**Concepcion Diaz:** Yes. Eh, I think so.  
**Silvia Claudino Martins Gomes:** I can't I'm not sure if chat because I I can find it.  
**Concepcion Diaz:** I think so. Let me find it. Eh, yes. Eh, it's here. If you look the chat, eh, it's this final concita fashion emnist.  
**Silvia Claudino Martins Gomes:** But I'm not in chat. I think I can find America advanced.  
**Anderson Valerio da Silva:** the chat. Silvia, you are but not with your SER account.  
**Silvia Claudino Martins Gomes:** Yeah. In chat.  
**Danilo Castro:** Did you a Silvia is not in the member  
**Concepcion Diaz:** account Silvia need  
**Silvia Claudino Martins Gomes:** Ja. Ja.  
**Anderson Valerio da Silva:** I check you there.  
**Danilo Castro:** Indeed, Silvia, let me see if I can add.  
   
 

### 00:56:42

   
**Concepcion Diaz:** মি সলভ  
**Anderson Valerio da Silva:** We are member. Yeah. No, no. Silv.  
**Danilo Castro:** No, I'm not seeing like in in the chat.  
**Anderson Valerio da Silva:** Ah, in the chat.  
**Danilo Castro:** Sil America Advanced Solutions chat.  
**Concepcion Diaz:** Yeah. So let me let me try to I don't I don't have privileges to her. I will I will don't worry I will any of you can send this to  
**Anderson Valerio da Silva:** Ah, also is in Ja.  
**Silvia Claudino Martins Gomes:** Ja.  
**Danilo Castro:** Yeah, I I asked to add yesterday, but I think he still not Oh, sorry, sorry.  
**Concepcion Diaz:** Silvia by mail  
**Danilo Castro:** I can I can see in the invited Herbert Perl Rodrigo Perl Sylvia is invited. So you needed to join guys. You needed to enter the email for the need to join. You need to accept the invitation.  
**Anderson Valerio da Silva:** Did you get Silvia?  
**Silvia Claudino Martins Gomes:** I get it, but I have the invite and I click like chat and sim, eu entrei noil.  
**Danilo Castro:** Você tem que ir primeiro no seu e-mail lá, Silvia, e mas no seu e-mail do ASL.  
**Anderson Valerio da Silva:** Ah.  
**Danilo Castro:** Na na no e-mail você já aceitou, porque para mim aqui aparece que você não aceitou.  
   
 

### 00:58:07 {#00:58:07}

   
**Silvia Claudino Martins Gomes:** Isso já tr Vocês estão recebendo e-mail por onde?  
**Anderson Valerio da Silva:** Para mim também.  
**Silvia Claudino Martins Gomes:** Pelo e-mail novo.  
**Danilo Castro:** Não, deixa pelo e-mail do ASL. Eu vou compartilhar com Tita. Sorry. Just wan to share my screen here to show. Silvia Silvia.  
**Concepcion Diaz:** প্লিজ  
**Silvia Claudino Martins Gomes:** Sorry.  
**Danilo Castro:** Aqui, ó. Ó, você é o Herbert, o Perlin aqui, ó, nesse e-mail aqui, ó.  
**Silvia Claudino Martins Gomes:** Isso.  
**Danilo Castro:** Aí.  
**Concepcion Diaz:** Herberto Ja.  
**Silvia Claudino Martins Gomes:** E Rodrigo. Então, eu recebi o e-mail, mas quando eu clico em try chat nada aparece.  
**Danilo Castro:** Mas, mas você primeiro você tem que acho que aceitar o invitation.  
**Silvia Claudino Martins Gomes:** Isso que Ah, por favor, Rod, ó, Daniela, por favor.  
**Danilo Castro:** O meu aqui apareceu assim, ó.  
**Anderson Valerio da Silva:** Manda o link para ela direto do chat. Ô, ô, pera aí que eu vou pegar.  
**Danilo Castro:** Como que eu faço isso? em direto do chat. Entro entro no chat. Nunca fiz mandei o link.  
   
 

### 00:59:23 {#00:59:23}

   
**Danilo Castro:** H porque como ela não, como ela não está mem, ela não aceitou aqui.  
**Silvia Claudino Martins Gomes:** M.  
**Danilo Castro:** Ja.  
**Silvia Claudino Martins Gomes:** Se quiser eu mostro aqui.  
**Anderson Valerio da Silva:** Silvia, vou Tô te mandando o link aqui, tenta acessar direto. Mandei pro seu Teams. Copia ele e acessa com a conta do SL.  
**Silvia Claudino Martins Gomes:** Ah, valeu, chegou.  
**Danilo Castro:** Copy link to the space. I was looking for Where did you do that?  
**Silvia Claudino Martins Gomes:** Obrigada.  
**Anderson Valerio da Silva:** It's okay.  
**Silvia Claudino Martins Gomes:** Thank you.  
**Danilo Castro:** Okay. Eh, let let's do the same for Herbert.  
**Concepcion Diaz:** Thank you very much.  
**Anderson Valerio da Silva:** Eber  
**Silvia Claudino Martins Gomes:** Yeah, it's okay now.  
**Concepcion Diaz:** Cool. So let me share. Ja.  
**Anderson Valerio da Silva:** Aber I send  
**Danilo Castro:** Yeah, now I copy the link. Here. Yeah, I tried. Now the guys are M.  
**Concepcion Diaz:** Cool. Perfect. So here let me import the libraries. Okay. And look what I said. This fet is a dat in memory from this is why we are loading directly this datet and how this datet is inside of the memory ofas is in total 7,000 images 60000 are for training and 10,000 are for testing.  
   
 

### 01:01:58 {#01:01:58}

   
**Concepcion Diaz:** So what we need to create ourself is the validation set. So here we have the training and the testing and if we look at the shape we have 60000 images each of the images are 28 by 28 pixels because each of the image represent one so now I ask you which two things I am doing here what do you Ка.  
**Anderson Valerio da Silva:** B  
**Danilo Castro:** You're separating 5000  
**Concepcion Diaz:** I am separating 5000 examples from where from from which piece.  
**Anderson Valerio da Silva:** Peace.  
**Concepcion Diaz:** Yes. What what we have is this we have load 60000 examples in trin full and 10000 examples in test.  
**Oleksandr Saienko:** Yeah.  
**Concepcion Diaz:** So if you look here I am dividing my examples.  
**Danilo Castro:** in  
**Concepcion Diaz:** What I am doing is I am taking the from my 60,000 examples for training I am taking the first 5000 for validation. So we will have 55,000 for training 5000 for validation.  
**Danilo Castro:** Yeah.  
**Concepcion Diaz:** So I am taking I am separating from the training I am separating 5000 for validation and I am not touching the test set so I will have 55,000 for training, 5000 for validation and 10000 for testing because when we load them by themselves.  
   
 

### 01:04:05 {#01:04:05}

   
**Concepcion Diaz:** Yes. Oh, really?  
**Anderson Valerio da Silva:** You are not your presentation.  
**Concepcion Diaz:** Oh, it's coming.  
**Danilo Castro:** Praying.  
**Concepcion Diaz:** I hope so. Can you see my my presentation?  
**Anderson Valerio da Silva:** Yeah, that's Ne.  
**Concepcion Diaz:** Okay, perfect. So what I mention is when we have this data set load you see that extra full shape is 60000 images of 28 by 28 if I take white train full shape  
**Danilo Castro:** Ja.  
**Concepcion Diaz:** is 60000 why because each of the label is only one number is a number between zer and n that indicates which kind of cl represent the input and if we look at the test x test shape we have 10000 images so what i am doing now is from 6000 images for training i am taking 5000 for validation and also what i am doing here why i divide by 255 because exactly is 255 are normal and so if we look at any extin image for example this is the first image if you look any other image  
**Danilo Castro:** Yeah. All Ja.  
**Concepcion Diaz:** these are the kind of images that we have you see that are black and white images of 28 by 28 and the labels are always one integer value between zero and n because integer and code.  
   
 

### 01:06:23 {#01:06:23}

   
**Concepcion Diaz:** This is what I mentioned here that here we have the label integer encode not in one hot encoding. information predict my screen disappear right there is a with me Ok  
**Danilo Castro:** Yeah. Yes. when presenting  
**Concepcion Diaz:** let's see because now I trying to okay again so what I am doing here is when we predict with our model I don't want to have my model saying to me this is class I want to tell the  
**Anderson Valerio da Silva:** M.  
**Concepcion Diaz:** model tell me this is a so this is why I create exactly a belonging index of integer vales so if for example here i have 109 this is the image if now i check the label 109 it said ab because i want to make the mapping because this integer value represent 5000 examples for validation here doing is plotting randomly 40 different images in my training set the image and the label so this is the kind of training set that we will be using so let's create our model So we are working with the sequential API and look because my input shape is two dimensions 28 by 28 I cannot pass this directly to a dense layer first I flatten them. Flatten is a specific kind of kasas layer that transform two dimension in one dimension. So the output will be a vector of 784 numbers that represent each of the different pixels for each of these different images.  
   
 

### 01:08:59 {#01:08:59}

   
**Concepcion Diaz:** Now I connect these vectors with two different dense layers. Look how the activation function is one with 300 neurons another with 100 neurons yes and look at put Yes.  
**Luan Jesus:** Sorry, my my hand was in the con. Let me so reduce the scale of pixels right to the image  
**Concepcion Diaz:** No, vai.  
**Luan Jesus:** when you are dividing you are reduc the image or just the pixels All right.  
**Concepcion Diaz:** Here we are just normalizing the pixels between values from to change the dimension of the image just normaling the pixel vales.  
**Luan Jesus:** Turn fast the learn. All right. Ok.  
**Concepcion Diaz:** Perfect. So look at the output layer. The output layer is only the neurons and activation soft max. Why? because each image can only belong to one specific class. So if I run this I have define the model architecture. So in this case you see how after the flatten we will have vectors of 784 dimensions. And to train this model we will train 266000 parameters. Also when we are working with in this case we are working yet with a super basic architecture but when we are working with much more complex architectures so we will see later the functional API is very good this method this utils plot model it create a picture of our model architecture so we have first flatten dense and finally the output layer and here we compile the model and here we train the model and look how here we are doing well because we also have the validation datet so we want to train for 30 ep so we will see how because we are also working with the validation data  
   
 

### 01:11:37 {#01:11:37}

   
**Concepcion Diaz:** set that every epoc we will have the loss and the validation loss and also look how in each of the different epox we are running multiple steps why because each step is a fit forward pass and badw propagation that remember if I don't specify size will be 64 examples. So we are running this and we can see how initially the model start with weights randomly but as soon as is starting to make the training progress it will have a reduce loss value. So we will wait one second. So we need to see how the loss value needs to be going down but also we need to check the validation loss to ensure that we don't have overfeitting. Alm Dan And remember while we are training we are saving all the training metrics under this dictionary that we call history. So if now I see all the different keys of this dictionary we have accuracy, validation accuracy loss and validation loss. If we plot the graphs, we can see that based on that I can say that it's possible that we have some kind of overfeitting. It's not very clear because not going up but we can see that in like this moment the validation start to plate is not going Anderson.  
**Anderson Valerio da Silva:** Stop the game. M.  
**Concepcion Diaz:** B training plot here accuracy how when we are training much more time We improve the accuracy of both and here we have the different losses.  
   
 

### 01:15:54 {#01:15:54}

   
**Concepcion Diaz:** So we don't see a clear overfitting signal but we can say that probably after this point is almost plateau but let's see because we will see that to be able to ensure that we stop in the correct moment we will use callbacks with early stopping and this is what we will be using in few minutes. So here now I want to evaluate with the test examples that our model never seen before. And look in our test the accuracy is around 87% and in the training is 91\. So is more or less similar and now what I will do is I will predict with three examples and look what I said before. The output is in a multicass classification problem always the output is equal to the number of neurons in the output in the sorry the number of neurons is equal to the number of possible classes. So this is why here you see that the output is 10 newons and because in this case they are mutually exclusive the sum of all the probabilities needs to be equal to one. So we can check that from the first example the model it's almost completely sure that is the last class but also it gives some small probability to another class but in the example two and three he is completely sure about the correct output so because I don't want to have the output express in that way I will take the AR max the AR max will give us the index value with the highest probability examples what our model predict was anleot pover ander so this is what the highest index value correspond and we make the mapping with the name of the class.  
   
 

### 01:18:05 {#01:18:05}

   
**Concepcion Diaz:** So if we plot what we submit to the model and what the model predict we can see that our model is working perfectly fine because in the three cases the model is completely correct. Clear cool perfect so now let's make 20 minutes break to take a coffee and then we will start to see the functional API.  
**Anderson Valerio da Silva:** M.  
**Concepcion Diaz:** So I will put a timer and also I will do PP with my dog. And I will super fast.  
**Danilo Castro:** S.  
**Concepcion Diaz:** Oli pipi un pipi café  
**Apresentação de Concepcion Diaz:** Ora  
**Concepcion Diaz:** So let's continue. So as we already mentioned when we are working with Kas we have two different APIs when we want to have a easy architecture in which we only require a unique set of input data that produce a unique set of outputs we can use the with theas functional sequential API but as soon as we want to have not as I mention when we are working with the sequential API we stack one layer over and unique set of inputs that are passing across all the different layers and generate the unique set of outputs. If for example another kind of like imagine a visual question answering implementation in which you pass an image and you pass a question related with this image. It's possible that I want to process the image using few layers. I want to process the text using a different kind of layers and then I want to concatenate them to produce the final output for example.  
   
 

### 01:40:53 {#01:40:53}

   
**Concepcion Diaz:** So in this case I cannot use the K sequential API because in the K sequential API you only have one unique set of inputs that need to pass across all the layers and generate the output. So for this kind of implementation with different kind of inputs that each of them will go for different kind of layers or we want to generate multiple outputs the functional API because the functional API give us much more flexibility than the sequential API. Why is call functional API? Because how it is defined how we create the model is different than how we create the model in the sequential API. Why? Because if you remember in the sequential API the first thing that we have done is we define the model specifying that we want to use the sequential API and then we concatenate all the different layers. Here we define the layers. And once we have all the layers defined, finally we define the model. And when we define the model we need to pass the across all the different layers that we have defined which of them are input layers because here we can have more than one input layer. So this is why here we can specify a list and which of them are output layers because imagine that we create an object recognition model in an object recognition model in which we pass imagine and image and the output will be specifying which is the entity and a box around the entity we regression output coordinates and have label thatent we have multiple outputs so we first define the layer and then we define the model so here we have define the different layers and here we define the model and when we define the model as i mentioned we need to pass all the layers that will be input layers and  
   
 

### 01:43:28 {#01:43:28}

   
**Concepcion Diaz:** all the layers that will be output layers and what's happen with the layers in the middle happen with the hidden layers and how we are able to create the connections between them. So it's called functional API because when we define a layer so for example here I define an input layer which shape is a vector of five elements. How I connect one layer with another layer is passing the previous layer as an argument of the function in which you define the new layer. So here I first define a input layer that is called inputs and you see that it doesn't have any argument that means that it's the first layer an input layer. Now I define another layer that I call X11 and this is a dense layer with 16 neurons. And look I want to connect this layer with the layer that is defined with the name inputs. So now what we have done is define first this layer that is called inputs one that is a vector of five element and now we define a layer that we call x11 that contains 16 neurons and we and because we put as argument inputs one that means that we have created this connection now we define another layer that we call it x12 that is another den layer with neuron is hiden layer and look when I define this new layer I pass as argument x1 that means that I want to create this connection of this layer that has 10 neurons.  
   
 

### 01:45:28 {#01:45:28}

   
**Concepcion Diaz:** Now I define a new input layer that I call it inputs two that is this that in this case is a vector of 10 values. Now I define another layer that I call X21 that I want to pass and connect to inputs two. So here we have another dense layer with 60 neurons and I create this connection and now I define a new layer that I pass the previous layer so we have this connection and now something that is very common when we are working with functional API because we can have different set of inputs that are going across different paths of layers then very common that you merge you concatenate both outputs in the next layer conate layer and argument the layer that is called x12 and x2 so now we have that and now from this concatenate layer look we have created two output layers both of them with one neuron but look how one i put activation function or i can put linear and in the other I can put sigmoid. So here I define all the layers and once I have defined all the layers we define the model and in the model we only need to pass the list of layers that are input layers and the list of layers that are output layers because all the connections are already defined when you define the layers. Okay, clear. So the idea is that working with this implementation we have much more functionality to be able to define much more complex architectures.  
   
 

### 01:47:31

   
**Concepcion Diaz:** So imagine that we are working with what we have done before. Remember that we have a vector of 784\. Let me I will modify this slide because it's better to change the names. Let me put X1. Let me put X2 here. I need to put X1 here. I need to put X2. And here instead of calling input imagine that I call it to don't be confused input con output con here is input Because in this case this is the scenario that we have solved before with the sequential API. So we don't need to have functional API here because we only have one input and one output. But this is how we will define exactly the problem that we are solving for the emnest with the functional API. So here we first defined the layers. So we have an input layer that is a vector of 784 numbers. Now we have a den layer with 64 neurons and I connect the here I need to put input con I connect the layer that is called input conita so we have a layer that I call it input con I create a layer that I call x1 and I connect all the outputs From each of the 784 numbers I create a layer x1 I create another layer x2 you are having also this is happening for me with the new  
   
 

### 01:50:04

   
**Oleksandr Saienko:** I have such issue when I have to many open tabs browser.  
**Anderson Valerio da Silva:** Yeah, that's true.  
**Danilo Castro:** Yeah, I think I think Chrome to happy.  
**Concepcion Diaz:** Yeah.  
**Anderson Valerio da Silva:** Yeah.  
**Concepcion Diaz:** I Yes. With I think so.  
**Danilo Castro:** Ja.  
**Concepcion Diaz:** So here I have created another layer that come on that is X2. Come on. So look how I pass the connection with X1 blah blah blah blah blah blah and finally connected with my final output layer with my 10 neurons and soft max. And when I define the model first we define the layers and then to define the model I need to pass the inputs and the outputs because only I have one input layer and one output layer I don't need to specify a list but in the other example you see that I specify a list for the inputs and outputs because I can have multiple of them so very common scenario of this kind of functional API Come on again. A very typical architecture that we use a lot this architecture inside of Google that is called the white and deep models. How is this architecture created? Let me see I now I can my screen.  
**Anderson Valerio da Silva:** I think that you need to restart. Mac the only yeah the only way that Okej.  
**Concepcion Diaz:** No, please.  
   
 

### 01:51:58 {#01:51:58}

   
**Concepcion Diaz:** Because when I start the MAC it require a lot of time. Let me see if at least I am able to explain this part and I will keep you doing the next lab while I am restarting. Let me see. Okay, let's see. Finger cross. So I will talk now about a very common architecture that we use with this functional API that is called the wide and deep models. What is that? Don't worry because this will not be a biology clust. So we have this seuls can fly. Thank you for the information and also we know that pigons can fly. So imagine that now we want to extrapolate that all the animals who have winds can fly. Okay. So I like deep neural networks are doing we animals with winds can fly. But what is happening? This is not always true. Why? because penguins they have winds and they are not able to fly so are exception so a lot of time we want to have our model to generalize but also we want to have our model being able to memorize some kind of exception scenarios what happening if we think Moration andation the kind of network well each of different task is different why when we are  
**Anderson Valerio da Silva:** Так.  
**Concepcion Diaz:** talking about generalization the best models that we are able to use to generalize well are deep neural networks that means creating this different set of hidden layers till we have the output layer we have the input layer hiden layers and the output layer.  
   
 

### 01:53:56 {#01:53:56}

   
**Concepcion Diaz:** This kind of dense neural networks are very good to these denural networks are not the best one to memorize the best neural networks to memorize are the linear regression neural networks. In the line regression neural networks remember that what we are doing is we need to connect directly each of the different inputs to the output. So in this case of scenarios, these scenarios are very good to memorize. So what's happen in the past when I create and I define the model architecture I need to define which is more priority for me memorize or generalize. If you for you is more important generalize you create a neural network it for you is better to memorize you create a linear regression scenario with input layer directly connected with output layer but now we are able to have the best of both world than to this functional API why because I can combine a dense neural network with a linear regression model because Now working with the functional API we are able to have different set of inputs. I can pass some set of inputs from the den part of the model the deep neural network. I can pass another set of inputs using a linear model and then combine both of them. So then I will have both walls. I will have the deep model that will be able to generalize very well and we will have the white model that is the linear regression model that is very good to memorize.  
   
 

### 01:55:45 {#01:55:45}

   
**Concepcion Diaz:** So this is why if I combine both of them I will have both benefits. We will have some of the features that we want to use to generalize will be pass across the deep part of the model. The feature that we want to use to memorize will be pass across the white part of the model and then we combine all of them. So which are the kind of features that we will pass across the deep part of the model? Dense neural networks are very good when we are working with numerical data. So when we have feature that are numerical values with a mathematical meaning we always pass them across the dense part of the model and which are kind of feature that we will pass from the white part the features that are categorical normally the categorical features in which we perform one hot encoding works very well across the linear regression part of the model and the dense features that are numerical features with mathematical SP independent feature have encoding will be pass across the linear regression part of the model if we have pixel values that are numerical values with mathematical meaning we will pass this kind of features across the dense part of the model and finally we will combine all of them into generate the able few specific scenarios and use cases okay clear so before we move to the datiraset API please just the last notebook that I with you that is conita functional API and sequential API so this will be like a notebook that summarize everything that we have seen till now my screen is like greay What happen?  
   
 

### 01:58:33 {#01:58:33}

   
**Concepcion Diaz:** So let me know when you have it.  
**Anderson Valerio da Silva:** Oh, that's wrong. It's in the chat also.  
**Concepcion Diaz:** Yes. Yes. I think I think the last one functional API and sequencia API He.  
**Anderson Valerio da Silva:** Contita. Ok. Notebook. I don't know. think that you areowing  
**Concepcion Diaz:** probably because yes you are right I don't open the correct one or yes I don't so here  
**Anderson Valerio da Silva:** Ah, ok.  
**Concepcion Diaz:** the first model is exactly the same scenario that we just did before. Okay. So you see that here I import the different libraries. So as before we have this error message the second time the error message disappear. So we have load the fashion amnist. We know which kind of data we have. We separate the validation examples. So this is exactly the same scenario that I saw before. So this is why I will not spend too much time on it because now what we will do is we will start to make improvements of this vanilla scenario. Please give me Yes.  
**Anderson Valerio da Silva:** You stopped the game.  
**Concepcion Diaz:** So this is exactly the same case that before in which we are solving the scenario just with the sequential API.  
   
 

### 02:01:59 {#02:01:59}

   
**Concepcion Diaz:** So this is why I don't want to spend too much time and I put a small number of epox to don't wait too much time training that because we already know how it work because now as I mention we will create different kind of model versions of this basic fashion emnest model but adding different callbacks and also we will see how we are able to solve exactly the same scenario But in this case using the functional API. So this is what we have trained before. We train during five epox and we see the parengraphs for the training laws and the validation laws. We see that we don't have overfeitting. We only train for five ep and we already tested before and look because before I train the model for for higher number of epox before we train it for 30 epox. You remember that when we predict we have much more clear output but because here we train with less amount of epox you see that we have much more dafts across the possible output neuron but with only five epox we see that the model is predicting well the because very easy basic now let's tr this anders you have Now let's train exactly the same but using the functional  
**Anderson Valerio da Silva:** Oh, no. No, sorry. Так.  
**Concepcion Diaz:** API.  
   
 

### 02:03:36 {#02:03:36}

   
**Concepcion Diaz:** So we already know that for the training we have 55,000 examples because we take five for validation. So we see that we have these black and white images. So how we are able to do that? First we define the layers input layer. This can be called whatever you want. Okay. And I specify the shape 28 by 28 because the input shape is 28 pixels by 28 pixels. But first I need to pass them across a flatten layer to transform into a vector of 784 dimensions. And here to create the connection I pass like the argument when I define layer one the previous layer. Now I define layer two. See the layer I pass layer one. I define the output layer with soft max and I connect layer to and when I have defined the different layers now I create the model specifying the input layers and the output layers but in this case we only have one input layer and one output layer so we can see that is exactly the same as before now when we have defined the model architecture we compile the model and then we are able to predict with the model as define architect as I mention before in this specific scenario because we only have one set of inputs and one set of outputs we don't really need to use the function API but just to show you how we can create that with the functional API and also remember that we have this util plot method in size of kas that will generate model configuration.  
   
 

### 02:05:27 {#02:05:27}

   
**Concepcion Diaz:** until now if we only have save the model picture that we just create with the kas method and now when we are training a model we have the model parameters the model train is in memory of the machine. So if the notebook is restarted or the machine is restarted we lost the training. So for sure we want to be able to save a train model and then we want to be able to load a previously safe train model to be able to predict with this model. So what we will do here is here I train a model 3 exactly the same as before. But now once we have trained this model three I want to save this model. And when I have safe this model all the thousands of parameters that are train will be saved and serialized in a format that now we can export. So here we will create the graph. But look here when I run this now we will have all the different weights serialized and we will have the model already safe here. So now this is in a serialization format that I can share with my colleagues. And when I have already saved my model that I you see is safe here. Now I am able to load a safe model for sure here I am saving this model in a local path but I can put a remote path. I can put a Google cloud storage backet and once I have my model safe I am able to directly load a model that is already safe and I am able to predict with my model.  
   
 

### 02:07:34 {#02:07:34}

   
**Concepcion Diaz:** So look how the output is 10 newons each and because we are using soft max the sum of each of these neurons probability is equal to one and what we will take as output will be the output with highest probability value. Okay. But till now we are not using callbacks. So we already saw yesterday that we are able to work with different callbs and yesterday we talk about checkpoint callbs and we talk about early stopping. So let's start with for example here the checkpoint callback. Remember that I mention that callbacks is something that we will specify when we want to train the model and because ins of we have a lot of different kind of callbs we can pass callbs as a list okay let me see if I am able to finish this and I will restart my laptop because this is a nightmare.  
**Concepcion Diaz:** Let's see. Let me share my screen again. So now as I mention we will start to work with callbacks when we are training the model and we can pass a list of callbacks because we can have implemented multiple kind of different callbs. In this case I want to use the first callback that is called model checkpoint. Remember every epoc will save the weights of the model and if I specify safe only equal true will override these weights every epoch. So in this case if I am training and we have any kind of problem and the connection is drop the system will not start from scratch.  
   
 

### 02:17:11 {#02:17:11}

   
**Concepcion Diaz:** always will go and take from the last checkpoint and continue the training from there. So you will see that I call the checkpoint myas models 4 and you see here the checkpoint on every epo we are saving a new checkpoint but we are overgreeting the previous one and for sure once I have the checkpoints already safe I am able to load them and train and predict with them without an issue. Now I will create more checkpoints in this model I will create not only the callb the checkpoint that we have before the callback for the checkpoint also here look in callbacks I will create two of them the checkpoint but also the early stopping callback and here I define the early stopping callback so remember the early stopping callback usf detects to have overfitting the system will automatically stop the training and we specify the patient to give them few rounds until it stop the training because it's possible that now fluctuates a lot but then continue going down the validation loss. So this is why we put the patient parameter. So then what the system detects that it has overfeitting wait 10 rounds more and if the situation continues it take the last checkpoint before these 10 rounds and this is the one that is saved. If I because in this case we don't have overfitting to don't need to wait too much time because we run all the epox reduce the number of epox to 30 so then we will have the the results early because I I check it and also with 100 the training is not stop because in this case because we are using a training set of 55,000 examples to have overfeitting 150 but I don't  
   
 

### 02:19:34 {#02:19:34}

   
**Concepcion Diaz:** want us to this amount of time so this is why put a small number of epox and also you see that because I already also use the callback for model checkpoint you see here how at each of the different epox the system is saving a checkpoint is over the previous one. So we already see the checkpoint callback and the early stopping callback and now what we will see is the latest kind of callbacks that are much more used when we are training with kas that is the tensor board callback and we will talk about that in just few minutes. So let's wait few seconds till this training is already finished. And for sure we can now evaluate and we can see that we don't have overfeitting because very similar that we have for training than for testing. But now what is tensor board? Tensorbard is a library that was created by the tensor flow team and is a library that allow us to visualize how the training process is going while we are training our models and also it's a graphical tool that  
**Oleksandr Saienko:** M.  
**Concepcion Diaz:** allow us to compare different model implementations and see which one is better. So what's happen when we are working with tensor board what we want to do is we need to create a directory. Why? Because what we need to specify to the system is while you are performing the training, you need to save under this folder a lot of metadata information.  
   
 

### 02:22:05 {#02:22:05}

   
**Concepcion Diaz:** Why? Because later the tensorbard library to be enable to create the different graphs needs to go to this folder and pick all this metadata and will create all the representation the graphical images for us. You will see that in action. So here I want to create a root directory that I call my logs. But what I am doing here is I want to create an independent directory per each run. Why? Because I want to show you how we are able to compare different runs. So this is why what I am doing here is just adding the actual time stamp. So this is why every time that we run this command we will have a different folder. So you see here my logs run and it's now 23 timer. So I create this model and the only thing that I need to do is when I create the tensor board callback I defined here that the callback that I want to use is tensor board but I need to pass as an argument the location of the directory in which the system needs to save all the metadata during the training process. So this is super important. Okay, when we define the tensor board callback always we need to define the directory that we just create here in which we will save all the metadata. So now we will see that while we are training this model you see here my logs folder and under my locks folder you see here the actual run that I am doing so the system at every epoc for the training and validation is saving a lot of metadata information and information is crucial because later when we want to launch tensor board what tensor board needs to go is to this folder  
   
 

### 02:24:26 {#02:24:26}

   
**Concepcion Diaz:** and pick all this metadata and then we be able to create all the different graphs for us so you will see that as soon as we have the training finished we will be able to launch the tensor board instance and something that now is very cool in the past we need to open an external terminal window to be able to launch tensor board but now we have a magic command so we are able to launch tensor board directly inside of our jupiter notebook so we don't need to go outside jupiter and open an external terminal window because we can do So wait little bit so when the training already finished and we have already safe met now are tensor only need specify is name of the directory in which we save all the metadata and as mention in the past we need to open a terminal to run this command but now we can use this magic command and we can run it directly from the notebook so if I run You will see how we have this instance created and we are able to see all the different metrics for the training process per each of the different epox for my training and my validation. So imagine that now I want to define a different model architecture. So for example in this case we have 30 30 and 10 neurons and I want to check if will be better if I increase the number of neurons. So you see that here I instead of 30 I put 130 and I want to see if this improve my result.  
   
 

### 02:27:02 {#02:27:02}

   
**Concepcion Diaz:** So what I can do is look how now I create a different directory. This is why I attach the time stamp. So now we will have under my logs not only this run we will have both runs and we will be able to have tensor board comparing the two runs and we are able to see both graphs together to see if my implementation now is better. So now I run this other model and I specify the new directory. So let's run And you can see that now this training process is going a little bit more slower than before because we the hidden layers now they 100 more neur in the layers. Patrio. Ciao. So it's almost done. And you see here that under my logs we have the first run and the second run. And when I specify that I want to use tensor word, I pass just the parent directory. So this is why if I go to my previous instance that is this that I just passed the parent directory. If I run that so I refresh with this button voila here we have the four graphs the both training and both validations. So now we can compare and we can decide if we want to add much more neurons or not. So it's super cool and a powerful way to be able to visualiz the training process and being able to compare different model implementations.  
   
 

### 02:31:17 {#02:31:17}

   
**Concepcion Diaz:** Clear perfect is working to all of you.  
**Anderson Valerio da Silva:** Ja.  
**Concepcion Diaz:** Cool. So we already have seen how we are able to work with keras with both API with the sequential API and with the functional API But until now we are working with small data sets that exist or in memory in size of keras like the emnist or we are just loading a CSB file in a panda data frame and we are using this to train the model. What's happen when we want to train models at scale with big amount of data? So to be able to train models at scale with big amount of data, we need to have efficient input data pipelines. So we need to have an efficient way to be able to load the training data into the model to perform the fit for pass and the badw propagation and perform the training and how we are able to do that using the dataset API. So this will allow us to create very efficient input data pipelines because until now we have just having a super small amount of data that we can perform everything in memory of the notebook but multiple times this is not the use case. So let's now focus on how we are able to create this in an efficient way. Why we want to have an input pipeline API? for reasons. Second because a lot of time we don't want to use the as it is we don't want to use the row we need to perform a lot of data manipulation and a lot of different data transformations before we have the data in the format that the model expect and we want to be able to do that in an efficient way.  
   
 

### 02:33:57 {#02:33:57}

   
**Concepcion Diaz:** The third one is to be able to create an efficient usage of our hardware. Why? Because remember when we talk about the GPUs that are these cards that are super efficient that they have their own memory and they have their own CPU. The GPUs are very good for training for matrix multiplications. That means we will use GPUs to perform the feed forward pass and the BW propagation but GPUs are not optimized to make the preprocessing of the dera. A lot of time when we need to perform different transformations over the dair the transformations will perform by the CPU. So the CPU first will prepare the data and when the data is already ready this data is passed to the GPU to perform the training. So we want to be able to use CPU and GPU in an efficient way. And to be able to do that we need to decouple the loading and the preprocessing of the data and we will see all of that. At the end of the day when we are talking about this dataset API to create efficient input pipeline is an ETL system. So you know that ETL means extract, transform and load. So when we say extract is because a lot of time we need to read the data from external storage. So we have our machines in the cloud with GPUs to train and we have in a bucket all of our different data set.  
   
 

### 02:35:45

   
**Concepcion Diaz:** So we need to extract the data from here. We need to read from external source and then we need to when we already read this data we need to transform this data and when we are talking about transform we will see that we have some agnostic transformations agnostic means that will be performed for every kind of data like saffeline or bin but also we have a specific model type transformations. For example, if we are working with text we need to perform text vectoration if we are working with image data, we need to perform image transformation. And if we are working with videoa we need to do video temporal sampling. These are specific transformations for different specific kind of models but suffing and batching are agnostic because we be done for all kind of models. So we need to extract the da from external sources or if a small amount of da from the memory of the machine. Once we extract the dera, we need to transform the data and finally we need to load this data. And when we are talking about load means pass this data to the accelerator to the GPU because as I mention we will use CPU to perform all the data manipulation and we will use the GPU to perform the training and what is happening we need to find a ways to work with CPUs and GPUs in an optimized fashion why because CPUs are slower GPU. So we need to see how we are able to maxim the efficient of this hardware working together.  
   
 

### 02:37:34

   
**Concepcion Diaz:** So to be able to do that we have this datet API. Ok. Clear until now? Clear why we need to have an efficient input data pipeline? Great. Thank you. So if we think about an input pipeline example, if if we start with a vanilla implementation in which we are not performing multiple steps to maximize the efficiency. So what you can see here is when we are working with tensor flow a serialization format that is super efficient in size of tensor flow is called TF records. So aalization format that when you read big amount of data is much more efficient but you can use any other format but imagine that we want to create a vanilla input pipeline. So in the vanilla input pipeline the first thing that we need to do is remember is an ETL we need to extract. So in this case we are saying you need to read the data here we pass the localization of the Google cloud storage backet and I saying take all the files that are of type of TF record so here we are extracting the data then we need to transform the data so here we will define in Python all the different transformations that we want to perform over the data and once we already have transformed all the need load will transform data in batches of 32 to the GPU to perform that training so this is a vanilla input pipeline using the dataset API with the extract the transform and the load but now we will see how just adding a few small amount of code we are able to maxim the efficiency of this input pipeline.  
   
 

### 02:39:49 {#02:39:49}

   
**Concepcion Diaz:** So here we are reading the data from the storage. We are doing the preprocessing and we are loading the data for efficiency. But how we are able to do this in a way as I mentioned to you the data transformation will be performed by the CPU and the training process the fit forward and BW propagation will be done by the accelerator. So at the beginning the CPU prepare the first batch of data when prepare the GPU is waiting while the CPU is preparing the first batch of the when the CPU finish pass their job to the GPU to perform the training the fit forward propagation update the weights and in this moment the CPU is waiting when the GPU finish the CPU start to prepare the second batch of DEA the GPU is waiting and then when it finished to the GPU and you see that by default when one of them is working the other is stop and for sure it's clear that this is not an efficient way to work so how we are able to have the CPU and the EPU working in parallel so to do that we have this functionality that is called software pipelin when we are performing software pipelin The unique time that the GPU is waiting all the time is for the first batch of data but as soon as the CPU release the first batch of data to the GPU or the TPU the CPU start to continue working preparing the second batch of the era what is happening is because the GPUs normally are much faster than the CPU is possible than the GPU finish before the CPU prepar the second batch of data but the time that the GPU is waiting is smaller so we will have always the CPU as soon is released the first batch of preparation of thea start with the second start with the third so in this time in this way we maximize the usage of our resources so how we are able  
   
 

### 02:42:00 {#02:42:00}

   
**Concepcion Diaz:** to implement this software pipelining with the dataset API if we start from here that was the vanilla implementation PR what is that at the beginning to be able to do this function we need to specify how much we want to use in the buffer of the CPU of the memory to be able to prepare the data in advance so at the beginning need some kind of how work to define well this parameter because this is the amount of examples that you can put in memory to be able to start to prepare the data before the GPU start the training but now we will see that the system will find this value automatically for us when we use the datet API we will specify one parameter that is called autotune. And when we specify this autotune parameter the system automatically will find the best value for us. So with that we are doing the software pipelining. Another staff as I mention to you when we are working with CPU and GPU the data transformations are performed by the CPU and how the data transformation are performed are sequentially. A lot of time when we want to prepare the data some of these data transformations can be performed in parallel. So this is something that is called parallel transformation. So with that what we will do is modify how the CPU will perform all the different transformations of the input data and if some of them can be performing parallel will be performing parallel to be much more faster.  
   
 

### 02:44:05 {#02:44:05}

   
**Concepcion Diaz:** So again if this is the implementation that we have before in which we have the vanilla plus the prefetch. Now to be able to do this parallel transformations we only need to add this parameter number of parallels. Again we need to have some kind of knowledge to be able to specify the correct value for this argument but now with autotune the system will find this best value for us and the last thing that we can do is the parallel extraction what is that a lot of time when we need to read from Google cloud storage because we are training with big amount of data how the system read is imagine that we have big data sets splitting multiple files. How the system works is when we make the extract first it read always all the batch examples from the same file. Take this, transform this and pass to the GPU. Then go to the same file and read from the next batch of examples. Transform them, them and pass to the GPU. When we have parallel transformation we are using the multitread nature of the CPUs. So instead of reading all the examples sequentially from the same file if we have our data set split across different files because it's a super big data set when we specify parallel extraction instead of reading all the examples sequentially from one file and when one file is exhausted we go to the second file what the system will do is using the multithread read examples per each of the different files.  
   
 

### 02:46:05

   
**Concepcion Diaz:** So we will have at the beginning the first batch size will be taking from reading from multiple different input files. So in this case we can use the multiread nature of the CPU and this will be faster. So how we are able to do parallel extraction in this case we need to add two commands. First is here we will pass a list of files because as I mention this is only able to do that when we have multiple files that contain our data set and also you see that we have not only this list of files also we have this command this interli and again in the past we need to have this kind of knowledge about the hardware but now blah blah blah blah blah We specify autotune and need to specify any of these parameters and to be frank with you I don't have any idea about which are the best values for that. It's very hard to know that unless you are working at a super low level with the hardware it's always the recommended way to specify autotune. So this is how we are able to work with the dataset API to read data that exist outside of memory and exist in a external bucket. But also for example you can also create a data set with a dataset API with data that exist in memory. So for example I can have a CSB file and also I can transform this CSB file into a TF data set but in this case we are reading from memory so it's much more easy.  
   
 

### 02:47:59 {#02:47:59}

   
**Concepcion Diaz:** So now what we will do is if you want I will give you a small break of 10 minutes and then if you go to So first of all clear perfect so Yeah, exactly what we will do now if we go.  
**Danilo Castro:** Ra, Now it will become clear.  
**Concepcion Diaz:** Yeah, for sure. For sure. Ah, sorry. This is not the project. Give me one second. I need to go to our to our project for the second because I close my project when I reset. Give me one second I will find my project. So now we need to go to warb not to colab enterprise. So it's possible that if you don't run the notebook during the last hours, the notebook automatically sat down because you pay for the time that the notebook is the compute engine machine is on. So this is why it automatically down. So that is the case first you need to start again the machine. will jupiter lab and will you to the location of Come So We already have done this. So now we need to solve the datet API. So just to show you how we are able to go there we need to go to ASL ML immersion inside of here we need to go to notebooks and we are working now in this first block we are in this introduction to tensor flow folder and inside of here if we go to solutions Now you see here this datet API okay so you will see how we are able to create a datet API working from memory but also reading from disc and we I will give you 25 minutes to check this lab by yourself but then we will review the  
   
 

### 02:53:43 {#02:53:43}

   
**Concepcion Diaz:** lab So let me put a timer of 25 minutes. And then we will review together.  
**Apresentação de Concepcion Diaz:** Ora Ora Tú Er Er  
**Concepcion Diaz:** So let me share my screen. So let's see how we are able to optimize how we load and process the data with this dataset API. So we will see how we are able to use this data set API with data that exist in memory but also reading data from disc. And for sure this TF data works also with other frameworks jacks or pch is not only with tensor flow. So was part of the ecosystem at the beginning but now it's able to work with other kind of frameworks. So here we just import the different libraries and first we will work with the a small example the toy example that we used yesterday when we create the linear regression problem working with tensor flow as the core python level. So we will create this stupid data set that will be composed of x values between 0 and 9 and y will be 2x \+ 10\. So we create this data set as we create this in the previous lab. And now what's happen? Now we want to create the dataset. When we are working with the dataset API always in the dataset API what the system responds is size of examples and what is an example will be a dictionary that contains all the different features.  
   
 

### 03:21:22 {#03:21:22}

   
**Concepcion Diaz:** features will be express as key value so we will have size of examples that will be the features and the label of different b size of examples. So always when we are working with the dataset API you will see that it return examples that are in the format of features and label. So if you look here first we will create the datet but from memory why because this is a super stupid data set that we just create. So if we here we have x we have this tensor and we have y that is another super small tensor but how we are able to transform that into a datet so we will use the datet API and as I show you here when the data is something that fits into memory we will use this from transfer for slides and How it will be represent as I said will be a bad size of examples in which the example will be the features and the labels. One second because the Alexa start to in my house. Alexa calla. Ok. So here is how it will create this datet API. So exactly what we are doing here. What we are doing here is we are taking this X and this Y and we combine them in bad size of examples in which the example will be the input coma the output. So here you see that also we can specify okay when you create these dataset API the batches which size you want to have.  
   
 

### 03:23:29 {#03:23:29}

   
**Concepcion Diaz:** So this will be how much of them we want to pass in each iteration and also we can specify how many epoxs we want to create. Remember epoc is when we pass across all the data set. So if I specify that I want to run this during three epox we will pass each of the examples three times. Drop reminder equal true means that if I have for example something like this in which I have 10 values and I specify size of three I will have three elements three elements three elements and the last one will be drop because it's less than batch size. So this is drop reminder equal true. If you specify drop reminder equal false, the last iteration will have a small amount of elements. So if now we run that and here imagine that I create a data set using the dataset API using this data over two epox with B size equal 3\. the format features labels and here is the batch size. So this is why let me because here is hard code. So this is just for testing but imagine that instead of B size 3 epoc 2 I specify B size 5 epoc 3\. I am a stupid. We will have something like this. We will have batches of five input label input label input label. So always the datet API is how it return.  
   
 

### 03:25:29 {#03:25:29}

   
**Concepcion Diaz:** But what's happen here? are scenario will have different features because we have different features that are each of the different columns and the different values. So how the inputs will be expressed we will see in few minutes will be like a dictionary that Olivia that contains the name of the feature and the value for that feature. So once we have these datas that API created so now we are able to instead of using the data like CSB files we are ingesting the data like a data set API but this is a very basic example working at the very low level of tensor flow but in reality when we are in production we will want to read data from disc so imagine that in this case we have created these different CSB files. Ok we have a train CSB file, validation CSB file and a test CSB file. So imagine that we want to work with these different files. The first thing that we need to do is we need to extract this file. So we need to read this file. So in this case we pass the path to where these files exist. And now you see that now there are not CSV file. Now they are transformed in dataset files. So always when we are working with the dataset API the dataset API create an iterator every time that we execute that it take size of examples and pass it to training.  
   
 

### 03:27:21 {#03:27:21}

   
**Concepcion Diaz:** So this is why here if I specify take two I am saying do this job two times so take two elements and look what we have here as I mention to you what we will have here is how the data set API read data will be inputs labels but how the inputs are expressed will be like a dictionary in which we will have the name of the feature and the value per each of these different features. Okay. So this is why we have name of the feature and value for each of these different features. So for example fair amount that in this case is the label is this value. Pick up the time is this value. Pick up longitude is this value. So this is how it is pass but these are not in the format that we expect because as I mentioned to you how the system needs to return that is like examples that will be features comma label and in this case the label is at the beginning so it's not exactly in the format that we want to have so this is why we need to transform this data so in this case we make the first kind of transformation the first thing that we want to do is use this function that we will split a row separating by a comma. So this is why now we see this first transformation and as I mention because I put take two we have two different examples we are having two interactions and you see that we have each of these different examples but is not yet in the format that we expect because we have everything mix so what we want to needensors with data API as I mention to you need to produce the output in the format that the system expect so this is what the system expect this is what we need to pass for training.  
   
 

### 03:29:50 {#03:29:50}

   
**Concepcion Diaz:** We need to pass batch size of features comma label bat size of examples and how we express each example would be with a tle that will be features comma label so we see that here we are reading this data is transformed into tensors but is not yet in the format that we expect so this is why we need to perform all the different transformations because also as I mention to you how the system expect is a dictionary with the name of the features as key value pairs and then the label. So this is why we need to read from the data set which are the values which are the names that correspond to each of these different values and then we will transform that in the format that the system expect. So look how the system expect that will be features label and per all of the features also we need to specify which is the name of each of the different features. This is why if we are doing something like that we can specify how many batches we want to pass in each iteration of the datet API. So in this case if I specify B size of four every time I will pass four examples in which this are the different features and the others are the different labels. Why I have two? Because I specify here take two but in each iteration of this iterator we will pass size of examples in the format of featurea label also what's happening here what is happening here is now we are reading the examples in order so a lot of time we want To perform all these different transformations we need to perform an action that is called suffeline that is mix all the examples to doesn't have the examples in order because this data set API will extract size of examples we want to have all the examples mixed so this is what we are doing here with the suffoline  
   
 

### 03:32:21 {#03:32:21}

   
**Concepcion Diaz:** we will specify that we want to mix each of these different examples but what's happen we want to do the suffeling are training are validation here kind of trick in which we will use the same function but we have an extra parameter that will be if we are in training or we are in evaluation why because we want to do the shffle only in training but if we are in evaluation we don't want to the but I am able to reduce the same fring in which we will do theffing and also for validation in which we will not make the suffoling and also you see here that I pass the batch size that in this case I put two so this is why in each iteration we will pass batch size of examples. So these are the input features of the first example and this is the label. These are the input features of the second example and this is the label. Imagine that here instead of specifying two for what size I specify four. In each iteration I will pass four examples. First example, first label second example second label third example label for example for label. So you see that we are creating that in a way that we can customize these parameters and when training we will perform theffeling but when we are not doing training we don't need to perform the suffeling but we are able to use exactly the same function and as we mention we are able to use a lot of different functionalities to performance datet API so we are not using the software pipelining or we are not using the parallel reads or we are not using the parallel transformations but also we are able to perform all these different functionalities to improve the performance using the datet API so just here you  
   
 

### 03:34:48

   
**Concepcion Diaz:** can see how we are able but I don't want to spend too much time in kind of operations because something that we will really doesn't need to do but here you can see how in terms of timing we are able to perform all for example in this case the heavy map operation what we want to do here is if we want to perform multiple transformations that are done by the CPU that is done in a sequential way what we want to do is be enable to execute them in parallel. So here you see that we are doing this heavy parts CSV file is done in sequence. So we are making the transformation just in sequence to transform the data but here we just apply this argument number of parallel calls to be able to do this task in parallel and I speci if I autotune and the system will find the best values for us so if I submit that before to pass this CSB that is split each of the different elements and separate the feature and the label because here we are doing a very small transformations but we have 23 and here we have only five because the system in parallel is able to separate each of the different elements and put first the features and then the label and is just adding this number of parallel calls and this autune parameter we are vector operations doing we will be able to also reduce from 5 to one here when we want to load the data remember that I mention to you that we are able to load the data in parallel using the multireads so just this is just to show you how the dat API works But is something that you will not need to do because also I don't want to spend too much time here because in the new 3 they will create a new library to perform input data pipelines in a much  
   
 

### 03:37:15 {#03:37:15}

   
**Concepcion Diaz:** more easy way. So this is just to show you how we are able to do that. So also remember that what we want to do here is first read the data, preprocess the data and pass to train and while the training is done we start to be processing the second block of data and we keep this data in the cash. And the final solution that we have here is what I mention to you that if we have our training data that is split across multiple CSVs instead of reading first one CSV and then go to the second and then go to the third we can use the multiread to read in parallel examples across all of them. So you see how if we first we perform the transformation in the CPU and then the training and not in parallel is 42 seconds and when we prefetch the transformation is pass to three and in the interl we will see how first we will not use interle and when we use interle is when we are reading in parallel across all of them and then this will be also much more faster and much more efficient. So this is just to show you how we are able to work with this datet API. But as I mention don't wait too much time on it because the Kas team is creating a new way to create these input pipelines. But what is important for me is that you need to understand that always when we are working with the dataset API we always need to return examples in the format of bat size of features coma labels and always create an iterator every time that you execute the data set goes and return the features and label with B size.  
   
 

### 03:39:27 {#03:39:27}

   
**Concepcion Diaz:** So if I specify B size 64 it will go to disc it will extract 64 examples and will perform the transformations and will return 64 combinations of features com label to the GPU to perform the training. Okay, this is clear. Cool. But as I said, don't wait. to much time with the code. So before we move to feature engineering, let's make a recap of everything that we have seen till now. Okay. We are creating our first neural networks with Kas and we already have seen not only the sequential API in which we only have one set of inputs and one unique set of outputs. We are able to create much more complex architectures with the functional API. And we saw that in the functional API first we need to define the layers and second when we have defined the layers we create the model in which we can pass the list of the input layers because we can have multiple of them and the list of the outputs layers but then the compile and the training and valuation exactly so when we start with the sequential API yesterday we just solve a linear regression problem in which remember in the output layer we have only one neuron and activation function equal linear today we have seen how we are able to work with binary classification problems in which the activation neuron andation sigmoid that will always value between zer and one so we need to define the logic the threshold to belong to one class or to another and also we see the multicass classification problems and we saw that when we are training a neural network when we are working with linear regression problem gradient descent the l function that is using is mean square error but when we  
   
 

### 03:42:28 {#03:42:28}

   
**Concepcion Diaz:** are working with classification problems the l function is different is called the categorical crossentropy and when we are working with multicass classification problem always the number of output neurons will equal to the number of output classes but here we saw two scenarios if the output can only belong to one class the activation function will be soft max that has the property that the sum of all the probabilities is equal to one so the output will correspond to the neuron with the highest probability but if we are able to have multiple neurons activated because the output can belong to multiple classes we will also we have seen how until now we have trained the model just in memory but today when we have the model train we serialize this model we save it and then we are able to load this model and predict with this model and also we see how we are able to use different callbacks to improve the training. So we use the checkpoint callback. We saw also the early stopping callback and also we see how we are able to work with tensor board to be able to have a graphical representation of how the training process is working. So we work with this callbacks and then now what we are starting to do is okay until now we have all the data into memory when we want to read data outside of memory we want to create efficient input pipelines. So we will work with the dataset API that will perform an ETL job will extract when it extract will transform the data and then we load the data into the GPU to perform the training and the transformations normally are performed by the CPU and always when we use this dataset API The data that is load into the GPU always is in the format of batch size  
   
 

### 03:45:17 {#03:45:17}

   
**Concepcion Diaz:** of examples and how the examples are represented will be features. the size of each of the different features a list of labels per each of the different examples and also we are able to perform different kind of transformations and different kind of operations to try to do this job in a much more efficient way but as I mention now will make our life much more easy and create a better way to do this input pipeline in a much more easy and understandable way because everybody recogniz that the dat API is not intuitive. So what we will do tomorrow tomorrow we will start to see okay until now also we are working just with the r and with the ring the training but a lot of time we need to perform feature engineering techniques to be able to produce better data before we pass this data to train the model. So we will see that to perform feature engineering in a super easy way we will use the kasrocessing layers. So until now we already have done some feature engineering like normalization and one hot encoding but we have performed them using python functions or cycl functions. So we will see how we are able to perform this kind of tasks using Kas preprocessing layers and also we will talk about another kind of feature engineering techniques like feature cross and embeding layers. So when we finish this part of feature engineering what we will do is then we will move to work with vertex AI.  
   
 

### 03:47:42 {#03:47:42}

   
**Concepcion Diaz:** Why? Because until this point we are training the models in the notebook or in the colab enterprise just in memory of this machine. So then we will move to talk about vertex AI. So we will see how we are able to train a scale using the vertex AI training service and how we are able to deploy in the cloud using the vertex AI prediction service. But before we start to make this training and prediction at scale in the cloud, something that is mandatory is that we need to have the training code inside of a container. Is mandatory that we need to have the training code in size of a container before we are able to submit the training and the prediction service job. So this is why to be able to have our training code and petize this training code in a container I will make a brief introduction about docker and how to work with containers because I know that for some of you based on the prerequisite information is something that you are not very familiar so we will talk about how we are able to dockerize our training code in a container training vertex AI training service and the vertex AI training service we will have the model safe in a Google cloud storage bucket and this model saved in this Google storage bucket then using the vertex AI predictions What we will do is we will go to pick the train model and then we will deploy this train model under one endp. So when we have already deployed this train model under one endp we will be able to submit calls and we will get the response from models that will be hold into the cloud. Clear perfect super so that we finish today class.  
**Luan Jesus:** Não.  
**Marcus Vieira:** Vai, vai.  
   
 

### A transcrição foi encerrada após 03:51:04

*Esta transcrição editável foi gerada por computador e pode conter erros. As pessoas também podem alterar o texto depois que ele for criado.*