# 📝 Anotações

14 de nov. de 2025

## Sul America: Google Cloud Advanced Solutions Lab for AI/ML

Convidados [Concepcion Diaz](mailto:condiaz@google.com) [Oleksandr Saienko](mailto:osaienko@google.com) [ASL Operations](mailto:asl-operations@google.com) [Danilo Jose de Castro Junior](mailto:danilo.junior@sulamerica.com.br) [Fabio Andreotti](mailto:fandreotti@google.com) [alexandre.neto@sulamerica.com.br](mailto:alexandre.neto@sulamerica.com.br) [allan.barbosa@sulamerica.com.br](mailto:allan.barbosa@sulamerica.com.br) [anderson.valerio@sulamerica.com.br](mailto:anderson.valerio@sulamerica.com.br) [felipe.barbosa@sulamerica.com.br](mailto:felipe.barbosa@sulamerica.com.br) [Hercules Guidone Junior](mailto:hercules.guidone@sulamerica.com.br) [luan.jesus@sulamerica.com.br](mailto:luan.jesus@sulamerica.com.br) [Matheus Azevedo Barbosa](mailto:matheus.barbosa@sulamerica.com.br) [rodrigo.perlin@sulamerica.com.br](mailto:rodrigo.perlin@sulamerica.com.br) [silvia.gomes@sulamerica.com.br](mailto:silvia.gomes@sulamerica.com.br) [pedro.abrantes@sulamerica.com.br](mailto:pedro.abrantes@sulamerica.com.br) [Sulamerica | ASL | \[v AMER - 25 - 003\]](mailto:vamer.25.003@asl.apps-eval.com) [herbert.murano@sulamerica.com.br](mailto:herbert.murano@sulamerica.com.br) ~~[Wanja Hvorov](mailto:wanjah@google.com)~~ ~~[Daniela Kwaks](mailto:dkwaks@google.com)~~ ~~[Miriam Ramos](mailto:miriamramos@google.com)~~

Anexos [Sul America: Google Cloud Advanced Solutions Lab for AI/ML](https://www.google.com/calendar/event?eid=MGN1cDQ4Y201bHU2dG1pdGdobnUxNDVncThfMjAyNTExMTRUMTIwMDAwWiBrbWFuZnJlZG9uaWFAZ29vZ2xlLmNvbQ) 

Registros da reunião [Transcrição](?tab=t.72av713in51r) 

### Resumo

Concepcion Diaz iniciou a reunião detalhando o plano de aula e, em seguida, explicou a afinação de hiperparâmetros em escala usando o Vertex AI Vizier, descrevendo os métodos de pesquisa em grade, pesquisa aleatória e otimização Bayesiana, e delineando as quatro etapas para realizar o processo no Vertex AI. Oleksandr Saienko deu continuidade ao tópico de Redes Neurais Convolucionais (CNNs), revisando técnicas de regularização, especialmente o *dropout* em resposta à pergunta de Anderson Valerio da Silva e Pedro de Abrantes Fernandes, e explorou a estrutura das CNNs, a hierarquia de características e a implementação de *transfer learning* e *fine-tuning* com discussões sobre *backbone* e agendamento da taxa de aprendizagem, com contribuições de Danilo Jose de Castro Junior e Herbert Muraro. A discussão culminou com a introdução do *framework* MediaPipe por Oleksandr Saienko para implantação de modelos em dispositivos *edge*.

### Detalhes

*Tamanho das anotações: Padrão*

* **Discussão Inicial e Plano de Aula** Concepcion Diaz iniciou a reunião em uma sexta-feira, observando a ausência de três estudantes e planejando dar mais três minutos antes de começar. Concepcion Diaz informou que a ordem da aula seria alterada devido a um problema com Oleksandr Saienko, que estava no táxi. O plano era começar com Concepcion Diaz ensinando a afinação de hiperparâmetros, a parte que faltava, e depois Oleksandr Saienko continuaria com CNS ([00:00:00](#00:00:00)).

* **Introdução à Afinação de Hiperparâmetros (Hyperparameter Tuning)** Concepcion Diaz explicou que o único tópico que faltava era como realizar a afinação de hiperparâmetros em escala usando o GCP, uma tarefa crítica. Foi feita uma distinção entre parâmetros (os pesos encontrados durante o treinamento) e hiperparâmetros (valores definidos antes do treinamento, como taxa de aprendizado e tamanho do lote). Concepcion Diaz enfatizou que escolher os melhores hiperparâmetros é essencial para evitar treinamento muito lento ou resultados subótimos (como saltar o melhor valor) ([00:02:45](#00:02:45)).

* **Métodos de Afinação de Hiperparâmetros** Concepcion Diaz descreveu três abordagens para encontrar os melhores valores de hiperparâmetros: pesquisa em grade (grid search), pesquisa aleatória (random search) e otimização Bayesiana (Bayesian optimization). A pesquisa em grade é uma abordagem de força bruta, exigindo o treinamento de um modelo diferente para cada combinação, o que a torna lenta e cara; por exemplo, 16 modelos para dois hiperparâmetros com quatro valores possíveis cada ([00:07:21](#00:07:21)). A pesquisa aleatória é mais rápida e barata, pois treina um número máximo especificado de modelos, selecionando combinações aleatoriamente, mas corre o risco de ignorar a melhor configuração ([00:09:49](#00:09:49)).

* **Otimização Bayesiana e Serviço Vertex AI Vizier** Concepcion Diaz apresentou a otimização Bayesiana como o melhor dos dois mundos, pois garante encontrar os melhores parâmetros sem treinar todas as combinações ([00:09:49](#00:09:49)). A otimização Bayesiana começa aleatoriamente apenas na primeira iteração, mas depois usa o conhecimento das iterações anteriores para selecionar os hiperparâmetros subsequentes. Concepcion Diaz destacou que o Vertex AI Vizier é o serviço do Google dentro do Vertex AI que automatiza esse processo para a afinação de hiperparâmetros. Por padrão, a otimização Bayesiana é usada no Vertex AI para afinação ([00:12:26](#00:12:26)) ([00:29:18](#00:29:18)).

* **Passos para Realizar a Afinação de Hiperparâmetros no Vertex AI** Concepcion Diaz delineou os quatro passos para usar o serviço Vertex AI Vizier: 1\) Preparar o código tornando os hiperparâmetros argumentos de linha de comando. 2\) Configurar a forma de relatar métricas (usando retornos de chamada como \`HPT callback\` para Keras ou a biblioteca \`cloud ml hypertune\` para outros frameworks). 3\) Configurar um trabalho personalizado (\`custom job\`) usando o Python SDK. 4\) Envolver o trabalho personalizado em um trabalho de afinação de hiperparâmetros (\`hyperparameter tuning job\`) e enviá-lo ([00:15:43](#00:15:43)) ([00:22:27](#00:22:27)). O trabalho de afinação de hiperparâmetros executará vários trabalhos personalizados (tentativas) para encontrar os melhores hiperparâmetros ([00:18:14](#00:18:14)).

* **Configuração e Relatório de Métricas** A etapa de preparação de código envolve o uso de uma biblioteca como \`argparse\` para que o serviço Vizier possa passar diferentes valores de hiperparâmetros para o código de treinamento em cada tentativa ([00:18:14](#00:18:14)). A biblioteca \`cloud ml hypertune\` é usada para relatar métricas de desempenho ao serviço Vertex AI, especificando se a métrica (como precisão ou erro quadrático médio da raiz de validação) deve ser maximizada ou minimizada ([00:20:12](#00:20:12)). Concepcion Diaz enfatizou que o Vertex AI adicionará um \`trial ID\` ao diretório de saída base para garantir que os resultados de cada tentativa sejam armazenados separadamente ([00:24:47](#00:24:47)).

* **Definição do Trabalho de Afinação de Hiperparâmetros** Para a etapa final, o trabalho de afinação de hiperparâmetros encapsula o trabalho personalizado e define o escopo da pesquisa ([00:24:47](#00:24:47)). Os componentes principais incluem o trabalho personalizado, a especificação da métrica (\`metric spec\`) que deve corresponder exatamente à string de métrica relatada, e a especificação de parâmetros (\`parameter specs\`). As especificações de parâmetros definem os hiperparâmetros a serem ajustados, seus tipos de dados (por exemplo, duplo, inteiro, discreto) e a escala de pesquisa (logarítmica ou linear) ([00:26:44](#00:26:44)) ([00:32:02](#00:32:02)).

* **Configurações de Execução e Próximos Passos Práticos** Concepcion Diaz discutiu a forma como a otimização Bayesiana pode ser executada sequencialmente ou em paralelo, usando \`max trial count\` (número máximo de modelos a serem treinados) e \`parallel trial count\`. Se o \`parallel trial count\` for 1, a execução é sequencial, usando o conhecimento da tentativa anterior, mas se for maior que 1, as primeiras tentativas são executadas aleatoriamente em paralelo para obter resultados mais rápidos ([00:29:18](#00:29:18)). Concepcion Diaz concluiu a apresentação informando que a próxima etapa é começar o laboratório prático, que exige tempo devido ao treinamento de vários modelos em paralelo ([00:32:02](#00:32:02)).

* **Configuração e Execução de Tuning de Hiperparâmetros** Concepcion Diaz explicou o procedimento de 25 minutos para o laboratório e revisão de código, após o qual o grupo revisaria e continuaria o treinamento de CNN. Eles detalharam as quatro etapas do tuning de hiperparâmetros, incluindo a necessidade de refatorar o código para o serviço de treinamento Vertex AI, garantindo que os dados estejam em um bucket do Google Cloud Storage ([00:35:08](#00:35:08)). Concepcion Diaz enfatizou que a configuração do modelo está em \`model.py\` e os argumentos de linha de comando do hiperparâmetro são passados em \`task.py\` ([01:02:48](#01:02:48)). Concepcion Diaz também mencionou que o envio do job de tuning de hiperparâmetros faria com que ele aparecesse em "hyper parameter tuning job" no Vertex AI ([01:04:52](#01:04:52)).

* **Detalhes do Job de Tuning de Hiperparâmetros** Concepcion Diaz descreveu como o sistema BCRL passará todos os trabalhos de tuning de hiperparâmetros em tempo de execução e usará o algoritmo de otimização Bayesiana, que pode ser modificado para grid search ou random search. Concepcion Diaz explicou que o job especifica um máximo de dois modelos de teste paralelos, e os dois primeiros são aleatórios, mas os subsequentes usarão o conhecimento das iterações anteriores. Eles observaram que a métrica monitorada é o erro quadrático médio de validação (validation root mean square error), que é reportado usando os callbacks do Keras ([01:04:52](#01:04:52)).

* **Revisão e Transição para CNNs** Concepcion Diaz confirmou que os dois primeiros blocos, incluindo a introdução ao TensorFlow e o "building ML immersion folder", foram concluídos. Concepcion Diaz pulou o laboratório de "advanced feature engineering" porque as técnicas foram abordadas no laboratório de job de treinamento do Vertex AI, evitando repetição. Eles passaram a palavra para Oleksandr Saienko para continuar com modelos de imagem ([01:07:18](#01:07:18)).

* **Revisão de Redes Neurais Convolucionais (CNNs)** Oleksandr Saienko iniciou uma revisão sobre redes neurais convolucionais (CNNs), relembrando a sessão anterior onde começaram com um modelo linear simples para classificação de imagens. Eles revisaram o uso da função softmax para a camada de saída para obter uma distribuição por classe e a função de perda de entropia cruzada ([01:09:05](#01:09:05)). Oleksandr Saienko também mencionou a avaliação usando a acurácia para classes relativamente balanceadas e a introdução da função de ativação e uma camada oculta adicional para criar uma rede neural profunda ([01:12:32](#01:12:32)).

* **Técnicas de Regularização em Redes Neurais Profundas** Oleksandr Saienko fez uma pergunta sobre a técnica de regularização mais apropriada para redes neurais profundas, citando dropout, regularização L1 e regularização L2. Anderson Valerio da Silva e Pedro de Abrantes Fernandes responderam "Dropout". Oleksandr Saienko confirmou que o dropout é a melhor opção para evitar overfitting, especialmente em redes neurais profundas ([01:12:32](#01:12:32)).

* **Dropout em Treinamento e Inferência** Oleksandr Saienko discutiu a implementação do dropout e perguntou o que acontece durante o tempo de inferência se o dropout for usado durante o treinamento. Eles explicaram que, embora durante o treinamento as unidades sejam aleatoriamente desativadas para cada amostra de treinamento, na inferência todos os neurônios são usados. A única diferença durante a inferência é que os pesos são ajustados por uma fórmula que envolve a taxa de dropout ([01:14:23](#01:14:23)).

* **Diferença entre Redes Neurais Totalmente Conectadas e CNNs** Oleksandr Saienko destacou que o principal diferencial das CNNs é a nova técnica de extração de características baseada em convolução. Eles explicaram que redes neurais profundas totalmente conectadas não são eficientes para imagens devido à grande quantidade de pesos e baixa acurácia. Oleksandr Saienko indicou que as CNNs automatizam a engenharia de características que historicamente era feita manualmente ([01:17:51](#01:17:51)).

* **Estrutura e Funcionamento das CNNs** Oleksandr Saienko descreveu que as CNNs são divididas em duas partes: a parte de extração de características, que contém camadas convolucionais e de pooling (backbone), e a parte de classificação, que geralmente consiste em camadas totalmente conectadas ([01:17:51](#01:17:51)). Oleksandr Saienko explicou que a convolução detecta diferentes tipos de características, como bordas horizontais e verticais, com diferentes kernels produzindo mapas de características distintos. A ideia é usar vários kernels para extrair um conjunto de canais de características da imagem original ([01:20:13](#01:20:13)).

* **Hierarquia de Características e Convolução** Oleksandr Saienko explicou que as camadas convolucionais são empilhadas em uma hierarquia de características, onde as primeiras camadas aprendem características simples (linhas, ângulos), e blocos subsequentes usam essas características simples para criar características mais sofisticadas e complexas. Oleksandr Saienko confirmou que o processo de deslizar o kernel pela imagem é chamado de convolução ([01:22:39](#01:22:39)).

* **Tratamento de Canais e Kernels** Oleksandr Saienko detalhou que em imagens coloridas (RGB), o kernel deve conter o mesmo número de canais que a imagem de entrada (três canais), embora o kernel em si seja chamado de Convolução 2D, sendo na prática um tensor 3D ([01:24:54](#01:24:54)). Oleksandr Saienko explicou que se houver 16 kernels, serão gerados 16 mapas de características que se tornam os 16 canais de entrada para a próxima camada convolucional. Eles também exploraram o parâmetro de padding, que adiciona pixels nas bordas da imagem para manter o tamanho do mapa de características de saída igual ao da imagem de entrada ([01:27:42](#01:27:42)).

* **Configuração de Camadas Convolucionais** Oleksandr Saienko revisou os parâmetros configuráveis na camada Conv2D, como o número de filtros (canais de saída), tamanho do kernel, padding (com "same" mantendo a mesma forma de entrada) e o tamanho do passo (stride) para mover a janela convolucional ([01:29:41](#01:29:41)).

* **Convolução e Max Pooling** Oleksandr Saienko explicou o conceito de convolução, onde um kernel se move com um passo (stride) de um, como mostrado na animação, para criar um mapa de características. Eles descreveram o pooling, especialmente o max pooling, como uma técnica de redução de dimensionalidade que retém o sinal mais forte do mapa de características anterior, tipicamente usando um kernel de 2x2 para reduzir a informação de entrada em 75% e o tamanho da saída ([01:32:42](#01:32:42)). Eles notaram que o max pooling 2D no Keras requer a especificação do tamanho do pool e do passo (strides), que define a velocidade com que a janela se move ([01:35:25](#01:35:25)).

* **Implementação de Redes Neurais Convolucionais (CNN)** Oleksandr Saienko apresentou a implementação de uma CNN para classificar imagens em escala de cinza de 28x28 pixels ([01:38:01](#01:38:01)). Eles demonstraram como diferentes filtros podem detectar bordas horizontais e verticais, gerando mapas de características. A arquitetura proposta da CNN inclui blocos convolucionais seguidos por camadas de max pooling para reduzir as dimensões, e então uma camada flatten seguida por camadas densas (fully connected) para o treinamento do modelo usando as características extraídas. Oleksandr Saienko encorajou os participantes a construírem o modelo por conta própria, usando a aba de soluções como referência, e reservou 20 minutos para o trabalho prático ([01:41:15](#01:41:15)).

* **Análise do Modelo e Resultados da CNN** Oleksandr Saienko revisou o resumo do modelo, destacando que as camadas convolucionais têm um número pequeno de parâmetros porque os pesos são compartilhados pelo kernel em toda a entrada, enquanto as camadas de max pooling não têm parâmetros. Eles observaram que a arquitetura da CNN proposta alcançou uma precisão de 99%, o que é significativamente superior às soluções anteriores baseadas em redes neurais profundas (DNN) sem convolução ([01:46:35](#01:46:35)). Eles também mostraram exemplos de amostras "estranhas" ou ruidosas onde o modelo não conseguiu produzir bons resultados e apresentaram visualizações dos 16 kernels aprendidos durante o treinamento e os mapas de características resultantes das diferentes camadas convolucionais ([01:49:03](#01:49:03)).

* **Exercício Laboratorial e Próximos Tópicos** Oleksandr Saienko sugeriu que os participantes passassem 25 minutos no laboratório, experimentando diferentes arquiteturas de rede, como adicionar ou excluir camadas convolucionais e densas, para entender o impacto. Eles mencionaram que o próximo tópico seria *transfer learning* e *fine tuning*, que é mais próximo de casos de uso reais e requer uma compreensão sólida das camadas convolucionais e densas ([01:52:13](#01:52:13)).

* **Introdução ao Transfer Learning** Oleksandr Saienko apresentou o conceito de *transfer learning* (aprendizado por transferência) como uma forma de abordar a necessidade de grandes quantidades de dados e tempo para treinar modelos de imagem do zero. Eles explicaram que, em vez de usar a inicialização de pesos aleatória, o *transfer learning* envolve a reutilização de um modelo pré-treinado em um grande conjunto de dados genérico (como o ImageNet, que contém milhões de imagens e milhares de classes) para inicializar um modelo para um caso de uso específico ([02:22:41](#02:22:41)). Isso torna o treinamento mais fácil e menos demorado, pois os filtros pré-treinados já são "mais ou menos bons" e aplicáveis ([02:25:17](#02:25:17)).

* **Aplicação e Desafios do Transfer Learning** Oleksandr Saienko discutiu como um modelo pré-treinado em um conjunto de dados geral, como o ImageNet, pode ter recursos aplicáveis para tarefas mais específicas, como classificar gatos ([02:25:17](#02:25:17)). O desafio principal é "onde cortar" a rede pré-treinada para ajustar o número de classes de saída, por exemplo, de 1000 para apenas 10, para que corresponda ao caso de uso específico ([02:28:05](#02:28:05)).

* **Classificação de Imagens e *Transfer Learning*** Oleksandr Saienko e Danilo Jose de Castro Junior discutiram a diferença entre as camadas iniciais e finais de uma rede neural convolucional, sendo as primeiras mais gerais para extração de características e as últimas mais específicas para a tarefa de classificação. Oleksandr Saienko concordou que a classificação é mais específica e que a ideia geral do *transfer learning* é que as características devem ser semelhantes se houver tipos de conjuntos de dados parecidos, como os de imagens de gatos, por exemplo ([02:30:19](#02:30:19)). Danilo Jose de Castro Junior reiterou que o processo da rede neural começa com uma grande quantidade de dados, que são filtrados para se tornarem mais específicos no final ([02:33:00](#02:33:00)).

* **Reutilização de Camadas em *Transfer Learning*** Herbert Muraro questionou a possibilidade de combinar recursos de diferentes camadas, como juntar uma camada que reconhece olhos com outra que reconhece cabeças, para reconhecer uma cabeça com olhos. Oleksandr Saienko explicou que este processo é automatizado dentro da rede, e que os filtros se tornam cada vez mais específicos à medida que se movem do *input* para o *output* da rede ([02:33:00](#02:33:00)). Herbert Muraro perguntou como reutilizar um modelo treinado para uma nova tarefa, como reconhecer letras (a e b) e dígitos hexadecimais, após um modelo ter sido treinado apenas para reconhecer dígitos manuscritos ([02:34:32](#02:34:32)). Oleksandr Saienko confirmou que, neste caso, poder-se-ia reutilizar os filtros de *input* e treinar apenas as camadas de *output* ([02:36:18](#02:36:18)).

* ***Fine-Tuning*** **e Estratégias de Treinamento** Oleksandr Saienko descreveu a estratégia de cortar a rede original, reutilizar o conjunto de camadas de convolução (para extração de características genéricas) e adicionar uma rede totalmente conectada própria, o que permite usar menos dados rotulados. Ele mencionou que o conjunto de camadas de extração de características (*backbone*) geralmente pode ser usado "como está", mas pode ser ajustado (*fine-tuned*) se as imagens forem muito específicas ([02:38:05](#02:38:05)). A decisão de treinar ou não o *backbone* depende do tamanho do conjunto de dados: congelá-lo (*freeze*) é recomendado para conjuntos de dados pequenos, mas treinar o *backbone* (ajustando os pesos originais) pode ser necessário para conjuntos de dados grandes e com elementos específicos ([02:40:34](#02:40:34)).

* **Modelos Pré-treinados e *Caras Hub*** Oleksandr Saienko destacou que muitos modelos pré-treinados estão disponíveis em plataformas como Hugging Face, Kaggle e TensorFlow Hub (agora Keras Hub) ([02:40:34](#02:40:34)). Ele mostrou como o Keras Hub contém uma variedade de modelos para diferentes casos de uso, incluindo modelos ResNet para imagens e modelos BERT, e mencionou que eles usariam os modelos MobileNet ([02:42:54](#02:42:54)). A arquitetura MobileNet é especificamente projetada para inferência em dispositivos *edge* e é leve ([02:53:09](#02:53:09)).

* **Implementação de *Transfer Learning* e Riscos** Oleksandr Saienko explicou que é fácil usar o Keras Hub para adicionar o *backbone* (camadas de extração de características) a uma nova rede de classificação ([02:42:54](#02:42:54)). Ele enfatizou a importância da propriedade \`trainable\`. Se \`trainable\` for definido como \`false\`, o *backbone* é congelado e seus pesos não são alterados durante o treinamento. Descongelar o *backbone* (para *fine-tuning*) é arriscado, pois taxas de aprendizado inadequadas podem levar ao "esquecimento catastrófico" e destruir o modelo pré-treinado ([02:45:20](#02:45:20)). Ele recomendou começar com a prática de congelar o *backbone* e, se necessário, usar uma agenda de otimização para diminuir lentamente a taxa de aprendizado, prevenindo o esquecimento catastrófico ([02:47:30](#02:47:30)).

* **Demonstração Prática com Flores** O próximo laboratório demonstra o *transfer learning* usando um conjunto de dados de imagens de flores (cinco classes) ([02:47:30](#02:47:30)). O primeiro passo é construir uma rede convolucional simples do zero para comparação ([02:50:42](#02:50:42)). Em seguida, eles usarão o *backbone* do MobileNet, que foi treinado em milhões de imagens (ImageNet), e o utilizarão inicialmente em um modo congelado (*freeze*). O *backbone* do MobileNet tem quase 3 milhões de parâmetros ([02:53:09](#02:53:09)). Ao adicionar uma pequena rede de classificação própria, o número total de parâmetros treináveis (apenas 4.800) é muito menor do que os parâmetros não treináveis (quase 3 milhões) já aprendidos em outros dados. A fase final do exercício envolverá a exploração do *fine-tuning*, onde o *backbone* não é congelado, permitindo que os parâmetros sejam treináveis ([02:56:00](#02:56:00)).

* **Ajuste Fino do Modelo e Agendamento da Taxa de Aprendizagem** Oleksandr Saienko explicou a tarefa de realizar o ajuste fino e explorar os resultados, além de configurar um agendamento adequado da taxa de aprendizagem para evitar o esquecimento catastrófico. Ele sugeriu uma pausa de 40 minutos para permitir que o processo de treinamento do modelo fosse concluído, oferecendo-se para ajudar com quaisquer questões. Danilo Jose de Castro Junior agradeceu antes da pausa ([02:59:15](#02:59:15)).

* **Revisão do Treinamento do Modelo Inicial** Oleksandr Saienko perguntou sobre a conclusão do treinamento do primeiro modelo e a precisão obtida para as partes de treinamento e teste. Ele revisou o laboratório enquanto o modelo de alguns ainda estava sendo executado, com Anderson Valerio da Silva e Pedro de Abrantes Fernandes confirmando que estava em execução. Saienko expressou a intenção de explorar o *notebook* concluído enquanto o treinamento estava em andamento ([03:41:43](#03:41:43)).

* **Análise do Treinamento do Primeiro Modelo e Overfitting** Oleksandr Saienko observou que o primeiro modelo provavelmente apresentará *overfitting* após o treinamento, com uma diferença significativa entre a precisão de treinamento e validação. Ele atribuiu isso à necessidade de mais dados para treinar a rede a partir do zero, sugerindo que a rede estava memorizando elementos específicos em vez de extrair características relevantes, resultando em problemas com a camada de extração de características. Saienko previu que o segundo modelo, que usa um *backbone* pré-treinado, forneceria resultados muito melhores e um processo de treinamento mais rápido, pois apenas as últimas camadas seriam treinadas ([03:44:03](#03:44:03)).

* **Técnicas de Agendamento da Taxa de Aprendizagem e MediaPipe** Oleksandr Saienko detalhou que o ajuste fino pode ter resultados melhores com uma programação adequada da taxa de aprendizagem para evitar o esquecimento catastrófico, começando com uma taxa muito baixa e aumentando-a lentamente (fase de *warm-up*), e diminuindo-a lentamente ([03:44:03](#03:44:03)). Ele mencionou que uma técnica para evitar o esquecimento catastrófico é usar um agendamento Cosseno Decrescente, que deve levar a resultados muito melhores. Saienko introduziu o *framework* MediaPipe, perguntando se alguém estava familiarizado e se havia casos de uso para a implantação de modelos em dispositivos *edge*, como telefones celulares ou aplicativos web ([03:47:38](#03:47:38)).

* **Demonstração do Framework MediaPipe Studio** Oleksandr Saienko apresentou o MediaPipe Studio, um *framework* que fornece modelos pré-construídos e leves, como EfficientNet e MobileNet, que já estão treinados em grande escala (ImageNet, 1000 classes) para tarefas como classificação de imagens. Ele destacou a capacidade de ajustar esses modelos para casos de uso específicos e forneceu exemplos de código para incorporar os modelos em plataformas como Android, iOS, Python e navegadores da web ([03:51:06](#03:51:06)). Saienko também explicou o notebook de personalização de modelos do MediaPipe, que permite o treinamento de modelos com aprendizado por transferência, exportação no formato TF Lite e incorporação em dispositivos *edge*, com a opção de otimizações como quantização ([03:53:59](#03:53:59)).

* **Tipos de Modelo e Conclusão** Oleksandr Saienko mencionou que o MediaPipe oferece suporte a outros tipos de modelos, como detecção de objetos, e recursos como segmentação de imagens para obter máscaras. Ele enfatizou que o *framework* é orientado principalmente para dispositivos *edge*, usando técnicas já exploradas. Saienko encerrou a reunião, desejando a todos uma boa sexta-feira e um bom fim de semana, planejando continuar na segunda-feira, e Anderson Valerio da Silva se despediu ([03:53:59](#03:53:59)).

### Próximas etapas sugeridas

- [ ] Oleksandr Saienko will compartilhar mais informações sobre modelos OCR (Optical Character Recognition) e como eles funcionam, após o tópico de modelos para sequências.

*Revise as anotações do Gemini para checar se estão corretas. [Confira dicas e saiba como o Gemini faz anotações](https://support.google.com/meet/answer/14754931)*

*Please submit bugs via [buganizer](https://b.corp.google.com/issues/new?component=1419801&template=1877548&customFields=1362289%3AHFG-HWSiFAv2MzUoTUrcDxIYOAIIigIgABgFCA&customFields=1464251%3Astandard) and provide feedback via a [breve pesquisa.](http://go/tnfm-feedback-form?confid=HFG-HWSiFAv2MzUoTUrcDxIYOAIIigIgABgFCA&detailid=standard) Either link will grant you a shiny Moma badge.*

# 📖 Transcrição

14 de nov. de 2025

## Sul America: Google Cloud Advanced Solutions Lab for AI/ML \- Transcrição

### 00:00:00 {#00:00:00}

   
**Concepcion Diaz:** Good morning.  
**Anderson Valerio da Silva:** Morning.  
**Oleksandr Saienko:** Ho.  
**Rodrigo Perlin:** Oh, hello.  
**Concepcion Diaz:** How everything is going today?  
**Matheus Azevedo Barbosa:** Everything great.  
**Concepcion Diaz:** It's Friday.  
**Alexandre Neto:** Так.  
**Concepcion Diaz:** So, it's Friday.  
**Anderson Valerio da Silva:** The perfect day.  
**Concepcion Diaz:** Everything is perfect. And also I join before because has an issue this morning with his daughter and we will not be sure if he will be able to have enough time to join today at at the initial time. So what we will be doing is if you are okay with that I can I can start teaching the hyper parameter tuning the the part that is missing from my side and then we will continue with with Oleg but also I see that Ole is already in the call.  
**Oleksandr Saienko:** Yeah, I'm here but still in taxi.  
**Concepcion Diaz:** Ah okay perfect per no problem no problem because I don't know if you prefer me swap so perfect perfect so what we will do guy is first I will teach hyper parameter tuning the part that was missing from  
**Oleksandr Saienko:** Yeah, will take  
**Concepcion Diaz:** me from yesterday and then you will continue with CNS with OL okay sounds good perfect So we miss three students.  
**Anderson Valerio da Silva:** Great.  
**Concepcion Diaz:** I will give three more minutes and we will start.  
**Luan Jesus:** Morning.  
   
 

### 00:02:45 {#00:02:45}

   
**Concepcion Diaz:** Morning So I think now we can start. So remember from the last part the only piece that we miss now is how we are able to perform a very important task that is hyper parameter tuning and how we are able to do it at scale over GCP and we will see that this is a critical critical task because hyper parameter tuning is essentially just a super smart few days ago that we need to differentiate when we are training any AI model between parameters that are the weights that are found during the training process is the values that are changed during the model training. But before we start the model training, we need to set we need to define a set of hyper parameters but there are multiple of them that are not easy to identify which are the best one. For example here learning rate when we are performing gradient descent or for example batch size. If B size is very small we can have something very stocastic it. If size is very large we can have a model that is training very slow also with learning rate. If learning rate is too small will have our training process super slow. If learning rate is very high, we are possible to have the possibility to be jumping across the best value and never find the correct weight to minimize the loss. And there are multiple of them number of layers, neurons per layer, dimension.  
   
 

### 00:07:21 {#00:07:21}

   
**Concepcion Diaz:** So how we are able to find the best values that provide to us the best performance is using this hyper parameter tuning method. And when we talk about hyper parameter tuning method that we will use to find these best hyper parameters we will see that we have three different approaches. One that is called grid search. another that is called random search and the best one that we will talk about it in few minutes that is calledan optimization we will see the three difference of this kind of implementation the first one is grid search and grid search is just a brot force approach that means imagine that we are working with two different hyper parameters and we want to define which of these bad sizes are the best one and which of these possible learning rates are the best one we are performing search we will do br force that means we will train a different AI model per each different configuration of hyper parameters so look in basic case in only have two different hyper parameters and we only have two possible four possible values per each of the different hyper parameter we need to train 16 different models because brute force so for sure because we try and we test every use will be very slow because you need to train multiple different model architectures and also the cost the cost will be very high because look here we need to train 16 different models with only two hyper parameters with only four possible scenarios ok so when train each of the implementations.  
   
 

### 00:09:49 {#00:09:49}

   
**Concepcion Diaz:** Then you will find which is the ones that give you the best performance score and then we will select these values for the hyper parameters but the higher number of hyper parameters we want to tune higher amount of combination we need to try higher amount of models we need to train. So this can be super super crazy. So if we want to optimize or not optimiz if we want to have the results faster and at a lower cost we have random search as the name implies when we are working with random search what we will do imagine that we are in this scenario ok and we want work in with search we want to use random search when we select random search we specify the maximum number of models that we want to train imagine that I defined here I want to train maximum six different implementations but here we have 16 possible different combinations but if we are working with random search as the name implies random it select randomly only six combinations of parameters what is the point the problem is that you can skip the best configuration in this case this is the the best one and if I make this random selection I am missing the best one so is faster is slower I will I will but you can miss you can miss the best architecture the best implementation so this is why of Google we develop a third method we develop a third method that is called banician optimization that will have the good of both worlds we want to ensure that we find the best parameters that this is the good point of grid search but we don't want to train every combination so we have the results faster and at a lower speed not speed at a lower time so this is  
   
 

### 00:12:26 {#00:12:26}

   
**Concepcion Diaz:** why we will use by default banan optimization because it has the best of both worlds how banician optimation works when we are working optimization we also specify the maximum number of iterations maximum number of iterations is is six so how b optimization works is if we have the same scenario as before so we have this 16 different possible combinations but we are working with banan optimization the unique case in which we start randomly is the first iteration so for the first iteration is the unique case in which we start randomly so we train this first iteration but while we are training this first iteration we be monitoring how the training process is going. Why? Because we want to obtain some kind of knowledge during this first iteration to then when this iteration is finished we will check if we see that the learning rate can be good or the bad size or will be better a higher or smaller value that means we will take the knowledge from the first iteration to select the second set of hyper parameters for the second iteration and then we will start to train will information from both training process to select the third iteration so this is why with smaller number of iterations because at each iteration we are taking the knowledge from previous iterations we will be able to find the approximate Ban optimation of vertex AI to perform hyper parameter tuning are able to change that if we want to do for whatever reason search we are able to do that and what is this Google this is the service that we have inside of vertex AI process hyperameter tuning Google will for us this process so we will be using service to perform hyper parameter tuning so be the vertex ai system who will be the ones who do all this process for us we will only need to specify which are the parameters that we want to eh which kind of hyper parameters we want to use.  
   
 

### 00:15:43 {#00:15:43}

   
**Concepcion Diaz:** and number of iterations and if want to use random searchia and be the google the ones who automate all this process for us so if we see which are the different steps that we want to perform to do vertex ai to use vertex ai service visier to perform hyper parameter tuning we always need to follow these four different steps and we will see each of these different steps one by one in detail but if we start with the first one this is just the preparation of our code. So we need to ensure that we make all the different hyper parameters as common line arguments. Something that we already did when we have the tasd that pipe. remember that we did this yesterday. So once we have prepared our code second we need to configure all the different elements that we need to report the different metrics. So when we are working with we can use callbacks or when we are working with any other framework we can use another library that is called the cloud hypertune to tell vertex AI how well each trial perform because remember we will try different trials and then we need to report this metric. So the system knows which is the one who is working better to retrieve specific hyper parameters. So once we have already done the first two task we already have the best combination. So now we will define a new job. with higher amount of data and using these best hyper parameters and we will configure this custom job using the python sdk and finally when we have this configure we will grab everything we will launch the tunnel the tuner we will grab the caston job in a hyper parameter tuning job so instead of running a custom job we will run a hyper parameter tuning job So remember that yesterday when we talk about where is my project here  
   
 

### 00:18:14 {#00:18:14}

   
**Concepcion Diaz:** yesterday when we perform the training job if we go under vertex AI under training yesterday we perform custom jobs but now the step two will be define the custom job but because here we will submit multiple custom jobs multiple AI implementations using different hyper parameters we will grab that this custom job in a hyper parameter tuning job so this is why we will not see this under custom jobs we will see this job under the hyper parameter tuning jobs and when we run a hyper parameter tuning job you will see that we will not be running only one custom job we will be running multiple custom jobs And then we will use these different runs to check which is the one who give me best performance matrics and select this kind of hyper parameters. Okay, until now is clear. So if we see the code that we will be using to perform each of these different steps the first one as I mention is just make the hyper parameters commonline arguments because the vertex AI tuning service this service that automate this process for us needs a way to pass different values for the hyper parameters like for example learning rate for size to your training code for each trial. So you see that we will generate multiple trials and each of these different trials the VCR system will be the one that need to supply the hyper parameters to the system. So this is why we need to create them as hyper parameters that we can pass as command line arguments.  
   
 

### 00:20:12 {#00:20:12}

   
**Concepcion Diaz:** So what we need to do is in our Python code in our tas. We are using a library like for example this ars that is the library that allow us to create command line arguments for every hyper parameter that we want to tun for example here number of buckets and learning rate. So the result of this code is that our script will read these values and the vis service can now call our script multiple times changing these different arguments per each of the different trials. So for example imagine that here in the first trial it select number of buckets equal 10 and learning rate equal 001\. train this first implementation and then for example in the second trial select number of buckets I don't know 25 and learning rate5 so this is how we will do this passing of arguments because we separate them in that pi and here we make all the hyper parameters commonline line arguments so this is the first Once we have done this first step then remember each of the different trials we need to report the different matrics. So the vertex AI system needs to decide now which hyper parameter combination is the best. So to do that we can use the cloud ml hypertune library. This is a library that allow us to report a metric to the vertex AI service and we need to specify which is the matric that we want to use to report. Ok we can specify if we want to use accuracy and for example something important to understand is if for example we specify that we want to use as the metric to analyze which model is the best for sure we need to maximize the accuracy.  
   
 

### 00:22:27 {#00:22:27}

   
**Concepcion Diaz:** For example if we are working with root mean square error we need to minimize the root mean square error. So in this case we need to minimize the validation root mean square error. So how we work with this library is all the time is happening this to me second I will So how we configure that is we need to create a hyper parameter tune object like you see here and then we can call the report hyper parameter tuning metric method providing the name that we want to use okay and the final value and the step it will be reported to the system so this is when we are working with the cloud hypertune that it can work with any framework but if we are working with as we already saw a way that we can use to pass this information is using a custom callback that is HPT callback. So this will be a callback that report the metric. So in this case we specify validation root mean square error at the end of each training epoc. So this is also something that we can do. Then if we move to the step number three, we need to configure a custom job using the Python SDK. Ok. And this custom job as we know defines where and how our training code will run on the vertex AI platform. So here we define this cast on jobs and remember we can specify the hardware that we want to use the number of servers that we want to use and the location of servers to run this job.  
   
 

### 00:24:47 {#00:24:47}

   
**Concepcion Diaz:** Also we will specify a Google Cloud storage bucket. that will be used for saving the intermediate steps and something that is very important is this this is a crucial setting why because that tells vertex AI where it need to save the different information that is used so it will explain where it needs to save for example the models where it need to save the different checkpoints or where it need to save the different logs Okay. And you know that when we are tuning hyperpameters vertex AI will automatically create special environment variables for and within our training job. So the base output directory will be augmented with a for example trial ID for hyper parameter tuning jobs. So why we will have this with a trial ID? Because this ensure that the outputs for each trial are store in a separated nonoverwriting directory. We want to have everything separated in a nonoverwriting directory and this is why this base output directory always will add this trial id. So we will never overgreten the results. But as I mention we will not run a unique job. We need to grab all of them in a hyper parameter tuning job. So this is where you bring everything together and we define the scope of the hyper parameter search. So here we grab our custom job that we just define inside of a hyper parameter tuning object. So which are the key component that we have here?  
   
 

### 00:26:44 {#00:26:44}

   
**Concepcion Diaz:** First we have the custom job. This is the one that we define in the step number three that contains our training code and our environment variables. We need to define the matric spec as I mentioned it define a single matric the single metric that we want to optimize and also we need to specify the goal minimize or maximize and this name is super important because the name that we specify here this validation root mean square error must match the string must match much match exactly exactly the hyperparameter. here need to match okay if they don't match we will have an error so this is super important also we need to specify the parameter specs and look here we will define the different hyper parameters that we want to tune but also the ranges that we want to use. here parameters learning rate number ofets and bat size we define two different things one thing is the data type okay so we have for example double parameter spec for learning rates are floating points or integer parameter specs will be for whole numbers like the number of buckets or discrete parameter spec is for a limited set second I will say again will be for a limited set of possible values so for example here we will specify a limited set of values for the in this case bat size and when we look at the log scale we log and here linear if log also you can write here unit log scale we split the search logarithm and often we use for values like learning rate so we move between one value and the other value in a logarim scale but for example for the number of buckets we move across them in a linear scale.  
   
 

### 00:29:18 {#00:29:18}

   
**Concepcion Diaz:** And finally have here that is super important is this. Remember that I mention to you that by default we are using optimization to have the benefits of both implementations of grid search to ensure that we will be able to find the best values but also the best of random search that is that we don't need to train every possible combination so we only start randomly the first iteration and then we take this knowledge to improve better at every tradition but what's happen when we are working with bician also we can run this in a sequential way or in a parallel way what I want to say with that if I specify here max trial count equal 8 I am saying that the maximum number of models that we will train If I specify parallel trial count equ the system will randomly select only the first set of parameters analyze what is happening and then start to train the second analyze what's happen and then train the third so always in each iteration we will take the knowledge from previous iterations but will always work sequentially If parel trial what we will the first iteration you always start randomly but start randomly training two models in parallel because I want to have the results faster but the unique time that the model will be completely selecting the hyper parameters in a random way will be in the first iteration The system is analying what is happening here and when this job two training jobs already finish select the second then the third and finally the clear this is very And the last thing that we need to do is submit the hyper parameter tuning job.  
   
 

### 00:32:02 {#00:32:02}

   
**Concepcion Diaz:** So remember this metric spec is the target matric. We want to minimize if is root minus square error maximize if accuracy and remember this need to exactly match with what we have here okay and here in the parameter we will define all the different hyper parameters that we want to tune and as I mention we have the data types and the scale types this is how we want to run the optimization and Finally we submit the so now oh will is your time if we go to our project to our warb Marel already. So let me go to vertex. So warband need to start my workbench and now when you have your workbench already up and running under the folder building production ML systems we already did the first lap yesterday that was the training at scale on vertex AI so now we will perform the second one that is the one that is perform a hyper parameter tuning job on vertex AI what is happening is you will see that when you submit this job because you will be training multiple models in parallel this job will require lots of time. So you see that I already run it last week and here you see all my different trials and you see that we will submit eight trials okay and what's happening because it needs to train multiple ML models in parallel if I go to my hyper parameter tuning job you see that mine take 44 minutes to finish okay so eh to don't wait all this time.  
   
 

### 00:35:08 {#00:35:08}

   
**Concepcion Diaz:** So what we will do is we will give you 25 minutes to do the lab and review all the code then we will review it together and probably it is not finishing yet but as soon as you understand all the different steps then Ok will continue teaching CNN while you are waiting for the training process to finish ok So let me see if my warb is already up. Perfect. So inside the ASL ML immersion folder notebooks building production systems solutions and hyper parameter tuning job so I will give you 25 minutes and then we will review it together and then we will give pass to Oleg. So let me put the timer and as always if you have any issue let us  
**Apresentação de Concepcion Diaz:** Er  
**Concepcion Diaz:** Good. So just let me show you how what we are doing here is exactly the four steps that we just mention to perform hyper parameter tuning. Oh, I not so here we are having the scenario that we have before like the taxifer. We install the different libraries and define the environment variables and remember because we want to perform the training at scale using vertex AI training service. Vertex AI training service requires that the data needs to exist in a Google Cloud storage bucket and we refactor the code in the format that the model expect to perform the vertex AI training service we need to refactor the code.  
   
 

### 01:02:48 {#01:02:48}

   
**Concepcion Diaz:** Remember we need to have a folder that we call it by convention trainer andp and model.p an empty init pi so all the model configuration is in modelp that is exactly the model that we configure last day and all the hyperpameter command line arguments that in this case will be used by the vis service are passing in the taskp So let me again also remember because we want to submit each of the different training jobs using the vertex AI training service. We need to have the custom job in a one of two different versions or with previl containers. So we need to create the custom distribution package that is what we are doing here or with the custom container. Here we are using the previl container. So this is why we just specify the distribution package. So we specify the custom job but when we specify the custom job then we need to grab this custom job in a hyper parameter tuning job. And because in this case we are working with kas we are able to use the kas callbacks to report the matrix because remember we have four steps. First step always made the hyper parameter command line arguments that we have with tas. Second step specify the report matrics that in this case we are doing withbx. Third step define the custom job that is what we are doing here and finally we need to grab everything in the hyper parameter tuning job so if now we submit the job if we go under vertex AI under training.  
   
 

### 01:04:52 {#01:04:52}

   
**Concepcion Diaz:** Now the job to run will not under custom jobs will appear under hyper parameter tuning job. So you see here that we have here this running and also something important is when we submit this hyper parameter tuning job all of them will be passed at execution time by the BCR system. And here we kind of machines want to use to perform each of the different training jobs. will make thean optimation algorithm but if we want we can modify that and we can modify that to grid search or random search so now as we saw in my previous run. If you go to this run, you will have various configuration because we specify maximum number of models parallel trial two this is why the first two are taking randomly but for the others will be take the knowledge from previous iterations and this is why at the beginning you will only see the first two trials then you will see another two then another two And at the end of the day when your training job finished you will have the eight trials and we specify that the matric that we want to monitor is the validation root mean square error. So this is why this is the metric that when we define the model with the kas callbacks will be reported. So if we go here this will be reported with theas callbacks and with this information we will be able to report the metric. Okay. Clear everything?  
   
 

### 01:07:18 {#01:07:18}

   
**Concepcion Diaz:** Cool. Perfect. Great. So with that we already have seen all the the first block because in the first block in the first part we need to cover the intro to tensor flow folder and the building ML immersion folder. If you go to the folders you will see that under the introduction to tensor flow we have done this for labs. We don't have done this lab because this lab that is the advanced feature engineering is something that we already have done in the next vertex AI training job lab. Remember that yesterday when we did the vertex AI training job lab this advanced feature engineering techniques. So I don't want to repeat the same lab I don't want to repeat the same lab and the same task two times. So this is why I skipped this lab because when we did yesterday this first lap of training at scale with vertex AI in this first part of the lab is where this advanced feature engineering part is included again. So this is why we skip the lab five before but we did this lab yesterday when we did this other lab. Ok so we finish all first two blocks and now I will pass the B to Alexander to continue with image models is any question all clear perfect so all yours Alexander  
**Oleksandr Saienko:** Great. Thank you very much. Yeah.  
   
 

### 01:09:05 {#01:09:05}

   
**Oleksandr Saienko:** So now uh let's reach to another topic that we started yesterday. It's convolutional neural networks. But before that kind of recap all of the thing that we already discovered during our yesterday session. Let me share my screen. minut adjust my screen. S So yesterday we started with image models kind of models for images classification and we started with a simple linear model first. Yeah. And we found that even simple linear model actually meaningful not a good results. Yeah. But it makes sense at least that we are able to classify our input digits into one of this 10 classes. Yeah. We found that for this specific task we can use soft max as a output layer. In that way we can get distribution per each class to use it kind of in case of model is unsure about specific prediction. For example here it's not really clear is it to even for human not so easy to understand and then model also should someh provide this information for the optimization. Ja function so we talked about cross entropy laws and then another point is ok how to evaluate and we discuss that okay accuracy in our case our classes is more or less balanced so we can use accuracy then we build first linear classification model for image classification introduced  
   
 

### 01:12:32 {#01:12:32}

   
**Oleksandr Saienko:** into our network what called activation function and we have added additional hidden layer. So in that case our model become kind of what it called deep neural network. Then we talked about regularization techniques and question for you okay what is the most appropriate regularization for deep neural networks? Please choose one of the option like A, B or C and add our chat just to be sure that we on the same page. So we have a three option we have a drop out, we have L1 regularization and we have L2 regularization.  
**Anderson Valerio da Silva:** Drop Dropout.  
**Oleksandr Saienko:** Which one is the most kind of popular? for neural network specifically. Sorry. Yeah. And why? That's good question. Yeah. Why dropout is specifically designed for deepural network?  
**Pedro de Abrantes Fernandes:** So foi overfeeding.  
**Oleksandr Saienko:** Why we need this actually? What is the main reason why we need to add drop out? Yeah. So that's the kind of one of the best option to avoid our fitting specifically for deep neural network.  
   
 

### 01:14:23 {#01:14:23}

   
**Oleksandr Saienko:** So we discussed how to how it's basically implemented under the hood. But of course we are lucky because all we need is just to add dropout layer as additional layer in our deep learning network. Another question just to be to double check what happened on inference time if we use drop out during model training time what will happen if I want to use this model for inference  
**Anderson Valerio da Silva:** It's more fast.  
**Oleksandr Saienko:** is any kind of changes compared to training any anyone sorry eh yeah if you apply  
**Anderson Valerio da Silva:** It's more Sorry. It's more fast.  
**Oleksandr Saienko:** some specific techniques to kind of I would say optimize your network compil will be more fast but the key the key difference is that during yesterday we discuss that during training time we randomly can switch off specific units yeah for one for each training sample so it's kind of randomized way so during training time for each sample not all of the units are kind of active but inference all neurons en only difference is that weights adjusted by kind of specific formula one divided by one minus dropout rate. inference time it works all of the neurons actually used and all we need is just to add the layer ok then we explored the results for this deep neural network and our next topic neural network switch to another tub Ja.  
   
 

### 01:17:51 {#01:17:51}

   
**Oleksandr Saienko:** So then we started with convolutional neural network and what is the main difference? So from convolutional neural network we have a new kind of feature extraction technique which is based on convolution. Yeah. So we discussed that why it's not really efficient to use fully connected deep neural network for images. It's not efficient, a lot of weights and the accuracy is not so good. Yeah. And instead historically that was a approach based on manual feature engineering when you just manually kind of creating different filters to add as a preprocessing step for your images. But nowadays starting like from 2012 the most common approach is to use CNN. And now we can automate this kind of feature engineering step by using convolutional neural network. So in general just to rec up it's very important that we have we can divide our convolutional neural network into a two two kind of parts. First part is specifically kind of feature extraction layer feature engineering that contains convolutional convolutional layers and pulling layers and this layer sometimes called backbond or feature extraction layer and sorry not layer part because this part contains many layers And the second part is exactly where we are training our classification neural network deep learning model.  
   
 

### 01:20:13 {#01:20:13}

   
**Oleksandr Saienko:** It's actually most of the cases just several fully connected layers. Same network that we used before image classif for handwritten images classification. But now we have this additional part which help us to create a features not only create learn features from our original images and then we discussed what is convolution and how it works. found that convolution itself can kind of detect different type of features. For example, this specific kernel can detect horizontal edges. That's input image and that's output after this convolutional layer. So it's a feature map that we got after applying the convolutional operation. Another kernel can produce another feature map. In that case we have a vertical lines. So the general idea that by using number of different kernels we can extract different features from our original image and and output will be set of I would say set of channels and for each channel we will have different feature map. from for the particular feature for example one feature layer will be for horizontal edges another feature layer for vertical edges channel sorry feature channel so in that case it will be single tensor but that tensor will contain set of channels for different features feature maps for feature different features and then we discuss layers can stacked as a kind of feature hierarchy.  
   
 

### 01:22:39 {#01:22:39}

   
**Oleksandr Saienko:** So your first layer can learn very simple features like different lines, different angles, pretty similar sorry pretty simple features. And next layer next next block the proper say next block that uses those simple features as a input can create much more sophisticated features. You see that it's much more complex structures and again we can use this output for the next convolutional block and again so in the next layers we will get much more complex features extracted features and on the last layer you even can find if it's network trained by using animal looks pretty interesting. Any questions on this? Is it clear? Because it's really core ideas of the CNNs. All good. Great. So and the question just type A B C or D. So what is the process of sliding kernel across original image or previous feature map? Just type A, B, C or D in our chat and will just a convolution. Okay. Any other options? And of course, you right. Yeah. So, it's a convolution.  
   
 

### 01:24:54 {#01:24:54}

   
**Oleksandr Saienko:** So then just to recap in general like in real life we have input image which contains three channel RGB red green blue three colors in that way your kernel also should contain the same number of channels and but the output of this kernel so it sounds like a bit bit confusing 2D contain number of channels the same number of channels as your input for the first convolution layer for the second convolution layer you should take into account number of channels from the output from the previous feature maps that was created by the first convolutional layer In picture filters hereil kind of edges another brightness and as output maps the input channels will be in our next convolutional layer one two or more or just you can type number and then we can double check.  
**Pedro de Abrantes Fernandes:** Can you please.  
**Oleksandr Saienko:** Yeah. So in real life our input image contains colorful yeah three color air red green blue RGB and the tricky part that your kernel the name of kernel is convolution 2D but it should contain also the same number of channels talking about kind of classical traditional convolutional kernel network in that way it's not really a 2D it's it's under the hood it's like a 3D tensor because it contains three channels. For example three pixels by three pixels and three channels.  
   
 

### 01:27:42 {#01:27:42}

   
**Oleksandr Saienko:** single feature map but if we have second kernel we have we will get a second feature map if we have 16 kernals we will get a 16 feature maps and all of those 16 feature maps will be kind of input for the next convolutional layer and you can tre as 16 different channels. So in that case we have a two feature maps and in that case we will get just a two channels for your next kernel.  
**Pedro de Abrantes Fernandes:** Так.  
**Oleksandr Saienko:** Does it make sense? Okay. Yeah. Great. So that that's that's really important to know because actually there is also other different bit optimized convolutional types. For example, mobile net uses a bit more optimized kernel which works a bit different but probably we will discuss a bit later. But for now, let's talk about more like a classical approach. Then we explored parameters like padding. Yeah, because what if we start to move our window just inside the pixels that we have? Our output feature map will be kind of bit smaller size because we can't move out of the border. But for this specific scenario there is a hyper parameter called padding and that way we can kind of additional pixels in border of your image.  
   
 

### 01:29:41 {#01:29:41}

   
**Oleksandr Saienko:** And now we can move your convolutional window starting from those pixels and in that way we can get the same size of input sorry of output feature map the same as your input image. It's just a hyper parameter. It really depends on your use case. In general different architecture can use a different approach and already explored how how to configure all of those kind of parameters into a convolution to D layer. So we can specify number of filters that's actually number of output channels. kernal size actually like by just a single number it will kern 3 by so it will use the input size of like is a 2D yeah and that that will use the same for number of columns number of rows will use this number. So just kind of simplification then as we just explored there is a padding same it means the same shape as your input. So it kind of additionally added those pixels on the borders of your image and input shape that's actually number of pixels height weight number of channels actually you don't need to specify size optional then we discuss that but when we are moving window for example sorry in that case we are moving for pixels or we can move it for more pixel for example for pixel so you can use also different step to move your window convolutional window across your input layer input image in our case ok we already talked how convolution work ok quick again so please type a b or c whates the green part of the diagram  
   
 

### 01:32:42 {#01:32:42}

   
**Oleksandr Saienko:** represent See? Yes. Yes. Of course. So it's our original image but in case if next layer not first block convolutional block it can be next convolution block that will be a previous feature map. That's the difference. Ok. I already showed output and yellow part of course our convolution candle. And next one is what is the size of stri step in this specific example? Just type. Yeah. So if you see this animation it moves just by one pixel. Yeah. So it's just stride of one. You just can explore kind of what number of pixels is a step. That's that's the output. And also we talked about pulling and the main idea around kind of this approach is just simple dimensionality reduction. So your input let's say in most of the cases input for maxing it's a output of your convolution convolution it's a feature map and in this specific picture you see that we can also divide this input feature map by using specific step and for each window in in this specific scenario we are using max pooling so we are just need to take maximum value and use it as a output for maxing so you see that we are eliminating so in that case is our output so basically we dring number  
   
 

### 01:35:25 {#01:35:25}

   
**Oleksandr Saienko:** 75% of input information we kind of excluding from the output but instead our kind of output of this specific layer is much more smaller yeah instead 4 by4 now we have just 2 by two So in this max pulling layer there is also another one average pulling. So I would say max pulling is is the most popular one. keyu ofights and instead of kind of using all of this outputs we just using the most strongest the most strongest signal from our feature map previous layer  
**Apresentação de Oleksandr Saienko:** Ó  
**Oleksandr Saienko:** Exactly the illustration of this maxing so as you can see we have original picture so if we will apply this max pulling clear on just original image it's just resizing your original image into kind of smaller to a smaller resolution but in case dimensionality time after convolution because the key idea is that we want to take into account the most strongest output of feature map And that's the kind of caras layer that corresponding to max pulling layer max pool 2D. So all you need to specify is just a pull size. So si size of this pulling kernel kind of. Yeah. So this rectangle that we are using as a kind of window and strides.  
   
 

### 01:38:01 {#01:38:01}

   
**Oleksandr Saienko:** So the step how we are moving this how fast I would say how many pixels we are using as a step for this window. So pretty simple. Ok. And sorry again started to in that case as you can see we have this kind of numbers for for the kernel. probably let skip it because show any questions on this kind of introduction because it's very important to be on the same page. Yeah, great. Ok so and we already talked about imp implementation of convolution networks just to in our specific scenario our image is 28 by 28 pixels and one channel is just means this is a gray scale picture but we are using this picture as a input to our network and we already by the way does anyone already started the lab that I showed yesterday for convolutional neur network I started like a demo remember that this classification curse based on CNN convolutional neural network and that's the example of our original picture and just to kind of provide you an idea what different filters how different filters works how they are processing the input image. In that case as you can see my kernel started sorry my kernel Start notebook 100%.  
   
 

### 01:41:15 {#01:41:15}

   
**Oleksandr Saienko:** So the first kind of showcase is that okay we have number input and have kernals input man to detect edges for exle as you can see there is horizontal edges detected and another filter manag to detect vertical edges and that's basically feature map that's output of our convolutional operation So now let's start this lab. So our goal is to build convolutional neural network. So I would suggest to just open two tabs. One tab for notebook from labder another tab from a notebook with solutions folder. And I I definitely recommend you to start kind of implement yourself. It's much easier to memorize really for me just the best option. If you stuck you just can click on another tab just a quick look that should be like this and in any case better to implement yourself. And that's our first convolutional neural network which contains contains in our case you see that we have first convolution 2D layer and we have kernels 3 by3 size and number of cornals is 16 and that's our input So for convolutional neural network we don't need to apply flatten on your image. That will be something here after we extracted all of the features.  
   
 

### 01:43:48

   
**Oleksandr Saienko:** So first layer after first layer we want to reduce number of dimensions. So then we need to apply max pooling layer. kind of much more weights then we need to kind of in that specific scenario we want to create several convolutional blocks so that's our first block then we for by using output of previous layer input layer and as layer have filters the same size 3 by again we need to apply max pulling layer and then another convolutional layer and after all of those convolutional layers finally we can apply fl very very solution is now we are working not with row pixels information from original image but now we are working with extracted features feature maps and those two kind of layers that we have here kind of fully connected layers that's where we are training model all prevs more extra layers any questions on this makes  
**Apresentação de Oleksandr Saienko:** Ora  
**Oleksandr Saienko:** sense all good so now let's spend maybe another 20 minutes to work on this lab so su try yourself of course very hard to remember all of this kind of layer names etc parameters so you can just open second tab and then but try to replicate the same ideas yourself it's much easier to memoriz And that's so after we can take a quick look on model summary.  
   
 

### 01:46:35 {#01:46:35}

   
**Oleksandr Saienko:** So number of layers and the sizes all of the tensors output shapes. So there is a first layer is our convolution 1D layer and that's a number of parameters actually not too much because the key idea is that you are using so after you created your kernel so all of the weights is kind of shared so when you are moving this kernel across your input adjusting the on kind of and that's why small number of parameters and then we have max pulling clear and we don't need any parameters for maxing clear just a pure mass yeah we just take the maximum value. Then we have another convolutional layer. But here the difference is that we have number of channels as a number of our output kernals from input layer. parameters because okay just to to ensure we will kind of more pictures but that's quite important to understand how those layers kind of combined together yeah and finally we have flatten layer then two dense layers number parameters and now you see that we have accuracy 99% much much better than compared to our first solution even solution based on deep neural network but without convolution this kind of feature engineering step provide us much more accuracy here. So we can evaluate our model you see 99% it's basically pretty good.  
   
 

### 01:49:03 {#01:49:03}

   
**Oleksandr Saienko:** There is another section where you can just explore kind of samples where we are not manage to to produce good result. And as you can see it's quite kind of weird samples to me. It's not really a good samp noisy. Yeah. here it's even not sure even human brain not really sure what is this and then I would suggest to take a look on the kernels that we learned during model training. That's a visualization of all 16 kernels that we learned during model training. You see that all of the kernels quite different. So each kernel can extract some kind of feature to kind of added to final feature map. So the next we can visualizature maps so the idea is this kernel produces feature map and we can take a look on kind of the output yeah so in that case we have a four as our input image. map aspects of our input image highlighted here probably here it's kind of brightness filter so channel 14 channel 14 looks kind of brightness here another so here more like a horizontal lines here is more like vertical lines kind of another angles angle of for this specific character but then after second layer second block you see that we have another output outp now have channels have kind of feature maps corresponding for each input k so have channel one here not so obvious actually what does it mean and that's the output of convolutional so it's feature maps now we have much more feature maps and that's the next feature map  
   
 

### 01:52:13 {#01:52:13}

   
**Oleksandr Saienko:** here not really easy to explain. So what I would suggest let's spend maybe 25 minutes for this lab. So try to play with different we have network architecture like this. So you can for example exclude some layers here or maybe add more layers and explore what what the difference. Also you can play with dense layers. Yeah, and that will be a very good exercise before our next topic because our next topic will be transfer learning which is it's much more kind of close to real use cases. I personally using transfer learning a lot and we will explore what is this and how to use it but we need to get much more understanding on the those layers why we need convolutional layers why we need dense layers here and all of this Lego blocks. Yeah. Great. So let me any questions so far? Anything that may be any sorts questions? I know that was a question related to OCR. I I remember this uh probably I will share bit more information after our because OCR combin several different approaches and we also need to explore models for sequence sequences and after that I can provide more information about how OCR models is works because there is a combination of convolutional layers All right.  
   
 

### 01:54:51

   
**Oleksandr Saienko:** So I will set timer let's 25 minutes and I I'm on the background. Any questions? Anything that need to help with let's discuss. Ok. Yeah.  
**Apresentação de Oleksandr Saienko:** Ora Tur Ora  
**Oleksandr Saienko:** Let's continue.  
**Apresentação de Oleksandr Saienko:** Ora  
**Oleksandr Saienko:** Architecture to get kind of 99.999 999 accuracy any questions ors continue Nie. So please thumbs up if man final the previous slab. Yep. Ok. Great. Great. Any questions? So as you can see by using convolutional neural network we can significant kind of increase our accuracy compared to our just simple deep neural network. Let me just adjust my screen. Great. So our our next topic is transfer learning and find tuning. So we gna explore key ideas of transfer learning. So it's more like a transfer learning more like a concept.  
   
 

### 02:22:41 {#02:22:41}

   
**Oleksandr Saienko:** Yeah. And find tuning that's one of the way how to use transfer learning. So imagine that you want to train your model. Ja. And you need to start with some architecture but there is another question about how to initialize yours weights of your network and currently the network architecture that we play it with use random weights initialization it means like all of this initial state kind of purely random and the question is that ok in that way to kind of build a good network actually you need a lot of data and a lot of time to train your model to kind of find Lunction but quite often you don't have so many kind of data and specifically for images to build a good model from scratch actually you need hundreds of thousands sometimes even millions of images if you ofes challenging and quite often you have maybe few hundreds of samples. From my experience sometimes you have just 100 images and you need to train a model to classify like two or more classes. And that's the quite kind of problem to to train a good model without having a lot of data. And there is a simple idea behind transfer learning. What if we will take model that someone already trained on kind of similar data?  
   
 

### 02:25:17 {#02:25:17}

   
**Oleksandr Saienko:** If we talking about images, maybe someone already trained a good model on I don't know general data set of images and then we can take this kind of pretrain model and use it this model to initialize our model. In that case probably that model will be much easier to train to kind of adjust those weights to our specific case that's the simple idea that instead of using random initialization we can use kind of model that is already was trained our use case ad I would definitely that will be not so time consuming and in that case if we talking about convolutional neural network let's assume that model was already trained and all of those filters already kind of more or less good yeah and applicable for your use case as well. So, ok. And there is a variety of different data sets. The most famous probably image net is a two versions image net which contains 1 million of images and 1000 classes which is quite big. another even more 14 millions of images which is quite huge and 21000 of classes that'sy pretty huge datet so that was kind of competition related to image net kind of buil best model  
**Apresentação de Oleksandr Saienko:** Ora  
**Oleksandr Saienko:** and what if we will take this kind of pretrained model on this very general that contains massive amount of images and in my case for example I want to classify cats that's my favorite main coon cat but this model that I'm talking about image net contains class just a cat but I need bit more specific but idea that probably because image net  
   
 

### 02:28:05 {#02:28:05}

   
**Oleksandr Saienko:** was already trained with cat images maybe those feature engineering steps might be applicable for my case as well. Yeah. And the same we can say that okay there is also dogs other stuff that is general this data set and in my case I can reuse some of those classes or even adjust maybe or add new classes but their classes maybe not bit similar or even I don't need all of those classes. I can just exclude kind of most of the classes. I need to keep classes that I need. So okay let's imagine that we already have this prined deep neural network convolutional deep neural network trained on this huge image datet and the question is where to cut what does it mean someh I need to to adjust number of output classes that should kind of be correspond to my use case. Instead of this 1000 classes, I just need 10 classes maybe. Yeah. What should I do? That's the question. Any ideas? So where to cut my network? to reuse that was already trained any guesses let let's let go Ja.  
   
 

### 02:30:19 {#02:30:19}

   
**Oleksandr Saienko:** question or yeah so just to rec all of convolutional layers more feature extraction specifically last part slayers more specific to image datet and part is more general  
**Danilo Jose de Castro Junior:** The classification more specific, right?  
**Oleksandr Saienko:** sorry yeah yeah you are right definitely so classification more to all layers is is a feature so they are  
**Danilo Jose de Castro Junior:** The classification more specific.  
**Oleksandr Saienko:** much more general if talking about first layer different kind of lines pretty simple features the second layer might be more complex again again but I would say all of layers to extract features assumption have similar kind of datets is catgs and have cats probably features should be pretty much similar that's the general idea of transfer learning so yeah that's quiz so which part of the source image most closely aligned with the source task and of course layers near the output so as much as closer to output that's kind of more and more specific to original datet so yeah the output is the most specific and we can say that this is more like a task dependent and the first layers is more like task General. Ja.  
**Danilo Jose de Castro Junior:** It's it's the whole it's the whole idea right of the the neuronetwork. You you start by grabbing like a huge amount of data and then you start to filtering and making more specific.  
   
 

### 02:33:00 {#02:33:00}

   
**Danilo Jose de Castro Junior:** By the end you have like exactly the the representation of the source but the source as we understand as the source right because if you think about data it's more far away from what we started right like data  
**Oleksandr Saienko:** Ja.  
**Danilo Jose de Castro Junior:** wise you have like nothing on the beginning just like generaliz and by the end you have like the specifics of what you're trying Get  
**Oleksandr Saienko:** Exactly. Yeah, you are right. Herbert question.  
**Herbert Muraro:** Um, yeah, I I do have a question.  
**Oleksandr Saienko:** Ja.  
**Herbert Muraro:** I don't I mean I don't know how to if I understood correctly, but um let's say that you have different uh layers or uh let's say that you have one that is able to recognize eyes eyes, another one  
**Oleksandr Saienko:** Да.  
**Herbert Muraro:** that can recognize the head. So you can get those two and put them together to recognize a head with the eyes. Something like that. Is it possible to do this kind of work with this kind of transfer learning thing?  
**Oleksandr Saienko:** So the idea is that you don't need to do it manually because that's that's kind of process automated.  
**Herbert Muraro:** I know.  
**Oleksandr Saienko:** So sometimes you even it it's not obvious it's kind of weird structures that you have no idea what is this but somehow it works like a filter to kind of detect some specific elements or your on your original picture.  
   
 

### 02:34:32 {#02:34:32}

   
**Oleksandr Saienko:** Yeah.  
**Herbert Muraro:** Mm.  
**Oleksandr Saienko:** filters moving from the input of your network to the output of your network it become much more and more specific and in the output we get this exact 10 classes neurons corresponding for 10 classes yeah and the key point is that If those kind of number of layers works pretty good to extract features from images maybe instead of train  
**Herbert Muraro:** Mhm.  
**Oleksandr Saienko:** whole network from scratch maybe we can start with reuse some layers that already was trained but using  
**Herbert Muraro:** My question is Yeah, my question exactly in this point of reuse because I'm trying to see how to how would I use this in the real life, right? So I have a model that I trained and it does something but I want actually to do something else. actually to so instead of going back and training all everything again to just get what I am looking for I go to the point I am and from that point I can actually introduce a new layer where it can actually do something else or recognize something else that is let's say part of what's recognized before say I have a a square and I want to now just get triangles or something like that.  
**Oleksandr Saienko:** No. Yeah, definitely.  
**Herbert Muraro:** Basically I could just create a new layer and this is going to say that in some way.  
   
 

### 02:36:18 {#02:36:18}

   
**Herbert Muraro:** This sound like something I can do with this technique.  
**Oleksandr Saienko:** So let's just another example. So on our previous lab we trained a model that convolutional neural network that we able to recognize digits handwritten digits but let's say now we have few letters a b for example for example now we have hex decimal  
**Herbert Muraro:** Угуm. Угуm. Угу. Угуm.  
**Oleksandr Saienko:** numbers yeah so potentially instead of retrain all of this input filters on whole datet all you ise output layers but there is of course  
**Herbert Muraro:** Угу. Perfect. Mhm.  
**Oleksandr Saienko:** a lot of details but we will explore a bit more on on this yeah but that's pretty good point to start this journey with transfer learning because it it used quite a lot you might heard that already  
**Herbert Muraro:** اي  
**Oleksandr Saienko:** modelnet model and tuned this model using transfer learning on their specific use case. may confusing cases are not training model from scratch you are using some proper architecture with already prin pretrained weights and it's much cheaper and you need much less data to train because if  
**Herbert Muraro:** Mhm.  
**Oleksandr Saienko:** not talking about image recognition to kind of train good models from scratch is quite time Great great question thank you any other question for now  
   
 

### 02:38:05 {#02:38:05}

   
**Herbert Muraro:** Угуm.  
**Oleksandr Saienko:** okay great so let's dive into this topic it's really cool topic I know so yeah so we already discussed that first layers is more like a manage to detect those extract I would to learn how to extract those pretty generic features and then we have more complex features more and more and more and finally that should be something sometimes even you can find details of your input images kind of in very kind of very abstract form yeah so and that's the key point so We just need to cut original network reuse only set of first layers in our case just set of convolutional layers but add our own fully connected network. Yeah. And for in this case we can use much smaller labeled data. But there is a kind of also tradeof because I would say in most of the cases all of this feature kind of layers related to feature instruction you even need to touch it. can take it as is in most of the cases already can provide you pretty good results if talking about resnet but sometimes if you images kind of more specific stuff that you also can find tune those layers as well and and we will discuss later. So the question is train or do not train the backbond.  
   
 

### 02:40:34 {#02:40:34}

   
**Oleksandr Saienko:** So backbone means those kind of first set of layers that extracting each features for us. It really depends. So if your datet is small then in general freeze your backb that keep those ways without any changes. If you have quite large data set and maybe it contains some specific elements that is not something that is on your original data the data set that model was trained probably. It makes sense to train backb from scratch. You can use original weights and then kind of adjust those weights to your specific task. So there is a variety of kind of options here. Yeah. And we are lucky because currently a lot of prined models already available and there is a bunch of different services. The most popular one probably huging face maybe already. Please thumbs up if you heard anything about huging face models. Yeah. Yeah. So that's kind of repository where bunch of different pretrained models, variety of different use cases, images, text what else? Also there is a cggle that also kind of repository with different pretrain models and of course we have tensor flow hub and now we have car hub so we will use car hub and by using vertex AI you also can find there is a model garden that you can use to get model and redeploy vertex repository but hugas  
   
 

### 02:42:54 {#02:42:54}

   
**Oleksandr Saienko:** hub I can show you probably that makes sense to explore what kind of models do we have find hub So can you see my screen? Yeah. Yeah. Okay. Good. So caras Io caras hub and caras hub pretrained models and there is a variety of different prrained models for example if looking at resnet models there is a variety of models for images there is also bird models we will discuss later for example you see that there is a bir Chinese wikipedia multimily findy close case vision transformer open mods and what will use is called mobile mobile  
**Apresentação de Oleksandr Saienko:** Tur  
**Oleksandr Saienko:** net models. Ok, let's jump back to our presentation. So how to use it? That's the question. So it's variety of different models and it's pretty easy because using caras hub yeah it's just a namespace you just need to use this backbond. It means that backbone is only those layers for feature extraction and then from present and the link for this specific model. For example, here is mobile netw blah blah blah.  
   
 

### 02:45:20 {#02:45:20}

   
**Oleksandr Saienko:** So we can go to and and copy link from car hub. Yeah. So that's and that's a bag bond. It's basically a layer that you can add to your network. So you can just add maybe first layer in our case just rescaling. So here is our input image and then we just use rescaling to convert our pixel values from like from zer to 255 to 1.0 min minmax scalar. Yeah. And then use this backbond and then we can add all layers that we want as a classification. So basically this model is just a classification model and all our feature engineering step will be inside this backb. But here the very important part there is a property named trainable and if you set this property to false it means that your backbone will be freezed so there is no training process will be applied for this specific set of layers ja But it's also possible to unfreeze backbone. In that case, those weight weights will be kind of initial start point for your model training. It's more like fine tuning the existing model, but it's it's quite tricky because without proper hyper parameters you can destroy this pretrained model easily.  
   
 

### 02:47:30 {#02:47:30}

   
**Oleksandr Saienko:** learning rate is very high you can just start train it too aggressively and it will lose most of the information there is a term called catastrophic forgetting so just to aware of this yeah but definitely my recommendation is start with freeze best practice and then if you want to play with the features and maybe tune it there is a set of techniques how to do it properly so learning create there is a slide that showing the best way how to do this so there is from zero to some specific value to ensure that you are not destroying existing features and then slowly decreasing your learning rate and there is specific way how to do it optimer schedule decedule for learning and it helps to prevent this kind of catastrophic forgetting issue. Yeah. So that's pretty much quick overview of on this transfer learning. Any questions so far? So then let's jump on the next lab. This one is pretty pretty close to real use cases I would say.  
**Apresentação de Oleksandr Saienko:** Er  
**Oleksandr Saienko:** So let me open another screen. So here is a lab named transfer learning fine tuning in in the same image models again I would recommend to to use boss lab and solution and try to play yourself as all of the options.  
   
 

### 02:50:42 {#02:50:42}

   
**Oleksandr Saienko:** So in this lab let's take a quick overview of this lab. Ja. So our first model so just to clarify all our needed inputs here and we will use a data set which contains images of flowers different sunflower roses etc five five five classes and we want to build specific image to classify different flowers So we just downloading this datet and here we just creating proper structure. So all of the image files with corresponding labels. So that's samples samples of this images and you see that there is a different resolution that's why we need to scale all of this images to a specific size. So we need to scale it to images 224 by 224\. That's our B size validations split. So we will use 20% for validation and 80% for training. Yep. So all of this steps is just datet preparation and our first approach will be neural network from scratch. So we arealing input data input image pixels then we have one convolutional layer then max p layer then another second convolutional layer max pulling layer so just two convolution blocks here and then flatening and then we are using classifly connected dense layer with dropout layer and that's our classes and soft max because it's a multiclass problem.  
   
 

### 02:53:09 {#02:53:09}

   
**Oleksandr Saienko:** So it's pretty simple convolutional network and we're using sequential API just to stack all of this layers together. Cross entropy loss is our loss function and that's already executed this step and you will explore results of this network and then we will discuss that's exactly where we want to use transfer learning so we will use this back to load mobile net image millions of images and we start with a simple freeze kind of backbond without training those features itself and that's a summary of this image net mobile trained on imaget you see that it's huge number of layers actually it contains input layer there is a kind of convolutional layer bch normalization layer activ so it's bit more kind of sophisticate much more sophisticated than we created manually and to train such model from scratch actually you need plenty of time and and huge datet there is a specific deepwise convolutional block so the key idea of this mobile net it's a neural network specifically designed for inference on edge devices like mobile phones so it's very lightweight and to provide you more insights this specific backbone also used as a part visual visual language modeln for kind of image classification tasks that can be used as a part of more complex models and as you can see we have almost 3 million parameters quite huge and trainable is zero because currently here and our model input layer is a place holder to to provide shape of your input data 224 by 224 because already scale scale this image.  
   
 

### 02:56:00 {#02:56:00}

   
**Apresentação de Oleksandr Saienko:** os  
**Oleksandr Saienko:** number kind ofaling pixel range because original from to 255 level of specific channels to scale it to from zero to one and that's our backbond So backbone it's not a single layer. It's a huge network basically here. And instead of recreating all of the stuff from scratch we just adding our own classification network small dense network. We have just just one layer basically we have one max pulling layer just to reduce dimensions then we have a dropout layer to avoid overfeitting and dense network fully connected layer with soft max activation function. So specifying number of classes and that's our summary of our model. So you see that now total number of parameters is is bit more than was in a backb but trainable parameter is only 4000 almost 5000 yeah 4.8 but all other almost 3 million parameters this one 2.99 99 parameters already learned from other data and that's it. We spin up the training of this model and let's explores results and discs. Ok. So and that will be one part of this exercise and then if you want to play with fine tuning you see that now we are not using this property if you not setting this to a false backb in case network only now parameters are trainable most Yeah.  
   
 

### 02:59:15 {#02:59:15}

   
**Oleksandr Saienko:** And now you see that you can run fine tuning. You will explore the results and then we will discuss what happened in this case. And then another part of this exercise is to configure proper schedule for your learning crate to avoid this catastrophic forgetting issue. There is how it should be configured. pretty much the same network and then we will explore what the difference between different options. Ok so any questions so far? Sounds good. Great. So then let me set because the model training process model tuning process will take bit longer probably let's take 30 minutes break and then we can back and discuss so I will set 14 timer. Sorry. Let let's make it 40 minutes because it will take time to So any questions, anything that I can help for now?  
**Danilo Jose de Castro Junior:** Thank  
**Oleksandr Saienko:** Great here coding.  
**Danilo Jose de Castro Junior:** Thanks.  
**Apresentação de Oleksandr Saienko:** Ora Tro Tur Ora  
   
 

### 03:41:43 {#03:41:43}

   
**Oleksandr Saienko:** Ok great. So question man to train a first model please thumbs up. Any specific kind of questions or something? something kind of not really good with this model. What happened with the accuracy for training and for test part? screen. Ok, I made a mistake and I run the the notebook again. So, still in training. So, let's review this lab. By the way, who managed to run the second model with mobile net backbone? and and train it. No, it's still running or Yeah.  
**Anderson Valerio da Silva:** Yes.  
**Pedro de Abrantes Fernandes:** It's running here  
**Oleksandr Saienko:** Yeah. Yeah. Probably let's keep it running. But to provide you more details I will just explore. Actually, we have 15 minutes just let me double check. Yeah, because my plan was to show my notebook that was already finalized incident spin up training as well. Let's discuss what we have now.  
   
 

### 03:44:03 {#03:44:03}

   
**Oleksandr Saienko:** Yeah. still training but after training you should find that actually this model is highly overfit because accuracy on on training set on validation accuracy is there is a significant difference even on training accuracy 72 per and validation here the next one is 85% and validation is pretty bad and loss function as well so there is a significant difference and basically why this happened because to train such network from scratch actually we need much more data and probably even our network tries to so in that case we found that network more like trying to memor specific elements per picture rather than and key issue for exes colors other stuff that is not really for for the flowers and the problem with this feature extractions feature extraction layer so we need to use much more complex and it it's just not enough data and kind of specific stuff and after this model is trained you should see that the second model will provide us much more much better results because we are using pretrained backbone for feature instruction for feature extraction and then training you should also see that training process itself faster because instead of training all of the layers from scratch we only training the last few layers which is basically one dense layer max and then this fine tuning actually fine tuning takes time but then you should see even bit better results with a fine tuning but here is yeah there is a tricky part because without proper learning schedule results might be not so good and after proper configure learning rate schedule because to avoid this kind of catastrophic forgetting  
   
 

### 03:47:38 {#03:47:38}

   
**Oleksandr Saienko:** we will start with very low learning rate and increase it slowly this kind of warm up face to avoid kind of change our weight to and slowly decrease learning the one of the technique to avoid catastrophic forgetting using cos dec schedule and the approach that you should be you should see much better results. kind of learning adoption just maybe I don't want to start new topic because we have just 10 minutes but I want to share a bit more kind of stuff related more close to practical cases. Yeah. Please thumbs up if you already may familiar with framework called media pipe. Have heard anything about media pipe framework? Thumbs up. If not, just thumbs down. No. Ok. Another question is there any maybe use cases that you need to deploy model on edge device like a mobile phone maybe iOS maybe even web application but on web browser that relevant or not relevant Yeah. Okay. Yeah, thank you.  
**Apresentação de Oleksandr Saienko:** Ora  
**Oleksandr Saienko:** Have a good weekend. Yeah. So just to spend few more minutes, I want to share there is a framework called media pipe studio.  
   
 

### 03:51:06 {#03:51:06}

   
**Oleksandr Saienko:** media framework and media pipe studio kind of way to play with this framework but what you can do is there is a set of very lightweight kind of prebuilt models and in that case you see that I'm using efficient net and this specific model is image classification and it's already detecting kind web camera. Yeah. So number of results I can adjust. So it's multicass trained on this huge image net. But the beauty of this framework is that you can find tune your model. So original there is a few models efficient net and mobile net based models and they are already trained on image to recognize one 1k 1000 classes different. So the feature extraction layer works pretty good already and you also had there is a provided code samples how to embed this kind of models to Android to iOS even using just python raspberry pi and even web browser so but also there is a cod samples image classifier but there is also samples how to find tune those kind of models for your specific use cases so it's kind of more like a additional layer more like a high level framework under the hood it uses tensor flow but instead of manually layers backbone all the stuff more to work with this framework and just let me find the way how to yeah so there is for example model customization notebook so there is a media pipe example how to this kind of model and it uses the same demo example with flower flower photos but instead of working with tensor flow API directly  
   
 

### 03:53:59 {#03:53:59}

   
**Oleksandr Saienko:** car API directly all you need is just to specify parameters that you want to use model type and then you can create this kind of model classifier specify training data, validation data and some set of options and then run your kind of model training. It's actually it uses transfer learning under the hood. Yeah. And then you can export model and then you can there is a TF light format and then you can embed this model to almost any kind of edge device. There is a set of parameters that you can specify here. You can even apply some technique to make model even smaller like quantization. So that's pretty kind of easy way to build to train your own specific model. So and that's not only for image classification you can find another types of for example object detection. Yeah. And of course you can play with this UI. but yeah it's bit limited number of models but you can get results very fast yeah so currently it tries to detect person yeah so image segmentation so now have this mask kind Yeah. What else? So there is other options here for text, for audio even for inference but it's mostly oriented on edge devices. Yeah. And the hot uses all of the techniques that that we already explored. Yeah. Sorry. So any questions so far? I seem that I shared wrong tab. Yeah probably too much for Friday. Okay. Any questions so far? Anything? Any? Great. So happy Friday. Yeah. So have a good weekend and let's continue Monday. Great. Thank you.  
**Anderson Valerio da Silva:** Bye bye.  
**Oleksandr Saienko:** Yeah.  
**Anderson Valerio da Silva:** Have a nice weekend.  
**Oleksandr Saienko:** Yeah. Great.  
   
 

### A transcrição foi encerrada após 04:09:26

*Esta transcrição editável foi gerada por computador e pode conter erros. As pessoas também podem alterar o texto depois que ele for criado.*