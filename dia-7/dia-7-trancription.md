# 📝 Anotações

18 de nov. de 2025

## Sul America: Google Cloud Advanced Solutions Lab for AI/ML

Convidados [Concepcion Diaz](mailto:condiaz@google.com) [Oleksandr Saienko](mailto:osaienko@google.com) [ASL Operations](mailto:asl-operations@google.com) [Danilo Jose de Castro Junior](mailto:danilo.junior@sulamerica.com.br) [Fabio Andreotti](mailto:fandreotti@google.com) [alexandre.neto@sulamerica.com.br](mailto:alexandre.neto@sulamerica.com.br) [allan.barbosa@sulamerica.com.br](mailto:allan.barbosa@sulamerica.com.br) [anderson.valerio@sulamerica.com.br](mailto:anderson.valerio@sulamerica.com.br) [felipe.barbosa@sulamerica.com.br](mailto:felipe.barbosa@sulamerica.com.br) [Hercules Guidone Junior](mailto:hercules.guidone@sulamerica.com.br) [luan.jesus@sulamerica.com.br](mailto:luan.jesus@sulamerica.com.br) [Matheus Azevedo Barbosa](mailto:matheus.barbosa@sulamerica.com.br) [rodrigo.perlin@sulamerica.com.br](mailto:rodrigo.perlin@sulamerica.com.br) [silvia.gomes@sulamerica.com.br](mailto:silvia.gomes@sulamerica.com.br) [pedro.abrantes@sulamerica.com.br](mailto:pedro.abrantes@sulamerica.com.br) [Sulamerica | ASL | \[v AMER - 25 - 003\]](mailto:vamer.25.003@asl.apps-eval.com) [herbert.murano@sulamerica.com.br](mailto:herbert.murano@sulamerica.com.br) ~~[Wanja Hvorov](mailto:wanjah@google.com)~~ ~~[Daniela Kwaks](mailto:dkwaks@google.com)~~ ~~[Miriam Ramos](mailto:miriamramos@google.com)~~

Anexos [Sul America: Google Cloud Advanced Solutions Lab for AI/ML](https://www.google.com/calendar/event?eid=MGN1cDQ4Y201bHU2dG1pdGdobnUxNDVncThfMjAyNTExMThUMTIwMDAwWiBrbWFuZnJlZG9uaWFAZ29vZ2xlLmNvbQ) 

Registros da reunião [Transcrição](?tab=t.y7iglbulrl8c) 

### Resumo

Oleksandr Saienko apresentou a arquitetura de autoencoder, a engenharia de recursos com BQ ML e a implantação de modelos, demonstrando que os modelos iniciais de classificação e regressão não apresentavam um desempenho ideal. A discussão avançou para redes neurais, onde Matheus Barbosa contribuiu para a criação de redes neurais profundas, e Pedro de Abrantes Fernandes e Danilo Jose de Castro Junior participaram da discussão sobre a aplicação de Redes Neurais Convolucionais (CNNs) 1D para séries temporais. Oleksandr Saienko detalhou as Redes Neurais Recorrentes (RNNs) e a arquitetura Long Short-Term Memory (LSTM), e em seguida introduziu o processamento de texto, incluindo tokenização e embeddings, com Concepcion Diaz e Pedro de Abrantes Fernandes agradecendo a Saienko pela sessão antes do encerramento.

### Detalhes

*Tamanho das anotações: Padrão*

* **Revisão do Autoencoder e Dados de Sequência** Oleksandr Saienko iniciou a reunião recapitulando o autoencoder, destacando que essa arquitetura permite o uso de dados não rotulados, utilizando um codificador e um decodificador com uma camada de gargalo intermediária ([00:00:00](#00:00:00)). Eles explicaram que isso permite a reconstrução de dados de entrada, como imagens 28x28 em escala de cinza, a partir de uma representação de baixa dimensão, atuando como uma técnica de redução de dimensionalidade. Oleksandr também mencionou o uso do autoencoder para detecção de anomalias e remoção de ruído, sendo suportado até mesmo por funções do BQ ML ([00:06:49](#00:06:49)). Em seguida, a discussão mudou para dados de sequência, onde a ordem dos eventos é significativa, como na linguagem ou dados de vídeo, e como as janelas deslizantes podem ser usadas para criar conjuntos de dados e recursos a partir de dados históricos ([00:09:27](#00:09:27)).

* **Engenharia de Recursos e Modelagem com BQ ML** Oleksandr Saienko abordou a importância da engenharia de recursos para a previsão de séries temporais, incluindo o uso de estatísticas resumidas e funções analíticas de janela em SQL para criar recursos significativos ([00:12:29](#00:12:29)). Eles apresentaram o BQ ML como uma ferramenta poderosa para a construção de modelos, demonstrando a criação de modelos de regressão logística e linear usando recursos gerados, mesmo que parcialmente automatizados ([00:15:11](#00:15:11)). A revisão do laboratório revelou um modelo de classificação que podia prever apenas 27% dos casos de queda de preços e 31% dos casos de aumento, indicando que o modelo não era muito bom, embora fosse melhor do que simplesmente prever a classe mais comum ([00:20:54](#00:20:54)).

* **Implantação de Modelos e Inferência em Tempo Real** Oleksandr Saienko descreveu o processo de inferência em lote usando \`ml.predict\` no BQ ML, observando que o processo é fácil e sem servidor. Para inferência em tempo real, eles explicaram que o modelo precisa ser registrado no registro de modelos do Vertex AI e implantado em um endpoint do Vertex AI, o que permite previsões em milissegundos ([00:23:47](#00:23:47)). Oleksandr mencionou que o modelo de regressão também construído apresentou um R-quadrado não muito bom, mas o mesmo processo de registro e reimpressão pode ser usado. Em relação ao AutoML, eles indicaram que, embora o serviço prepare modelos de previsão muito bons, o objetivo da sessão era explorar os detalhes internos dos modelos, o que poderia ser explorado em projetos Capstone ([00:25:31](#00:25:31)).

* **Redes Neurais para Previsão de Séries Temporais** Oleksandr Saienko introduziu o uso de Keras e redes neurais para dados de séries temporais, começando com um modelo de classificação multiclasse simples usando regressão logística, que utiliza a entropia cruzada categórica e a precisão como métricas de validação ([00:28:46](#00:28:46)). Eles exploraram como usar cada elemento da sequência como entrada separada em uma rede neural densa ([00:31:40](#00:31:40)). Matheus Barbosa contribuiu para a discussão sobre a criação de uma rede neural profunda, sugerindo a necessidade de mais de uma camada oculta e uma função de ativação não linear. Oleksandr confirmou, explicando que a adição de camadas e funções de ativação como ReLU tornaria o modelo não linear e, portanto, uma rede neural profunda, e também mencionou a regularização L1 para evitar o overfitting ([00:35:18](#00:35:18)).

* **Redes Neurais Convolucionais para Séries Temporais (CNNs)** Oleksandr Saienko perguntou sobre a aplicação de CNNs para séries temporais, observando que a diferença entre a imagem (bidimensional) e a sequência (unidimensional) exige o uso de uma camada convolucional unidimensional ([00:37:14](#00:37:14)). Eles usaram exercícios com diferentes filtros para demonstrar como a operação de convolução pode extrair recursos de dados de séries temporais, como detectar quedas ou picos. Pedro de Abrantes Fernandes e Danilo Jose de Castro Junior participaram da discussão sobre a função dos filtros e a suavização das bordas ([00:40:35](#00:40:35)) ([00:46:43](#00:46:43)). Oleksandr concluiu que as CNNs podem criar recursos mais complexos por meio de camadas adicionais e que o processo envolve o achatamento da entrada, a aplicação de \`convolution 1D\` e, opcionalmente, o uso de \`max pooling\` para reduzir dimensões antes de uma camada densa ([00:51:23](#00:51:23)). Oleksandr revisou a implementação em Keras, explicando que a \`convolution 1D\` pode lidar com canais, mas para uma única série temporal, é usado um canal ([00:56:51](#00:56:51)).

* **Configuração da Camada Convolucional 1D** Oleksandr Saienko detalhou a camada convolucional, explicando o uso de um filtro de cinco elementos que desliza pela sequência, produzindo um valor em cada passo. Com cinco filtros, a saída consiste em cinco mapas de características, projetados para detectar diferentes características na entrada. Ele também esclareceu que o 'padding' igual a 'valid' significa que o filtro se move apenas sobre os elementos que são dados originais, sem adicionar elementos vazios para manter o tamanho da saída, respondendo a uma pergunta de Silvia Claudino Martins Gomes ([00:59:27](#00:59:27)).

* **Estrutura da Rede Neural para Séries Temporais** Oleksandr Saienko descreveu o fluxo após a camada convolucional, onde os resultados são "achatados" (flatten) para converter os mapas de características em um vetor unidimensional único. Em seguida, uma camada densa com função de ativação ReLU e uma camada final SoftMax atuam como o classificador, utilizando as características extraídas pela camada convolucional ([01:02:48](#01:02:48)). Saienko contrastou essa abordagem, onde a rede aprende a extrair características, com exemplos anteriores que usavam extração manual (como média e máximo) ([01:05:20](#01:05:20)).

* **Estratégia de Desenvolvimento e Avaliação do Modelo** Saienko delineou a abordagem para o laboratório prático, que começa com um modelo linear simples, avança para uma rede neural profunda (DNN) com camadas de ativação, e depois incorpora a camada convolucional 1D para extração de características ([01:05:20](#01:05:20)). Ele especificou que os participantes deveriam começar com a pasta de previsões de séries temporais e trabalhar nas três primeiras opções (linear, DNN e convolucional). Os dados de entrada para esses modelos são valores brutos (coluna 'close values prior to 160') da tabela de dados, em vez de características pré-definidas ou agregadas ([01:07:35](#01:07:35)).

* **Preparação e Normalização dos Dados** O processo de preparação dos dados envolve a codificação do alvo 'direction' (down=0, stay=1, up=2) e o uso de uma função lambda em Python para mapear o alvo em um formato numérico. Além disso, os valores brutos são normalizados usando a padronização (em torno da média com desvio padrão), o que é benéfico para redes neurais. Saienko também mencionou a importância de criar divisões de dados de treino, avaliação e teste, usando uma divisão com reconhecimento de tempo ([01:10:25](#01:10:25)).

* **Instruções do Laboratório e Resultados Iniciais do Modelo** Oleksandr Saienko estabeleceu um cronômetro de 30 minutos para os participantes implementarem os três primeiros modelos, instruindo-os a parar antes de iniciar a seção de Redes Neurais Recorrentes (RNNs) ([01:15:51](#01:15:51)). Ele apresentou os resultados iniciais, observando que o modelo linear atingiu uma precisão ligeiramente melhor (32% em seu caso) do que o modelo de linha de base (29%), que apenas prevê a classe majoritária. O modelo de rede neural profunda demonstrou uma melhoria adicional (34% em seu caso) ([01:47:33](#01:47:33)).

* **Desempenho e Benefícios da CNN 1D** Saienko discutiu os resultados da Rede Neural Convolucional (CNN), reiterando que seu principal benefício é a capacidade de aprender a extrair e reutilizar características ao longo da sequência temporal e em novos dados. Embora os resultados em sua execução inicial fossem inconsistentes ou não significativamente melhores do que a DNN (32% a 33%), ele enfatizou que, em geral, o modelo CNN deve apresentar melhor acurácia ([01:50:25](#01:50:25)). Danilo Jose de Castro Junior perguntou se ele poderia enriquecer com a previsão do mercado de ações, ao que Saienko respondeu que eles poderiam trabalhar nisso no projeto Capstone de duas semanas ([01:52:50](#01:52:50)).

* **Introdução às Redes Neurais Recorrentes (RNNs)** Oleksandr Saienko introduziu o próximo tópico, Redes Neurais Recorrentes, como uma área que não é totalmente intuitiva, mas essencial para entender antes das arquiteturas Transformer ([01:52:50](#01:52:50)). Ele explicou o conceito principal das RNNs: alimentar a sequência elemento por elemento, com a rede utilizando informações históricas ou anteriores, diferentemente da CNN que usa uma janela de entrada. Ele também verificou que alguns participantes, como Anderson Valerio da Silva, já tinham familiaridade com RNNs, LSTMs ou GRUs, alguns por lazer ([01:55:08](#01:55:08)).

* **Redes Neurais Recorrentes (RNN) e Estado Oculto** Oleksandr Saienko explicou que as RNNs podem lidar com sequências de comprimento variável ao alimentar elementos sequenciais, permitindo que todos os elementos afetem um estado oculto interno, mais compacto ([01:58:28](#01:58:28)). Esse estado oculto atua como a memória da rede, representando o histórico dos elementos passados e sendo usado em conjunto com a nova entrada para produzir uma previsão ([02:00:57](#02:00:57)). Eles observaram que uma RNN é uma célula única com um único conjunto de pesos que são atualizados em cada iteração ([02:04:02](#02:04:02)).

* **Desafios das RNNs "Vanilla" e a Importância das Funções de Ativação** Oleksandr Saienko detalhou que o problema com a abordagem simples das RNNs ("vanilla") é o desaparecimento e a explosão de gradientes, especialmente com sequências longas, tornando difícil o seu funcionamento como esperado ([02:04:02](#02:04:02)). Eles revisitaram as funções de ativação *sigmoid* (com saída entre 0 e 1\) e *tangente hiperbólica* (*tanh*, com saída entre \-1 e 1\) como elementos cruciais para as arquiteturas mais avançadas, como a LSTM ([02:10:23](#02:10:23)).

* **Long Short-Term Memory (LSTM) e Portões** Oleksandr Saienko apresentou a arquitetura Long Short-Term Memory (LSTM) como uma solução para o problema de dependências de longo prazo instáveis nas RNNs ([02:10:23](#02:10:23)). A célula LSTM possui três portões principais: o **Portão de Esquecimento** (verde), o **Portão de Entrada** (azul) e o **Portão de Saída** (vermelho) ([02:13:06](#02:13:06)). O Portão de Esquecimento, que utiliza a função *sigmoid*, decide quanta informação da memória de longo prazo anterior deve ser propagada para a próxima célula ([02:18:14](#02:18:14)).

* **Mecanismos do Portão de Entrada e da Memória de Longo Prazo da LSTM** Oleksandr Saienko descreveu o Portão de Entrada, que utiliza a função *sigmoid* para determinar a porcentagem de informação nova a ser adicionada e a função *tanh* para mapear o valor em si (entre \-1 e 1). Eles explicaram que esse portão é a forma de adicionar novas informações à memória de longo prazo, que é então atualizada ([02:20:52](#02:20:52)). A célula LSTM é capaz de trabalhar com memória de longo prazo, ajustando o impacto em diferentes partes da rede ([02:27:22](#02:27:22)).

* **Portão de Saída e Arquiteturas Avançadas** Oleksandr Saienko detalhou que o Portão de Saída usa a memória de longo prazo como entrada para uma função *tanh* e usa o estado oculto e os dados de entrada (via função *sigmoid*) para estimar a porcentagem dessa memória a ser passada para a saída e o novo estado oculto ([02:23:57](#02:23:57)). Eles mencionaram o GRU (Gated Recurrent Unit) como uma abordagem similar e mais simples, com apenas dois portões, notando que, atualmente, as arquiteturas Transformer estão se tornando mais focadas ([02:29:54](#02:29:54)). Danilo Jose de Castro Junior concordou com Oleksandr Saienko para manter o foco e evitar complexidades adicionais ([02:36:44](#02:36:44)).

* **Implementação e Modelos Híbridos com LSTM** Oleksandr Saienko mostrou como a LSTM é implementada no TensorFlow, simplificando a criação de toda a complexidade interna ao usá-la como uma camada ([02:32:26](#02:32:26)). Eles apresentaram exercícios de laboratório que incluem a construção de redes baseadas apenas em LSTM e a criação de uma rede neural recorrente multicamadas, utilizando o GRU nesse exemplo. Além disso, eles propuseram modelos híbridos, combinando Redes Neurais Convolucionais (CNN) com RNNs, onde a LSTM pode trabalhar com *features* extraídas pela CNN ou vice-versa, para classificação ([02:34:32](#02:34:32)).

* **Revisão do Laboratório Anterior e Transição para Modelos de Texto** Oleksandr Saienko iniciou a sessão estabelecendo um cronômetro de 40 minutos para a revisão do laboratório anterior. Ele mencionou que o laboratório anterior demonstrava várias opções para trabalhar com dados sequenciais, incluindo redes neurais recorrentes (RNN) baseadas em LSTM, que apresentaram melhor precisão na validação do que os resultados anteriores ([02:38:59](#02:38:59)). Saienko também revisou experimentos que combinavam redes neurais convolucionais (CNN) e RNNs, observando que os resultados eram progressivamente melhores, embora o último teste fosse um pouco pior do que o anterior ([03:21:39](#03:21:39)).

* **Introdução aos Modelos de Texto e Casos de Uso** Oleksandr Saienko apresentou o próximo tópico, que são os modelos de texto, uma área de grande interesse no momento ([02:38:59](#02:38:59)). Ele destacou que, ao contrário dos dados numéricos ou de imagem (que são vetores bidimensionais de números), o trabalho com texto apresenta o desafio de como lidar com sequências de texto. Saienko listou vários casos de uso para modelos de texto, como detecção de spam, estimativa do nível de satisfação do cliente a partir de avaliações, classificação de documentos por tópico e determinação da autoria de textos (por exemplo, se um texto foi escrito por Shakespeare) ([03:21:39](#03:21:39)).

* **Transformação de Texto em Representação Numérica através de Embeddings** Oleksandr Saienko explicou que a linguagem é uma sequência onde cada elemento é um token, e a sequência de entrada de texto precisa ser transformada em uma sequência de vetores numéricos, ou *embeddings*. Ele descreveu os *embeddings* como uma forma de transformar um vetor esparso de entrada (como um vetor *one-hot encoded*) em um vetor denso e significativamente menor, um processo que envolve uma camada conectada e vetores aprendidos durante o treinamento do modelo ([03:24:36](#03:24:36)). Saienko detalhou o processo de conversão de sentenças, que envolve a tokenização das sentenças, a conversão de cada palavra em um *embedding* e, então, a obtenção de um tensor que pode ser usado como entrada para um modelo de classificação ([03:27:57](#03:27:57)).

* **Etapas para Converter Sentenças em Sequências de Inteiros e *Padding*** Oleksandr Saienko descreveu as etapas para transformar sentenças em representações numéricas, começando pela divisão de cada sentença em tokens e a criação de um vocabulário (mapeamento de token para inteiro). A próxima etapa é codificar cada sentença como uma sequência de números inteiros usando o vocabulário como uma tabela de pesquisa ([03:27:57](#03:27:57)). Finalmente, Saienko explicou a necessidade de *padding* (preenchimento) para garantir que cada sequência de entrada tenha um comprimento constante, mesmo que redes neurais recorrentes (RNNs) não exijam essa restrição. Ele também mencionou a classe \`text vectorization\` para pré-processar os dados, que usa um método \`adapt\` para criar o vocabulário e permite especificar o comprimento da sequência de saída (\`output sequence Lance\`) e o número máximo de tokens (\`max number of tokens\`) ([03:31:15](#03:31:15)).

* **Conversão de Inteiros em Vetores Numéricos (Embeddings) e Simplificação** Oleksandr Saienko explicou a etapa final da conversão, onde cada inteiro da sequência de *padding* é transformado em um vetor numérico por meio de *embeddings*, o que requer a especificação do tamanho do vocabulário, da dimensão de saída (tamanho do vetor *embedding*) e do comprimento da sequência de entrada ([03:31:15](#03:31:15)). Ele destacou um ponto crucial: com um conjunto de tokens de saída, haverá um número de vetores, por exemplo, um vetor de 128 dimensões por 15 tokens. Uma técnica de simplificação que Saienko sugeriu é calcular o vetor médio em vez de usar técnicas mais complexas como convoluções ou pooling ([03:34:23](#03:34:23)).

* **Arquiteturas de Modelo de Texto** Oleksandr Saienko explicou o uso de camadas densas com a função de ativação soft max e perda de entropia cruzada para criar um modelo de classificação que resulta em classes N com probabilidades ([03:37:45](#03:37:45)). Saienko descreveu o uso de Redes Neurais Recorrentes (RNN) para classificação de texto, onde cada elemento da sequência é um vetor de *embedding* separado, o que permite manter o estado da rede e capturar dependências entre *tokens*. Eles notaram que, embora esse seja um método "da velha guarda", ele é um bom ponto de partida, pois abordagens semelhantes funcionam em arquiteturas mais novas ([03:40:12](#03:40:12)).

* **Implementação de RNN com Keras API** Oleksandr Saienko detalhou como usar a API Sequencial do Keras para construir um modelo RNN para classificação de texto. Isso envolve o uso de uma camada de pré-processamento de vetorização para produzir uma sequência de inteiros a partir da entrada de *string*, seguida por uma camada de *embedding* e, em seguida, uma camada GRU (uma forma de RNN), cuja saída alimenta uma camada densa com soft max. Saienko mencionou que eles revisitarão esses conceitos, com mais foco em modelos de texto e novas arquiteturas, no dia seguinte ([03:40:12](#03:40:12)).

* **Laboratório de Classificação de Texto com Keras** Oleksandr Saienko orientou os participantes a iniciarem o laboratório de "classificação de texto com Keras" na pasta de modelos de texto. Eles explicaram que o laboratório usaria diferentes arquiteturas para classificação de texto e o conjunto de dados Hacker News, que está publicamente disponível no BQ, com o objetivo de prever a fonte de um artigo com base no título e na URL. Saienko demonstrou como eles extraem a fonte da URL usando expressões regulares e observou que, embora o conjunto de dados contenha muitas fontes, eles usariam apenas uma parte dessas informações ([03:42:52](#03:42:52)).

* **Processamento de Dados e Modelo DNN Inicial** Oleksandr Saienko descreveu as etapas de processamento de dados para o laboratório, incluindo o mapeamento de fontes de entrada para classes e a criação de vetores *one-hot encoding*. Em seguida, eles discutiram a divisão do conjunto de dados em conjuntos de treinamento e teste e a conversão em um tensor, juntamente com o uso de uma camada de vetorização de texto para construir um vocabulário de 20 mil *tokens* ([03:45:41](#03:45:41)). Saienko apresentou a primeira abordagem, uma Rede Neural Profunda (DNN), que inclui camadas de pré-processamento, *embedding* (onde os vetores são calculados a média), e uma camada densa com soft max para classificação, observando que o *embedding* será aprendido durante o treinamento do modelo ([03:48:02](#03:48:02)).

* **Conclusão da Sessão** Concepcion Diaz expressou que o cérebro estava sobrecarregado após a palestra de hoje, à qual Oleksandr Saienko concordou, observando que o conteúdo relacionado a LSTM era provavelmente a parte mais complicada, mas que não era tão popular atualmente. Saienko informou aos participantes que eles aprenderiam algo mais complicado no dia seguinte. Concepcion Diaz e Pedro de Abrantes Fernandes agradeceram Saienko, e a sessão foi encerrada, com Saienko se oferecendo para ficar mais 10 minutos para perguntas ([03:48:02](#03:48:02)).

### Próximas etapas sugeridas

- [ ] Oleksandr Saienko sugerirá que o grupo utilize o modelo BQ ML ou algo semelhante para os projetos capston.  
- [ ] Oleksandr Saienko irá falar mais detalhadamente sobre embeddings amanhã.

*Revise as anotações do Gemini para checar se estão corretas. [Confira dicas e saiba como o Gemini faz anotações](https://support.google.com/meet/answer/14754931)*

*Please submit bugs via [buganizer](https://b.corp.google.com/issues/new?component=1419801&template=1877548&customFields=1362289%3Aw-_4P4dJrdov2GQczAO3DxIYOAIIigIgABgFCA&customFields=1464251%3Astandard) and provide feedback via a [breve pesquisa.](http://go/tnfm-feedback-form?confid=w-_4P4dJrdov2GQczAO3DxIYOAIIigIgABgFCA&detailid=standard) Either link will grant you a shiny Moma badge.*

# 📖 Transcrição

18 de nov. de 2025

## Sul America: Google Cloud Advanced Solutions Lab for AI/ML \- Transcrição

### 00:00:00 {#00:00:00}

   
**Rodrigo Perlin:** Hello.  
**Oleksandr Saienko:** Hello H  
**Rodrigo Perlin:** So  
**Anderson Valerio da Silva:** Hello.  
**Alexandre Neto:** Hello.  
**Concepcion Diaz:** Hello.  
**Alexandre Neto:** Hello.  
**Concepcion Diaz:** Hello.  
**Alexandre Neto:** Hello.  
**Concepcion Diaz:** Good morning.  
**Alexandre Neto:** Hou.  
**Matheus Barbosa:** Morning.  
**Oleksandr Saienko:** Let's wait few more minutes and then start.  
**Luan Jesus:** Morning.  
**Oleksandr Saienko:** Ho. One more minute and start.  
**Danilo Jose de Castro Junior:** Morning.  
**Concepcion Diaz:** Morning Men  
**Oleksandr Saienko:** Let's start. Yeah. So hello everyone. Me any questions anything that we can discuss any questions? All good. Great. So let's then just on very high level recap what we learned on last session. Okay. So yesterday we started with auto encoder. Yep. minut configure my screen. So that's basically architecture that allowing you to use unlabeled data. And the key idea is that you have two parts encoder and decoder and bottle neck layer in between. In that way you can kind of create a model that will able to kind of reproduce your input data.  
   
 

### 00:06:49 {#00:06:49}

   
**Oleksandr Saienko:** In our case input image as a output image and depend on your bottleck layer you can kind of reconstruct original image by using this low dimensional representation. So yesterday we just used layer of two neurons which is pretty small to kind of reconstruct original image which is 28 by 28 gray scale pixels. Yeah. Which is amazing level of compression I would say. Yeah. And of course that's not just a fun experiment used and one of the key idea is that by using this kind of lower space low dimensional space representation it's much easier to apply kind of any type of traditional unsupervised machine learning like a clustering. So in that case showing that there is just labels from original datet but as you can see it's very easy to apply traditional techniques because we have just two dimensions two floating point values. Another point is that it works like a dimensionality reduction technique and for this specific case for images. Yeah. Another idea is that we can basically estimate train laws as a distribution and then use this L for any new data. and is following the pattern or not kind of this on new image is quite high unusual that's an anomal so one of the use case is use it for anomaly detection and by the way it's not only for images you you can use auto encoders for any kind of data and for it's widely used for anomal detection and as I mention before we even have BQ BQ ML function  
   
 

### 00:09:27 {#00:09:27}

   
**Oleksandr Saienko:** specifically to create auto encoder models which is pretty cool from my point. Yeah. Another use case is the noising your data. So if your image contains a lot of noise by using this kind of compressed representation and then reconstruct your original image you see that we can eliminate a lot of noise. That's an example and we had a lab related to auto encoder. Ok cool. Great. So then we started with sequence data. Yeah. So we found that there is a variety of other data sources and the idea is that sequence data where order makes sense. In this case we have flip coin that is fair coin and it's not really a sequence data because each time you will get totally independent measure. ine our prevs someh can kind of we can use it as a useful information for our new observation to predict future that's we can a sequence so it's a ordered set of events when all kind of some prev events language sequence data because order is matter and each word make effect to new to a next word image data as well it depends how you treat this but in general it's also a sequence data and of course video more obv because one dimension different type of models one to sequence sequence to sequence so that's nowadays variety of different types of such kind of models and use cases already at this export and we found that one of the way how  
   
 

### 00:12:29 {#00:12:29}

   
**Oleksandr Saienko:** to create features is to use sliding window over your historical data and in this sliding window different techniques find this yeah so we have sliding window and all of the information this widow can be used to create features in our case we we can and a label that is something that we we want to predict by using those features created features. Yep. So that's just about the way how to create data set. We started with quick kind of small project. Ok. So then we talked about feature engineering because to predict our label we need to kind of use information from time window to to create our features meaningful features to predict our label and we found that so easy because sometimes we just records. Yeah. And there is a several let's say we can't use labels as e not labels we can we can't use input records as for different reasons because sometimes this we just don't have enough records from one customer to compare so the size of the input our re input data and have possible options of course we can just truncate some kind of data and impute just zeros let's say to this missing data which is not really good in any case it will affect our output data but the most common approach is to use different summary statistics number ofatures man mostly using domain expertise generated in kind of automated way and then you can train a model and by using techniques to estimate feature impact like promotation  
   
 

### 00:15:11 {#00:15:11}

   
**Apresentação de Oleksandr Saienko:** Ora  
**Oleksandr Saienko:** importance then you can exclude all of the features that contribut early approach for automated machine learning even I work with such project as well but now yeah so we explore different sequel options that we can use to create those features. In that case, it's analytic window functions. Quite common approach. And of course we can use row values as is but we need to do something more than just use R data for this. That's something that we will discuss today. Also we talk that we also can transform our original machine learning problem into something different. For example, we instead of regression model, we can build a classification model. Some use cases, it makes sense and even can provide you better results. Head up and the next one and we started with BQ ML. which is nowadays very powerful and server you already have all kind of if you already have data in big very easy to build mod that way so we started with simple logistic regression and created those kind of set of different features in mostly let's say manual but a bit automated way because there is a script generates all combinations to window sizes and different aggregation techniques.  
   
 

### 00:17:36

   
**Oleksandr Saienko:** In that way we created set of features and here's our target. And another idea is to use linear regression as well just to create regression model to predict normalized change by using the same features. Let's say and it seems that the last lab we just started. just to review this lab please thumbs up who manage to finalize this lab and and get machine learning model in a big and thumbs down if you need maybe more time or there is some questions around ml Everybody is finish this lab. Okay, great. So let's just quickly review to ensure that we on the same page. Okay. find so using bll for model train let ser in that way quick note currently we are exploring more like a manual way how to create features for time series because bquery actually contain another models like aima and other times fm that is under the hood will kind we are creating those features manually and we are using more simple models like linear logistic regression or the classification just to understand the internals of the modeling so that's the idea of 's review and there is a few helper methods. We just need to check the data set is already exist or create the data set and we we are creating tables with features.  
   
 

### 00:20:54 {#00:20:54}

   
**Oleksandr Saienko:** is dat created and you see that different features close mean like mean max per different window sizes average etc and what we want to predict here is our direction is it price goes down goes up etc yeah And create model pretty simple. We just need to choose model type specify all of the features and specify input column that we want to predict. Yeah. And actually you should be able after this execute all of the cells you should be able to see those model in a big quy. So here is my stock market data set and there is a two models here. One is direction model. You should see this models as a separate item in this datet and all of tables that we created for during our feature engineering here direction model let's take a quick look so there is some details that just to ensure that like different hyper parameters like is there any regularization et our tety pred direction and all of the features that are using from input datet training matric so you can explore training cla duration of duration and you see learning here and our evaluation this one is pretty interesting because you see that we have matrics here like precision recall accuracy f score And we have a confusion matrix and as you can see we have two labels we have just three labels down stay and up and and predicted labels and actually we are able predict only 27% of cases where our price goes down 76 where on just a stay and just 31% when prices up.  
   
 

### 00:23:47 {#00:23:47}

   
**Oleksandr Saienko:** So our model not really good. Yeah. But it at least it's better than uh just predict like most common class for example. Yeah. And like more like from practical perspective it's pretty easy to run inference. So you just need to use ml. predict artifact feed input data into this model and you will get predictions that that's pretty easy. You even don't need to deploy anything because it's more like a serverless way to use it. But the problem here it it works only in a batch mode. just you can run it in a budge. If you want to use it as a for real time inference then you need to add this model to a vertex AI model registry. I would say most of the models already supported but there is some restrictions. Not all of the models you can register basically because need to double check which one is supported but most of them already supported. And after you register this model basically you can deploy this model to a vertex AI end point and then you can use it for real time inference like milliseconds.  
   
 

### 00:25:31 {#00:25:31}

   
**Oleksandr Saienko:** vertex prediction server note any production please thumbs up if already using production or something already  
**Apresentação de Oleksandr Saienko:** Ora  
**Oleksandr Saienko:** work so Great great then I I would suggest to maybe to use this maybe in our during our capston projects that will be cool. Let me go back to BQ and the second model that we build is more like a another type of model which is regression model. You can see our target here just flotting flat number predicted normalized change and pretty much the same features. Same features actually again we can explore training matrix not much training matrix here and a square actually not really good. It makes sense but it's just and again we can use the same ml predict method to to use batch mode for prediction. everything under the hood and by the way if you want to retrain reuse existing model to retrain a new model in that case you can check the hyper parameters it's kind of warm start when uh hyper parameters from your previous model can be to train model new data and of course the same we can register it to a vertex model registry so that's a quick let's probably take a look on yeah so there is a missing part here that is related to auto ml So created models explored the results of the model and nowadays a bit outdated slide because now this forecasting is not in preview gave vertex kind of black box because all you need is create proper data set configure all of the input parameters not not to much parameters and click create or train button  
   
 

### 00:28:46 {#00:28:46}

   
**Oleksandr Saienko:** and autom service will prepare pretty good model actually for you but our goal more like explore internals. So probably we can try this as well but that's more like maybe we can play with this using CSTON project but pretty much the same you can check all of the matrix kind of confusion matrix precision recall curve all of this stuff also it's built in visualization Actually in vertex C we have at least several ways how to visualize those metrics depends on your service because vertex AI auto contains kind of separate service to visualize those matrics. QML also contains built visualization for matrix and also have cub flow pipelines which is also allowing you to create evaluation matrix and visualize it in cupfow pipeline UI. So number of different options. Any questions so far? All good. Great. So now let's try to to check what the how to use caras and neural networks for time serious data.  
**Apresentação de Oleksandr Saienko:** Ok.  
**Oleksandr Saienko:** Let me go to another slide. Okay. So, how to use linear and deep neural network for time serious prediction? So again we have prepared datet that actually contains two different targets one for regression another for classification let's start with the simple multicass classification just to remind you that we are using categorical crossenthropy for for multicass classification and accuracy our matri validation so the key idea that ok we have  
   
 

### 00:31:40 {#00:31:40}

   
**Oleksandr Saienko:** our time serious data just set of just as a sequence with fixed size And what if will use each element of the sequence as a separate input to our model? So our the question is our windows size is as far as remember 260\. So how many inputs input shape do have here? So any any ideas what will be the shape of input data for our neural network if we have den layer as a input So it should be exact same number. and number of labels our output layer labels so that will be a network fully connected network which contains three inputs and number of outputs. image classification very first model linear model that we used for to classify images and that was our first approach use dance layer another point that you see that currently we using soft marks use soft activation function second kind of layer but remember that this kind of model is just a simple linear model and will be okay that will be our first approach so we API and because kind of linear model our sorry what I need to change here to create deep neural network change changes needs to be deural network any ideas what the difference between linear model and deep neural network is several differences  
   
 

### 00:35:18 {#00:35:18}

   
**Matheus Barbosa:** need activation function not linear anymore but you also need more than one layer hiden layer  
**Oleksandr Saienko:** Exly. Yeah, that's that's true. So that I need to change is basically I can't edit here but so exactly. So I need to add more layer like more than one for example and instead of using linear because it it's bit tricky because we can use soft max as just last layer but in this dense layer we can use for example rel activation function. Yeah. So there is a two thing that you need to do. Make this layer nonlinear because default activation function is just x y. And in with this activation function it doesn't make sense to add a new layers your final model will be linear. Yeah, that's the problem and we need to change activation function and add more layers. After that we can say yes, that's a deep neural network. Yeah. So in that case we added a layer with activation function which is R and in that way you see that I have a loop and I can just iterate over different values of number of neurons in hidden layers.  
   
 

### 00:37:14 {#00:37:14}

   
**Oleksandr Saienko:** And in that way to experiment with different architectures regularization that's basically way how to avoid overfitting. as we already learn that we can use dropout but another way is to use L1 regularization which is basically penalizing weights which is too high less sorry less than some number let's say and in that case those values in that canofing key regularization per layer so that case we are using only on the last layer this kind of regularization and it works mostly when your activation function is linear would say that's more more commonly more use drop out make it clear so our first approach will be to use linear then will try to use deep neural network and finally what about convolutional neural networks is possible to use convolutional neural network  
**Apresentação de Oleksandr Saienko:** Ora  
**Oleksandr Saienko:** for time series What the difference between image and sequence? Let's say time sequence.  
**Matheus Barbosa:** dimensional dimensional diensional.  
**Oleksandr Saienko:** Yeah. So with image we have like height sorry height let's say and w yeah so we have two dimensions with a sequence is just time dimension but it's one dimension and when we are working with images we are using this two dimensional dimensional to create feature maps but we can use the same convolution with one dimensional data we just need to use kind of window and again we can use convolutional layer but in that case one dimensional convolutional layer So exact same approach actually applicable for time serious data.  
   
 

### 00:40:35 {#00:40:35}

   
**Oleksandr Saienko:** Let's take a closer look. So our time serious data here just in the chart and few exercises just to understand how convolutional operation can help us to extract features from time serious data. Let's say we have this kind of time serious chart. And assuming we are using convolution with this kernel or there is a four different options. one dimensional convolutional filter and we just moving this filter over this sequence and remember that our idea just we are using input record multiplying it by corresponding weight on convolutional filter Any guesses what filter can detect this specific event? So it's T4 T any guesses so just a hint you see that this kind of negative spark what's going on you see that So it contains negative value here. which filter will produce us maximum value positive value so if are using multiplication any guesses what will the best choice here let's take quick look on first filter 05505 always positive so actually it will work more like average window with just a bit scale so we will take this value this value this value this value and multiply all of this 0.5 five and taking a sum.  
   
 

### 00:44:06

   
**Oleksandr Saienko:** Ja. So the same almost the same as moving average scales by two but it's kind of aggregation filter. Does it make sense to use the this kind of filter? Is there any chance to detect this drop by using this filter? Any guesses? Not really. Yeah, because if we are using positive weights after multiplication we will get negative value and this negative value will reduce total value. Yeah. So that that will be something like in the middle maybe below maybe around zero. next example this 03 minus and so in that case will take three values here and here and this value is negative after multiplication to a negative weight what will will filter after multiplication all of three components will produce us positive values and after some you will get positive value. I mean this specific filter will show us positive value on on other window if we will move this because of this negative filter it will be lower because if value this is ne here if we have all three values are positive and our weight is negative we will be get a lower value because specific point multiplied by negative weight will decrease value.  
   
 

### 00:46:43 {#00:46:43}

   
**Oleksandr Saienko:** Yeah. midle value is negative and first value and value positive in that way we can kind of detect different drops or spikes etc so that's the way how convolution work does it make sense yeah So you see that we have one filter and we have also this one this one also contains negative value. So after multiplication this drop will contribute much more as a positive weight. In general the idea is that by using convolutional filter for time serious data you can detect different kind of features drops or spikes. So if you if all your weights are the same it's kind of averaging what will happen if I will use filter like zero one one zer does it make sense to use this kind of filter In that case you see that the first and the last value will not contribute to final result.  
**Danilo Jose de Castro Junior:** You're smoothing the edges.  
**Oleksandr Saienko:** Yeah. So actually I'm just reducing window size in that way. So if my window size is four and I'm using zero as a first element of my filter and zero as a last. So my final window size is just a two and I'm using average on this two elements. So by changing different kernels for one dimensional filter I can basically replicate pretty much the same aggregation operations.  
   
 

### 00:49:12

   
**Oleksandr Saienko:** Does it make sense? Yeah. So that we already found that this one and D will able to detect this kind of drop. Ok. Clear. So as you can see we have this one as an input and after convolving with this we will get this output. So and then remember we are using as a activation function and will work as a kind of thresold so after if our value is higher than zero and let's assume we have some bias assume that we can detect spike feature because after our convolution also have a here and then we can use this in in next layer as a kind of feature map that's the idea of one dimensional convolution is Please  
**Apresentação de Oleksandr Saienko:** Tur  
**Oleksandr Saienko:** thumbs up if it's much clear now. It's Yeah, great. Great. So yeah, goad.  
**Pedro de Abrantes Fernandes:** Why would we use the B instead of D? I understand it well. Sorry.  
**Oleksandr Saienko:** Sorry. Can you repeat B instead of D?  
**Pedro de Abrantes Fernandes:** Why would we use the B instead of D?  
   
 

### 00:51:23 {#00:51:23}

   
**Pedro de Abrantes Fernandes:** Yeah.  
**Danilo Jose de Castro Junior:** Option B for the conution  
**Pedro de Abrantes Fernandes:** Yeah. Both of them have negative values.  
**Oleksandr Saienko:** just question about what k detect this feature so the idea is both of them able to detect this kind of drop need one or another because we have different size of the kernel Potenti we can use this kernel like independent kernel not not decision which one is better just exercise to check understanding on how convolution is kind of work how we can use convolution to detect ev drop other stuff in time ser data does make sense question yeah great great so that's the it's very good way to analy on this pretty simple examples and then you will get much more intuition as  
**Pedro de Abrantes Fernandes:** Yeah.  
**Oleksandr Saienko:** involut neural network usingarchy of features first convolutional layer is able to extract pretty simple features but then the output of this layer is produc kind of feature map so first layer can detect all of the spikes drops etc but the Second layer can combine those features and detect more sophisticated features. For example, we can detect something like spike spike spike and we can treat it if we have a three spikes that's maybe some signal or if we have spike drop spike drop that probably also meaningful information. So if adding more and more layers we can create much more complex features and for time serious data as well.  
   
 

### 00:54:02

   
**Oleksandr Saienko:** That's an example from our images because we started with images much more easier to visualize and understand how it works. But with time series it's pretty much the same approach. Yeah. For example, we have two spikes two quick drops here. And if we using kernel with only three size of three we are able to detect one spike and here just one spike because we don't have enough kind of window size. willature map detected separate drops and next filter can use it as a features to convolute and create a new feature to detect more complex features and that works for serious as well. So what is the steps for applying convolution? First we need to flatten our input sequence. It's actually already I would say just flat sequence. And then we need to use convolution 1D to apply those filters. Actually filters will be learned from your data to the sequence. Then it's kind of optional but to reduce number of dimensions number of weights we can use max pulling remember that it's a way how reduce the size of our feature map just to kind of populate the most strongest one and then we can flatten number layers we will get number of output feature maps and we will get more let's say more than one dimension actually will be three dimensional vector so we need to flatten all of this feature maps as a one vector that we can den layer with connected layer  
   
 

### 00:56:51 {#00:56:51}

   
**Oleksandr Saienko:** and let's see implementation using sorry how to implement it using cur we can use sequential API here and convolution actually can work with channels as well. images we work with gray scale with one channel but if you are working with color images you will get three channels here the same for one dimension you can get more than one channel but in our case is just one one series sers in our case 260 but we have one channel and that's our shape that we kind of need to create by using CR shape layer. So the output of this layer actually will be not one dimensional it will be two actually even three dimensional tenser because we also have a batch size but we are not specifying batch size here it will be just default value depends on your configuration for training bch size for training. So under the hood it will actually work with three dimensional tensors. need input elements in sequence in window actually in window and number of channels just one and that's the way how to add convolution convolution 1D number of filters remember that number of filters that will used to detect features in your time serious data and those filters will be kind of learned from based on your data and the kernal size.  
   
 

### 00:59:27 {#00:59:27}

   
**Oleksandr Saienko:** So it means that five it means that we will use filter of of five elements. Yeah. And by using this five elements window will slide it around your sequence and on each sliding step it will produce one value. We will move this over all of your sequence and produce just one value. And we have five such filters. So output will be five feature maps. Yeah. So that will be kind of way to detect different features on your input. to learn how to extract features and create five differents and also we have a stries stri remember that hyper parameter stride what does it mean stride equals It means that we are moving around this input sequence each time we are moving on let's say we have our first step here but then it's kind of step we are sliding our input sequence and on each step we are moving by two elements does it make sense and that's our input shape. have n here is size and number of channels let clear it great and this is max pulling again just yeah goad  
**Silvia Claudino Martins Gomes:** What's the padding equal to valid  
**Oleksandr Saienko:** yeah just the way how to so remember that we have input window we have several options same way and as far as I remember there there is another one is that it means that we started with all of the elements in our sequence and we will in all of the elements that we are using for our convolutional  
   
 

### 01:02:48 {#01:02:48}

   
**Oleksandr Saienko:** filter will be from original sequence. Remember that there is another option when we can add kind of additional empty elements just to move our filter out of the original sequence and the main purpose is that we can produce output feature map of the same  
**Silvia Claudino Martins Gomes:** Yeah.  
**Oleksandr Saienko:** size. Yeah. So we are not using this here. We are using only moving only over the elements that is valid let's say that is original data answer your question.  
**Silvia Claudino Martins Gomes:** Ja.  
**Oleksandr Saienko:** Great great and let's go to the next step. Yeah. So that's our convolutional layer and then we can flatten results because remember that after all of this convolutional layers we will have number of feature maps. Each feature map will be one dimensional vector but we will get five such maps. in total that will be two dimensions and also we have a bch size so in general that will be actually three dimensional tensor and to to get all of this feature maps extract all of the features and make it in as a one dimensional vector approes are fler to kind of connect all of feature maps as a one single one and after that we can use dense layer and our activation function is relu here so and the next layer is soft max layer so those two layers it's more like our classifier and input for this classifier is actually features extracted by convolutional layer.  
   
 

### 01:05:20 {#01:05:20}

   
**Oleksandr Saienko:** So here is the difference in our previous example with a big query we manually created those kind of statistics. actually feature extraction approach we are creating mean max etc etc but here this convolutional layer will be used to learn how to extract features from time serious data and then fully connected layer will be used to classify final result does it make So it's pretty much similar analogy with convolutional network for images but now we are working with sequences of course it's bit so intuitive because it's bit tricky to imagine but that's the approach and now let's start to to test this approach So there is a lab using there is several parts it it's pretty much the same that we started with images. So our first approach will be to use just a linear model. something that we learned here. So just linear model without nonlinear function soft max as a final layer just to detect particular classes to use it with cross categorical crosspills. And let's take a look what will be the result. And to make it more kind of advanced as a next step we can add additional layers with activation function. So in that in that step that will become deep neural network.  
   
 

### 01:07:35 {#01:07:35}

   
**Oleksandr Saienko:** So first version was linear then deep neural network and then as a kind of extension we can add this convolutional layer 1D convolutional layer to extract features for classifier. basically the same from the previous lab. So let's jump on this lab. I will open the so sorry. Now you need to open time series predictions folder time series predictions and then solutions labs and solutions and the last laping So in this lab you see that we will try to check how different architecture of neural network is work but we started with linear then deep neural network and then convolutional neural network with one dimensional convolution. So let's play with first three options and then next part of this session will go through the different other architecture but for now let's spend 30 minutes on those three options. So you see that we have big query client here instantiating client and we are using the same table but instead of using the spread defined features sorry instead of using the features that we created by using different aggregation techniques now we are using column close values prior to 160 actually it's row data. It's just a sequence of floating point numbers directly from input data and direction which is our target.  
   
 

### 01:10:25 {#01:10:25}

   
**Oleksandr Saienko:** There is a several steps to prepare the data set. Yeah. So the key ide is just we instead of down, stay and up we kind of using encoding down will be a zero stay will be one and up will be two also we are converting data time format so just more like a data preparation steps. So now we have a symbol which corresponding to a company we have a date we have a direction up down or it's our target we have all of this row values and we have this direction numeric which is basically this mapping by using python lambda we just and this dictionary we just mapping target in a kind numeric form and several additional preprocessing steps now we want to extract all of the values from this array and normalize those values. So we have the it's kind of standardization remember that normalization can be min max normalization can be z normalization so that's standardization and we want to normalize our value as a mean and standard deviation so that will be much Ural networks so scale feature basically a standardization around mean value with proper standard deviation so in that way we will get this kind of data set which contains all of this features as normalized values by using not mean marks but standardization and basically your target it's a numerical target so you can explore the different plots related to this stuff we will talk about this bit later of course we need to create a train evaluation test split datet in that case you see that we are using time aware split for validation test and training okay and  
   
 

### 01:13:27

   
**Oleksandr Saienko:** yeah so that's the query to create this split and that's the idea the way how to create proper CSV files just to unload it just to write it as a CSV files to a folder so we can double check what we have this output data and then we simply can all it using pandas csv train and validation add label convert to categorical if values so our stuff kind of utils utility method and we also have utility method to print different charts curves like to understand our training laws, validation laws and that's basically a result. Yeah. So number of epox currently is bit low to speed up the process. So you can experiment and change number of Epox just to play with this. basel accuracy low just trying to use the most kind of majority class as a always predict this majority class and in that case our accuracy will be like 29% which is pretty low so this kind of our baseline model And in our next steps, we are trying to improve this model by using different techniques like linear model then deep neural network then convolutional deep neural network network and then in the next section we will try to explore another network architecture specifically designed to work with time serious data. Sounds good.  
   
 

### 01:15:51 {#01:15:51}

   
**Oleksandr Saienko:** Any questions? So then let me put 30 minutes timer. So your goal is to implement those three different networks. Of course you can take a quick look on solution notebook and in any case I would recommend you to implement all of this layers etc. and then check results. So you should execute all of the stuff until this recurrent neural network. So that will be your stop point and then we will continue with recurrent neural network. Ja. So I will set 30 minutes timer. Any questions? Ja. All good. Okay. So, happy coding. You can ask your questions if you have anything to clarify. Ja.  
**Apresentação de Oleksandr Saienko:** Ora Tut  
**Oleksandr Saienko:** Great. Any questions? Please thumbs up if you already finalized those three different approach with for time series sequence prediction. Ok great. Sorry any questions?  
   
 

### 01:47:33 {#01:47:33}

   
**Oleksandr Saienko:** Maybe you need more time or any issues with this. Ok. What is the best model for now? So now in our notebook we have linear model, deep neural network and convolutional neural network. So let's just a quick unfortunately that will be great to build such model and then we can predict stock prices.  
**Concepcion Diaz:** Olavat. Ola.  
**Oleksandr Saienko:** But that's of course it's a example. So let's start with a quick recup and then we will continue with the next section recurrent neural networks.  
**Apresentação de Oleksandr Saienko:** Tur  
**Oleksandr Saienko:** Y so here is our data preparation Basel as basy bad and by using even simple linear model in my case I see like 32% which is slightly better at least slightly basel model which predict in majority class always but yeah that's also kind of result even linear model can add contribute a bit yeah and it's just a five epox what about deep neural network now we can you can see we have more accuracy in my case 34% yeah 33 let's say 34% and it's just five epo just to make it fast yeah so deep nor network shows that it's a bit better than linear one but all and convolutional neural network so that's  
   
 

### 01:50:25 {#01:50:25}

   
**Apresentação de Oleksandr Saienko:** Ora  
**Oleksandr Saienko:** exact approach that we just discussed so here is again the main benefit of convolutional neural network convolutional neural network able to learn your feature how to extract your feature not only you can kind here using convolutional layers our network actually able to learn those features extract and reuse over your time sequence reuse even on new data and you in caseirds overfitting. I see the best results is 30% but then validation accuracy start decreasing. So that probably need to restart. In general it's 32%. So in any case that's slightly better. We have 33%. Yeah, probably that that's not a good run. Maybe I can rerun it again, but it should show a bit better accuracy. That's weird. Let's try it again. Interesting. So I see 39% accuracy but then it start decreasing something happened. Okay. Any questions on this? You see the Yeah.  
**Danilo Jose de Castro Junior:** Can I get Can I get reach with one of those?  
   
 

### 01:52:50 {#01:52:50}

   
**Oleksandr Saienko:** Sorry. Can you repeat?  
**Danilo Jose de Castro Junior:** Can I get reach with one of those market prediction? Stop prediction if I could.  
**Concepcion Diaz:** Dan  
**Danilo Jose de Castro Junior:** Everyone on the on the field was try.  
**Oleksandr Saienko:** I I hope so. Actually we will have a two weeks of Capstone project and you have great opportunity to build your own architecture that will beat all of the existing architectures.  
**Danilo Jose de Castro Junior:** Yeah, let's try Exactly.  
**Oleksandr Saienko:** We can work on this definitely. But as you can see even with such kind of easy task there is a different variety of different ways how to solve it. kind of we are doing this to understand internals and works under the hood because then we will start with more complex architectures and and this kind of intuition really kind of key to understand all the next stuff. Yeah. Ok great. So let's then jump on a new topic which is recurrent neural networks. It's a bit kind of not all of this parts is very intuitive. Yeah, it's we will try to explore on a very very high level because they are not really popular nowads because nowadays transformer architecture is kind of dominant but to understand the basics and to kind of prepare ourself to transformer architecture kind of old school methods as well.  
   
 

### 01:55:08 {#01:55:08}

   
**Oleksandr Saienko:** Architectures as well. Ok, let's jump on the next presentation. My tab recurrent neural networks. Please sorry thumbs up if you already familiar with this term recurrental network or already work no lstms or grus oh two persons wow are you using it work or more like self for fun.  
**Anderson Valerio da Silva:** I use it for fun.  
**Oleksandr Saienko:** Oh, cool.  
**Danilo Jose de Castro Junior:** trying to get rich.  
**Oleksandr Saienko:** Yeah, cool.  
**Anderson Valerio da Silva:** May  
**Oleksandr Saienko:** Great. So let's then start with recurrent neural networks. Ok. So we already learn that convolutional neural network uses this convolutional layers basically to learn how to create features and they are basically doing a lot of work for us. But here is another key idea. we will feed kind of your sequence just element by element to neural network and each new element will be used together with kind network using kind of prev information so in that case differ that instead of using sequence as input window for exle use element by element and network use historical records. So it's kind this the first idea because to use your sequence you need to use window.  
   
 

### 01:58:28 {#01:58:28}

   
**Oleksandr Saienko:** window means fixed size. Ja. And RN can handle variable lens sequence. It means that feeding element by element and this network allow you toit any kind of number of elements and all of elements will affect this internal kind of more compact hidden state. I know that sounds abstracted but let's explain by using the simple example. So of course our goal is to instead of using the main knowledge for feature engineering using a machine learning. Yeah. And that's another way how to create those features learn those features by usingural network. So that's the way how RNN can scan basically input. So instead of provide full sequence it will use like element by element kind of scan your input sequence and then each time provide you result and learn this internal kind of compact representation by using internal state. Let's dive into this stuff. So key ideas compact hidden state. This network is stateful I would say. And this internal state repres the past all of elements that was submitted and so the input of this RNN is used together with the so just let's try to frame it.  
   
 

### 02:00:57 {#02:00:57}

   
**Oleksandr Saienko:** network use original input hiden state to produce your prediction that's the idea so that's the two key ideas learn this hidden state and then use this hidden state together with your new input to provide you prediction Let's try to imagine that you have one single element but this element used over time. Here is our initial starting point we are using the first element of the sequence as a input for this element and we are expecting some output. So here there is a label for this specific. So it's input of your sequence and we are trying to predict next element. And in that way we can learn the first initial hidden state and then we will take next element and with the next element we will use hidden state as also as input to your network And next we can update internal state with a new data and now we have hidden state H2 and we have a new element which again now can be used with this hidden state to predict next element again does it make very abstract kind of picture. Any questions on this? So the key idea we are using sequence like element by element and on each iteration we are kind of learning this hidden state using historical data from prev you can represent this network this picture we have input output and hidden state and actually because kind of loop the exact idea that we are using output of the cell as a input for the next iteration for the next element.  
   
 

### 02:04:02 {#02:04:02}

   
**Oleksandr Saienko:** However, it's not really intuitive. Yeah. So you can unroll it or unrolled view more clear to understand. Yeah. So we have original like let's say start state and then each time when we are feeding new element we are updating this hidden state and the output we are learning how to predict the next element. Ja again it's not separate cells it's the same cell and the weights learned weights will be the same for each iteration just updating is it clear so it's a single cell with single set of weights un can use un view simplify analysis how it works and that's basically the idea of recurrent neural network we have this kind of feedback loop not really a feedback loop but just a hidden state. any questions because really important this concept so actually in that way by using this recurrent connection and some kind of tricks around optimization techniques we able to significantly improve network sequence data but actually there is a bunch of problems with this pretty simple approach I would say this vanilla RNN approach it's vanishing gradient and exploding gradient problem is that let Imagine hidden state which is basically some kind of additional weight based on on your output and this specific weight let's say weight let's say x2 it uses again and again with output of your cell and if your cell let's just imagine situation that for some reason you decided to use rel and output of such cell will be on the first cell will be one  
   
 

### 02:07:24

   
**Oleksandr Saienko:** then you multiply it by two it will be two then you multip this output by that will be and again so that will kind of explode and that's it's over simplified of course explanation let's make it but that's what you will get in this gradient value exp of kind of loop that we have recurrent loop but there is another totally opposite problem if your weight is probably too low then on each step because the key and kind of equivalent of using deep neural network of 20 layers even if we are using the same cell because we are using the same weights 20 times to keep this hidden state to propagate this kind of network it means if gradient will be very low it will become lower lower and lower and then almost become kind of zero and that's another part it's a gradient vanishing problem so your gradient will become so low so you actually pretty common problem in deep neural network we have this chain rule remember yeah and it's quite hard to keep gradient if your number of layer is too high does it make sense is it yeah so just to recap vanilla recurrent neural network is actually pretty hard to make it work as expected because you will get such kind of issues. That's why they are not used in this initial form kind of simplified form the more advanced versions of recurrent neural networks used like LSTM or GRU.  
   
 

### 02:10:23 {#02:10:23}

   
**Oleksandr Saienko:** So how to deal with this longer sequences? So because if you just have let's say sequence of few elements that that probably might work but if you your sequence is quite long then as I said before it will be kind of equivalent of very deep network number of layers and your gradient will disappear or opposite that will explode. That's the problem of such kind of approach. So that was actually quite popular from now approach called LSTM long shortterm memory. I I guess everybody heard at least this abbreviation. Yeah. And GRU GRU it's like another implementation of recurrent neural network. It's it's even bit more simpler I would say but that was more popular approach. Ok let's try to on a very very high level just explore what the LSTM is. So we have problem with RRM recurrental network long term dependencies become quite unstable so your network is exploding or your gradient vanishing. So that's quite hard to manage from with this vanilla RN. Ok so I will keep a bit of the slide let's rec the key elements of this LSTM network remember sigmoid activation what the key kind of properties we have input range that might be any kind to any kind of value in this range but zer and one kind of limits and important for our next architecture for lstm another activation is hyperbolic  
   
 

### 02:13:06 {#02:13:06}

   
**Oleksandr Saienko:** tangent tan h activation function which is basically looks a bit similar but the difference is that maximum value is one but minimum value is minus one so for any input value you will get something in min to and property almost linear range in the middle of this function from 05 to min 05 to 05 that's just a recap because we need a clear understanding on this two functions activation functions Ok and that's our LSTM cell looks good. So that's one cell and that's a network. So we have currently you see three cells LSTM network. Sorry and let's explore the internals of single cell. elements here. So in LSTM cell actually you can find three different blocks in that the name of forget gate that's the green one forget gate then we have input gate blue one and output gate red one so there is a three sections urent neural network memories kind of long term and short term so we have cell state kind of long term memory lstm long shortterm memory So we have state from previous kind of cell long memory. And we have hidden state which is our short memory.  
   
 

### 02:15:50

   
**Oleksandr Saienko:** So we have two kind of separate inputs. One for long, another for short. Same with outputs. We have output related to state and we have output for hidden state but now for t+ 1\. So this one is t- 1 this one is t+ 1\. And that's our input data. It's our our time stamp t and that's our prediction. That's output. So let's explore all of sections on a very high level at least just can how this architecture is much more complicated compar prev architecture explored what about the first section forg gate in more kind of advanced way I just draw here so we have two inputs  
**Apresentação de Oleksandr Saienko:** Er  
**Oleksandr Saienko:** we have hidden state input from previous cell with weight and of course it's just this but we have always weight bias input data and for hidden state there is anotheright and we are using and then we are using our sigmoid function you see that we have sigmoid here and that's sigmoid function And let's explore the the key idea of using sigmoun here. So after we this using fored sum for our hidden state and input data we have some output value here.  
   
 

### 02:18:14 {#02:18:14}

   
**Oleksandr Saienko:** It can be any kind of range. Yeah. output value to low to small output of our sigmoid function will be kind of near zer and then we are using output sigmoid function to use multiply output long term memory input longm memory input and are using multiplication to kind of change the percent to remember for long term memory and that's because it named forget gate if output of our sigmoid function is too low lut from our longm memory will be kind of forget the output of long term memory as opposite scenario if output of this function will be quite high then after sigmoid function we geter like 99 for example after multiplication we will get almost the same value as a previous value. In that way this first section actually a gate to decide how to propagate the longterm memory to to the next cells and those ways will be learned during model training process. Is it clear? Any questions on this? just the section. So the next section is input gate. It's bit more complicated but let's try to analy it step by step. So again we have our hidden state input from prevell and we have our input data.  
   
 

### 02:20:52 {#02:20:52}

   
**Oleksandr Saienko:** Now we have two summary blocks two sum blocks. And of course we have differents here and we have this pretty much the same sigmoid transformation function here. So again if value too low of this function function will be near zero. If output will be very high then it will be near one. And the key point is that another part of this gate input gate is this one is actually hyperbolic tangent. And that's where we are kind of adding more new information to our long term memory. So by using those weights from hiddens multiplied for hidden state and for input data after this sum we will get some value that we will map in this by using hyperbolic tange between min one and but then it will be also multiplied by value from this sigid change the do we need to remember this output or not do we need to add more to long memory or not and the second part is actually value itself and after add state from longterm memory and that's our updated longterm memory. Does it make sense? Any questions on this? I know it's a bit complicated to digest all this but let's try to understand at least some key ideas of this approach and that's just second gate and we have a short part of this network so again to recap input gate is way how to add new information to a longterm memory and we have part which is  
   
 

### 02:23:57 {#02:23:57}

   
**Oleksandr Saienko:** impacted the the percent of how much information let's say we will add to a longterm memory and another part is exact value that we want add you that's why have two different activation function here sig from 0 to 9 that's kind of percent to remember and hyperbolic tangent is from min one to one in this range that's value itself added to a Any questions so far? Looks over complicated. Ok. And that's a final part because on this first part and second part even have any output yet. currently working with long memory and the final part our output gate so that's output gate and it works in way that we are using this state longterm memory as a input to our another kind of hyperbolic tangent hyperbolic tangent activation function again will map output of this long term memory to arrange from min one to one here we are using another multiplication block And also we are using hidden state with together with input data as a sum waged sum to estimate theent on kind of the percent of how much this output of of this memory state we need to pass into the output and that will be also our hidden stand state new hidden state as well to our next cell that's output gate so quicker cup because in all of this three blocks three gates the key point for understanding are sigid function the percent of the output to multiply by specific number from output of this function and tang  
   
 

### 02:27:22 {#02:27:22}

   
**Apresentação de Oleksandr Saienko:** Ora  
**Oleksandr Saienko:** sorry hyperbolic tangent used to as a activation function to value itself because it's in range from minus one to one so the key idea of this LSTM cell is able to work with long memory which is pretty hard in vanill neural network adjust the impact and to our kind of long term memory for different parts of the network. Is it clear? Any questions? So I hope that's useful. The good kind of here is actually this kind of LSTM networks nowads not so popular. So I hope that should be enough information just to just to understand what LSTM is. So we have this three sections three input three gates and here is more kind of mass. So here where term concatenate it's more like to work with vectors as input as output but key is the same we have forget gate update gate and output gate and that's the mass that ok we have a sigma it's our sigmoid function and that's so we have x it's actually in another form it just flipped from love to write but I I guess I I don't need to go into details.  
   
 

### 02:29:54 {#02:29:54}

   
**Oleksandr Saienko:** We just need very very high level understanding or what LSTM is because we will use this in our next lab. Ok, let's clear this stuff. So by using LSTM our cell now has been given this control ability. So by learning process cell can decide what to forget from the cell state what new data to store into cell state and what data from this kind of cell state need to expose to the hidden state. kind of er on steroids. Any questions? There is another kind of approach to to use recurrent neural network named gated recurrent unit gru. It's bit more simpler because now we have two different gates but the idea is pretty much the same. It's just a bit different architecture. There is also sigmoid function to kind of use this way to change how to amplify like decrease on increase the output value kind of scale it depend on how much information do we need and also hyperbolic tangent as well so it's just a bit different architecture and there is a comparison in LSM GR so I will not go into GRU I hope nowadays we will more we will will be more focused on transformer architecture because nowads transformer is kind of solving most of problems that we have in recurrent neural networks but it's actually good to all of this concepts.  
   
 

### 02:32:26 {#02:32:26}

   
**Oleksandr Saienko:** Yeah. And of course that's the final state that we can use and we even can use again this dance neural network as the next layer and then we can basically take a look on what it looks in tensor flow. So you see that pretty much simple kind of sorry actually abstracting a lot of stuff that is pretty complicated under the hood for us all we need is just to use LSM as a layer name and under the hood that will create all of this over complicated internals and we just need to specify activation function that will be output by this function and return sequence. So in that way you can get last output of the LSTM or you can get the whole sequence and if we want to use kind of whole sequence  
**Apresentação de Oleksandr Saienko:** O que é  
**Oleksandr Saienko:** sometimes kind of useful to use in next layers but in that case it's too much drawing in this we don't Lstm ok and then we can use pass the final step to our traditional kind of dense layer with number of layers as a output and soft marks activation function. So LSTM it's kind of another approach how to work with sequence data and that approach that was kind of quite popular and let's jump back to our lab.  
   
 

### 02:34:32 {#02:34:32}

   
**Oleksandr Saienko:** Now let's explore what it looks to work with LSTM and so let's go to our lab. Ok and now we have section recurrent neural networks and I would suggest you  
**Apresentação de Oleksandr Saienko:** Tur  
**Oleksandr Saienko:** to go to this section just to understand how to build LSTM based network. So we have first approach using only LSTM. Ja then we can create a multiayered recurrent neural network. for the difference is that you see that now we need to get full sequence and basically in that by the way this specific example uses GRU it's be more like lightweight version with different approach and once again by specifying this attribute you can get all ofs from all of intermediate steps and basically use it for the next layer. So in that way we can use multi layered current neural network and then as a final layer we can use just dense layer with soft max activation function and explore the results for this approach. Moreover, we can combine convolutional neural network and recurrent neural network. So we can reuse convolutional 2D layers here. But now we have 20 filters and kernal sizes four. Use max pulling layer and then work with LSTM.  
   
 

### 02:36:44 {#02:36:44}

   
**Oleksandr Saienko:** So add LSTM as a next layer. In that case LSTM will work with features instead of row sequence. Yeah. And after LSTM we can add dense layer to get the final classes. This approach also let's check the final results with this approach. Ja. Ok. And there is another kind of hybrid model in that way we can kind of change order. So you see that now we are using LSTM layer first. So first we are using lstm but with attribute return sequence true so it means that we will get all of this intermediate kind of steps values and then use those layers our convolutional layer to extract features flatten all of this stuff and create our classification model and explore this results as So let's spend probably 40 minutes maybe with some break on this. Any questions so far? Any ideas how to make it even more complex? Oke so  
**Danilo Jose de Castro Junior:** ites up with the have any question don't Think about getting more complex than  
**Oleksandr Saienko:** you can propose any kind of alternative more advanced approach happy to discuss. Great.  
   
 

### 02:38:59 {#02:38:59}

   
**Oleksandr Saienko:** So I will set timer to 40 minutes and then we will review this lab as well. Great.  
**Apresentação de Oleksandr Saienko:** Ora O sea, Ora Tur Er Oké,  
**Oleksandr Saienko:** Great. Let's continue. Any questions? Please thumbs up if you already finalized the last lab. All good. So you see that there is a variety of different options on how to work with sequential data. Sorry let quick rec the last lab and then we will jump a new exciting topic related to text models which is kind of I would say hype around text models nowadays So in this second part of this lap there is a kind of small section related to different options. So we have recurrent neural network kind of based on LS LSTM that we already learned. We see that the accuracy actually on validation is better than with all our previous results. Now around on a test data set and the learning curve also looks much stable multilayer.  
   
 

### 03:21:39 {#03:21:39}

   
**Oleksandr Saienko:** So that should be slightly better but it seems that it's almost even worst. But I guess that's because we don't have enough epox. It's still trying to reduce loss here. It's almost flat. Then there is a experiment related to combination of convolutional neural network and recurrent neural network. So now we have validation accuracy 38% and on our validation I see that 36% so we have more better and better results each time not enough better so this one is bit worse than prev more demo for different options. Yep. Any questions? Anything that anys? Then let's jump to next topic. So now let's start with text models. Ja. Ok so previously we work mostly with numerical data even images is just a two dimensional kind of vector of numbers of real numbers of course we can apply some kind of normalation techniques any case very easy to work with numbers sequences with example numerical sequence how to deal with text that's pretty interesting question so first of all what is the use casesy obv there is varety of different use cases nowads one of the most kind of earlier use case sp detection So how to classify email is it spam or not spam?  
   
 

### 03:24:36 {#03:24:36}

   
**Oleksandr Saienko:** Another one is kind of model that can use reviews from the customers and just to estimate level of satisfaction. kind of NPS for example or something different another one is classify different documents is it relevant to specific topic or project or not and of course estimate is this play was written by Shakespeare or not exle varety and of alls chats all of the stuff and now let's just try to analyze we already talk that language is also a sequence but now each element of the sequence is just a token. sequence and how to work with such input data and on high level we need to transform this input sequence into a sequence of numerical vectors. numerical vectors edings andita a bit about embedings so i canind you can just show the slide that's actually pretty wide topic and pretty important topic and we will talk about embeddings in more details tomorrow but Just to remind you the idea arounds. So it's a way how to transform your input data. Let's assume that you have spars vector kind of maybe one hot encoded vector from feature cross or something. And we need to create a vector which is dense vector but much smaller size than you input sparse vector and that's embeding clear that is something that we already have in a curse we see that in this specific example we have input vector of 168 size and output just two dimension under the hood it uses also kind of connected layer and those  
   
 

### 03:27:57 {#03:27:57}

   
**Oleksandr Saienko:** numbers basically vector that will be learned during your model training. Let's jump back to our presentation. Yeah. So just let's go step by step. So your input sorry your input sentence first needs to be tokenized into a separate words. need convert each word to embeding by using embeding transformation currently think about this more like simplified way in details how this works and then this tenser dimensional kind of eaching size n and will get for each token we will have separate embeding and something that we can use as an input to our test classification model in this specific scenario see that want to predict publisher is it New York New York Times Tag Crunch or GitHub. Ok so how to convert sentences into numerical representation. So first we need to split each sentence into a tokens. and create kind of mapping from token to integer so we need to create kind of vocabulary of all possible words and the position of specific token in this vocabulary that will be kind of our integer that's our first step then we we need to encode each sentence as a sequence of integers. So we can use this token to integer vocabulary as a lookup table just to get by using token using specific ind that case we can use can transform our input sentence into a sequence of integer numbers make sense And as a next step we need to kind of pad each sequence into a constant length.  
   
 

### 03:31:15 {#03:31:15}

   
**Oleksandr Saienko:** That's also kind of tricky question because you can say that okay we already learned a recurrent neural network actually we don't need to keep constant lens. Yeah, but for this specific scenario, we are assuming that we will use full sentence as an input and we need to keep input as a kind of constant lens. And the final step the most interesting one so we need to convert this integer each integer into a numeric vector and this numeric vector actually eding any question so So with there is a class named text vectorization that you can use to prepare your datet by using preprocessing kind of layer and method called adapt. So you can pass your input set of records input records. Yeah. And in this input vectorization sorry vectorization you need to specify output sequence Lance and max number of tokens. So if it will trate this by maximum number of tokens if it's less then max number of tokens then that will be kind of pad additional tokens to make it and this our corpus so we have token specific token and we have corresponding integer So we using this text vectorization as a layer seeessing layer but before use this as a layer in network you need to inv this adapt method that will basically create all the stuff under the hood prepare let your data so your preprocessing layer the output of this layer will be something like this so let's say we have this input sentence and each word will be mapped to an integer  
   
 

### 03:34:23 {#03:34:23}

   
**Oleksandr Saienko:** and then you will get the one dimensional vector of those integers. And that's the next step. So you see that if you set mark sequence lens 15 for example so this text vectorizer will each sequence to a constant lens. In our case it will just additional kind of empty tokens to make it constant size of 15\. Ok. And in that way next step is to convert each of this index integer number into a vector something that we can use by using this embeding so to useing you need to specify your vocabulary size. number all tokens vocabary then output dimension so basically size of this one dimensional and your input sequence lens that's already prepared in our 15 tokens and we can proceed with the next step that we already know because okay clear our next step there is a tricky part here because if we have output set of tokens it means that we will have number of this vectors. If we not talking about size that will be kind of embeding dimension like let's say 128 by number of tokens let's say 15 ja and can use techniques to simplify approach instead of using kind of or something we can simply calculate average vector.  
   
 

### 03:37:45 {#03:37:45}

   
**Oleksandr Saienko:** So this reduce mean means that we just for each vector for each corresponding value we just calculating mean value and that will be our output vector. So we're averaging all of the vectors into a single vector. our later willck why this is of course in that way we are losing some information we are losing order yeah of the tokens but that should be enough to build a model let's see and of course next the last layer that already learn that to create a classification model. We can use dense layer with soft max activation function. It's actually final one. And use crossentropy loss to train classification model and you will get n classes with outputs with probabilities per each class. Yep. Any questions so far? Ok so as always so we can use sequential API for this and here our pretty much the same compile method crossentropy categorical crossentropy and accuracy to check validation score and that's the And the fun fact is that CNN even can work for test classification. And that's something that we will take a closer look in a lab. So let's say we can convolve two vectors and that and use this as a feature for our RN recurrent neural network.  
   
 

### 03:40:12 {#03:40:12}

   
**Oleksandr Saienko:** So the key idea that we can use input tokens with eding and because sequence now forurrent neural network we are using not a single kind of values from our but each element of the sequence is just a separate embeding vector in that way we can keep state as network and outputural network by using soft max we can actually get the probabilities per each class. So that's the way how to capture this dependencies between tokens. It's more like also old school approach but I would say it's a lot of stuff that is works pretty similar in novel architecture as well. So that's pretty good to start with. Ok. So let's take a quick look on RNNwork with car API. So we using sequential API there is our input shape and now as you can see we can use a string data type and use this preprocessing layer which is basically vectorization layer and this layer will produce us sequence of integers and next layer is eding and this layer will produce us sequence of embeddings output shap and then we can use for example gru which is recurrent neural network and after that output of this gru can be used as a input for our dense layer with soft max activation function and that's our pretty kind of will recoule of stuff tomorrow because tomorrow will more focused on text models including new architectures.  
   
 

### 03:42:52 {#03:42:52}

   
**Apresentação de Oleksandr Saienko:** Tur  
**Oleksandr Saienko:** So let's go to so now you need to use text models folder and car for text classification lab. Let's jump on this lab. Any questions so far? ideas all good. Great. Then we have a new labers for text classification. Just a quick introduction to the slab. So now we will use different architectures for text classification. We will have we will work with datet that currently located inqu it's a hacker news data set. In the BQU there is a kind of BQ public data data set that you can use for different experiments and we will just take just 10 records to explore the content. So as you can see we have a URL and title of specific kind of news article score but our goal is to create a model to predict source of specific article let's say we have there is a b query statement just to source from URL by using this regular expression here. So as you can see we have more than 900 190 articles from GitHub then we have medium YouTube etc etc etc but we want to take only part of this information and there is a head yeah So let's probably I will very kind of on a very high level explain the all of the steps.  
   
 

### 03:45:41 {#03:45:41}

   
**Oleksandr Saienko:** So there is a import of all our Kasus libraries. So we will load this data set and you see we have kind of mapping between different sources. So it sorry it's a source and title. Yeah. And there is a record ID. And here we just want to map those input to a classes. Why? Because we want to use one hot coding in that way we created one hot coding vectors. Then we need to split train and test data set. That's the way how we are converting it to a tensor and that's our text vectorization layer. So max input lens is 26 tokens and max number of tokens is 20k. basically to build our vocabulary. Ok. So okay that's the way our input sentence is converted to vector of integers. So we have this input vector of integers and there is a vocabulary that created under the hood by using this textization method. So this vocabulary is 20k because we have limited the number of tokens in vocabulary. Now we can build deep neural network that will be the our first approach.  
   
 

### 03:48:02 {#03:48:02}

   
**Oleksandr Saienko:** So that's our input layer. We have the pray processing layer to create this to convert basically input tokens into integers. And then we can use edings embedding layer and that's exact step where we are using we basically averaging all of the vectors output vectors and soft max with a dense layer to classify our the input records. Yeah. And as you can see in my case there is actually not bad results. You see that we have this embeding and actually it contains quite a lot of parameters. So this layer parameters for this embeding slayer will be learned during model training. Ok. So let's start with this lab at least with the first section before building RNN model and we will continue tomorrow. Any questions so far? Any thoughts? Maybe you already have ideas for the capstone project.  
**Concepcion Diaz:** I think the brain today already collapse.  
**Oleksandr Saienko:** to be honest m yeah so this kind of lstm related probably the most complicated part in today's lecture. But yeah, good news that's nowadays it's not so popular. So we will learn something much more complicated tomorrow. Great. So that's all from my s for today. If you have any questions, I will stay call next 10 minutes and you can start and will continue tomorrow.  
**Concepcion Diaz:** Perfect. Thank you very much. See all of you tomorrow.  
**Pedro de Abrantes Fernandes:** Thank you so much.  
**Oleksandr Saienko:** Have a good day. Bye bye.  
   
 

### A transcrição foi encerrada após 03:55:55

*Esta transcrição editável foi gerada por computador e pode conter erros. As pessoas também podem alterar o texto depois que ele for criado.*