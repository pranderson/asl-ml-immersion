# 📝 Anotações

13 de nov. de 2025

## Sul America: Google Cloud Advanced Solutions Lab for AI/ML

Convidados [Concepcion Diaz](mailto:condiaz@google.com) [Oleksandr Saienko](mailto:osaienko@google.com) [ASL Operations](mailto:asl-operations@google.com) [Danilo Jose de Castro Junior](mailto:danilo.junior@sulamerica.com.br) [Fabio Andreotti](mailto:fandreotti@google.com) [alexandre.neto@sulamerica.com.br](mailto:alexandre.neto@sulamerica.com.br) [allan.barbosa@sulamerica.com.br](mailto:allan.barbosa@sulamerica.com.br) [anderson.valerio@sulamerica.com.br](mailto:anderson.valerio@sulamerica.com.br) [felipe.barbosa@sulamerica.com.br](mailto:felipe.barbosa@sulamerica.com.br) [Hercules Guidone Junior](mailto:hercules.guidone@sulamerica.com.br) [luan.jesus@sulamerica.com.br](mailto:luan.jesus@sulamerica.com.br) [Matheus Azevedo Barbosa](mailto:matheus.barbosa@sulamerica.com.br) [rodrigo.perlin@sulamerica.com.br](mailto:rodrigo.perlin@sulamerica.com.br) [silvia.gomes@sulamerica.com.br](mailto:silvia.gomes@sulamerica.com.br) [pedro.abrantes@sulamerica.com.br](mailto:pedro.abrantes@sulamerica.com.br) [Sulamerica | ASL | \[v AMER - 25 - 003\]](mailto:vamer.25.003@asl.apps-eval.com) [herbert.murano@sulamerica.com.br](mailto:herbert.murano@sulamerica.com.br) ~~[Wanja Hvorov](mailto:wanjah@google.com)~~ ~~[Daniela Kwaks](mailto:dkwaks@google.com)~~ ~~[Miriam Ramos](mailto:miriamramos@google.com)~~

Anexos [Sul America: Google Cloud Advanced Solutions Lab for AI/ML](https://www.google.com/calendar/event?eid=MGN1cDQ4Y201bHU2dG1pdGdobnUxNDVncThfMjAyNTExMTNUMTIwMDAwWiBrbWFuZnJlZG9uaWFAZ29vZ2xlLmNvbQ) 

Registros da reunião [Transcrição](?tab=t.hvmdbqwjddmf) 

### Resumo

Concepcion Diaz introduziu o laboratório de ML, detalhando a arquitetura para treinamento e implantação em escala usando Vertex AI, BigQuery e GCS, e demonstrou a preparação de dados, *feature engineering* e refatoração do código de treinamento em um pacote Python. Em seguida, Concepcion Diaz apresentou duas formas de submeter trabalhos de treinamento: usando uma imagem pré-construída com um pacote de distribuição de origem (onde o trabalho de Anderson Valerio da Silva levou 22 minutos) e usando um contêiner personalizado.  
Posteriormente, Oleksandr Saienko assumiu a discussão sobre modelos de imagem, abordando o cenário de classificação de dígitos com o conjunto de dados MNIST, as funções de ativação Softmax e a função de perda de Entropia Cruzada, e orientou os participantes, incluindo Anderson Valerio da Silva, na implementação de um modelo linear simples, que alcançou 90% de precisão. Em seguida, Oleksandr Saienko explorou a necessidade de Redes Neurais Profundas (DNNs), o problema de *overfitting* e a técnica de regularização *Dropout*, antes de introduzir as Redes Neurais Convolucionais (CNNs) e a operação de convolução, em resposta a perguntas de participantes como Danilo Castro e Matheus Barbosa.  
Oleksandr Saienko concluiu a sessão discutindo os tipos de modelos de imagem com os quais Silvia Claudino Martins Gomes e Herbert Muraro trabalham, mencionando a possibilidade de incluir mais informações sobre modelos de detecção de objetos, como o VLM.

### Detalhes

*Tamanho das anotações: Padrão*

* **Introdução ao Laboratório e Arquitetura de ML** Concepcion Diaz iniciou o laboratório, destacando sua importância para recapitular conceitos como a API Funcional para modelos complexos, *feature engineering* com camadas de pré-processamento Keras, e a utilização da API \`dataset\` para pipelines de dados eficientes. O laboratório envolverá dados brutos armazenados no BigQuery, acessados programaticamente para treinamento, validação e teste, e a ingestão dessas informações via API \`dataset\` ([00:00:00](#00:00:00)). O treinamento será realizado em escala usando o Vertex AI Training Service, e a previsão usará o Vertex AI Prediction Service, simulando um sistema de produção ([00:03:44](#00:03:44)).

* **Treinamento e Implantação com Vertex AI** Concepcion Diaz explicou que, ao usar o Vertex AI Training Service, o código de treinamento deve ser empacotado em um contêiner, utilizando contêineres pré-construídos com um pacote de distribuição de origem em Google Cloud Storage (GCS), ou contêineres customizados colocados no Artifact Registry. Em ambos os casos, o modelo treinado é salvo no GCS. O Vertex AI Prediction Service acessará o modelo salvo no GCS para implantar um *endpoint* de previsão, geralmente usando um contêiner pré-construído ([00:03:44](#00:03:44)). Este laboratório, denominado "Training at Scale" (Treinamento em Escala), está localizado na pasta \`building production ML systems/solutions\` no ambiente Workbench ([00:06:04](#00:06:04)).

* **Interação Programática com BigQuery** Concepcion Diaz demonstrou a interação programática com o BigQuery usando o cliente BigQuery para criar um conjunto de dados chamado \`taxifare\`. Em seguida, eles criaram duas tabelas sob este conjunto de dados: \`feature\_engineering\_training\_data\` e \`feature\_engineering\_valid\_data\`, retirando subconjuntos de uma tabela original muito grande (70 milhões de linhas) ([00:34:10](#00:34:10)). Para garantir a reprodutibilidade, eles usaram uma função de *hashing* na coluna \`trip\_distance\` para amostragem dos dados, o que assegura que a mesma consulta retorne os mesmos resultados, além de realizar filtragem para garantir que os dados sejam válidos ([00:36:37](#00:36:37)). O conjunto de dados de treinamento resultou em aproximadamente 1 milhão de linhas, enquanto o de validação ficou em torno de 100.000 linhas ([00:38:49](#00:38:49)).

* **Exportação de Dados para GCS e Preparação para o Treinamento** Concepcion Diaz detalhou o processo de exportação dos dados do BigQuery para o Google Cloud Storage (GCS) em formato CSV, que é o passo normal para treinamento em escala com o Vertex AI Training Service. Eles garantiram que os arquivos CSV grandes fossem divididos em múltiplos arquivos, se necessário, usando prefixos específicos para os dados de treinamento e validação ([00:41:23](#00:41:23)). Estes arquivos CSV, representando as linhas de dados com \`fair\_amount\` (rótulo) e diferentes características (features), são salvos no *bucket* do GCS e serão usados para treinar o modelo ([00:43:38](#00:43:38)).

* **Refatoração do Código de Treinamento em Pacote Python** Concepcion Diaz explicou a necessidade de refatorar o código em um pacote Python, seguindo a convenção de criar uma pasta \`trainer\` contendo \`\_\_init\_\_.py\`, \`model.py\` (para a configuração do modelo) e \`task.py\` (para argumentos de linha de comando) ([00:43:38](#00:43:38)). O arquivo \`model.py\` contém as funções de ajuda (\`parse\_csv\`, \`create\_dataset\`) para ler e limpar os dados CSV de forma eficiente ([00:45:16](#00:45:16)). O processo de ingestão de dados usa a API \`dataset\` para criar uma linha de montagem, fazendo a leitura, separação de rótulos e embaralhamento dos dados de treinamento ([00:47:13](#00:47:13)).

* **Feature Engineering e Normalização** Concepcion Diaz abordou as funções de ajuda para normalização e *feature engineering*. A função \`parse\_lat\_long\` extrai valores de coordenadas GPS. A normalização é crítica, pois as coordenadas e o valor da corrida (\`fair\_amount\`) têm escalas muito diferentes, sendo realizada escaneando todos os dados para calcular a média e o desvio padrão usando o método \`adapt\` ([00:47:13](#00:47:13)). O *feature engineering* na função \`transform\` inclui normalização das coordenadas GPS, criação de uma *feature* de distância euclidiana, discretização das coordenadas em *buckets* (para criar uma grade sobre o mapa) e cruzamento de *features* (combinando os *buckets* de origem e destino) ([00:49:11](#00:49:11)). Finalmente, uma camada de *embedding* é utilizada para transformar vetores esparsos em vetores densos, que a rede neural entende bem ([00:51:20](#00:51:20)).

* **Construção e Treinamento do Modelo DNN** Concepcion Diaz descreveu a construção do modelo usando a API Funcional, aplicando transformações por *feature* através de uma arquitetura *brain extractor* ([00:51:20](#00:51:20)). O modelo usa camadas densas, com a possibilidade de definir o número de neurônios e camadas (ex: \`\~=CITATION:16=\~\~=CITATION:32=\~ \`). A função \`train\_and\_evaluate\` atrela todo o processo, sendo o "centro de controle" ([00:51:20](#00:51:20)). O \`task.py\` é crucial, pois define os argumentos de linha de comando (como \`batch\_size\` e \`learning\_rate\`) e chama o \`model.py\` para executar o treinamento, que inclui limpeza de arquivos antigos, cálculo de média/desvio padrão para normalização e salvamento do modelo treinado ([00:53:10](#00:53:10)).

* **Preparação do Código para Vertex AI Training Service** Antes de enviar o trabalho para o Vertex AI, Concepcion Diaz demonstrou a execução local para verificar se o módulo Python foi criado corretamente, garantindo que o código está pronto para ser executado na nuvem. Para usar o método de contêiner pré-construído (a primeira maneira de trabalhar com o Vertex AI), o código deve ser empacotado em um formato instalável usando \`setup.py\` ([00:53:10](#00:53:10)). Eles usaram \`setup.py\` para definir o nome e a versão do pacote, e a função \`find\_packages\` para incluir automaticamente todos os arquivos relevantes (como \`model.py\` e \`task.py\`). Este pacote de distribuição de origem é copiado para o GCS, de onde o Vertex AI o buscará para criar o contêiner e iniciar o treinamento, permitindo especificar o tipo de máquinas e os argumentos de linha de comando definidos em \`task.py\` ([00:55:52](#00:55:52)).

* **Primeira Forma de Treinamento com Imagem Pré-construída** Concepcion Diaz demonstrou o primeiro método para realizar um trabalho de treinamento usando uma imagem pré-construída e um pacote de distribuição de origem. O processo envolve especificar a imagem e a localização do pacote no Google Cloud Storage, com o Vertex AI criando o contêiner. Concepcion Diaz mencionou que, embora o trabalho de treinamento deles estivesse lento (levando cerca de 18 minutos), um participante, Anderson Valerio da Silva, relatou que o deles demorou 22 minutos ([00:58:13](#00:58:13)).

* **Problemas com o TensorBoard e o Registro de Experiências** Concepcion Diaz identificou um problema atual ("bag") com a nova versão do Workbench que impedia o TensorBoard de funcionar e de rastrear instâncias e experimentos. Danilo Castro perguntou se o problema era com a parte de treinamento em experimentos, e Concepcion Diaz confirmou que, no caso deles, o rastreamento de experimentos não estava salvando, mostrando uma mensagem de erro "met store not found" (metadados da loja não encontrados). Concepcion Diaz explicou que, quando funcionando corretamente, o treinamento deve automaticamente iniciar um experimento e fornecer um link do TensorBoard ([01:00:49](#01:00:49)).

* **Segunda Forma de Treinamento: Contêiner Personalizado** Concepcion Diaz introduziu o segundo método de treinamento usando um contêiner personalizado, que envolve a conteinerização manual do código de treinamento localizado na pasta \`taxifair\` ([01:00:49](#01:00:49)). O processo exige a criação de um \`Dockerfile\`, a construção de uma imagem Docker e o envio dessa imagem para o Artifact Registry. Concepcion Diaz especificou as etapas de criação do \`Dockerfile\`, a construção local da imagem e o envio para o repositório \`ASL artifact ripo\` no Artifact Registry, com a URI da imagem sendo definida pela localização do repositório e pelo nome ([01:02:36](#01:02:36)).

* **Diferenças entre Pacotes Pré-construídos e Contêineres Personalizados** Concepcion Diaz esclareceu que, ao usar um contêiner pré-construído (a primeira forma), o Vertex AI cria a imagem Docker usando a imagem base especificada e o pacote de distribuição Python, por isso não é necessário fornecer um contêiner. Em contraste, ao usar o segundo método com contêiner personalizado, o usuário cria o contêiner e o armazena no Artifact Registry, exigindo que apenas a localização do contêiner seja especificada no trabalho de treinamento. Concepcion Diaz expressou que prefere o segundo método ao primeiro ([01:06:52](#01:06:52)).

* **Transição e Próximos Tópicos** Concepcion Diaz precisou sair da reunião mais cedo para um compromisso e passou a palavra para Oleksandr Saienko. Antes de sair, Concepcion Diaz conseguiu submeter o segundo trabalho de treinamento com o contêiner personalizado. O tópico que falta no bloco inicial, ajuste de hiperparâmetros com o Vertex AI, será coberto por Concepcion Diaz posteriormente. Oleksandr Saienko assumirá a discussão sobre modelos de imagem, séries temporais e texto ([01:08:39](#01:08:39)).

* **Introdução aos Modelos de Imagem e Verificação da Versão do Workbench** Oleksandr Saienko deu início ao novo tópico sobre modelos de Machine Learning para reconhecimento de imagem e primeiro verificou a versão da instância do Workbench dos participantes para evitar problemas conhecidos com a versão mais recente. Após pedir aos participantes para digitarem suas versões no chat, eles verificaram que a versão 134 estava sendo usada, o que evitaria problemas de renderização de imagem associados à versão 135\. Oleksandr Saienko sugeriu uma breve pausa antes de começar o novo tópico do zero ([01:10:32](#01:10:32)).

* **Estrutura do Tópico de Imagens e Experiência dos Participantes** Oleksandr Saienko delineou a discussão sobre imagens, começando com o trabalho com conjuntos de dados para classificação de imagens, a construção de um modelo linear simples e o debate sobre sua ineficiência, e a criação de uma rede neural profunda para classificação de imagens. Eles também planejaram abordar técnicas para prevenir o *overfitting*, como a camada de *dropout* ([01:18:46](#01:18:46)). Oleksandr Saienko verificou que a maioria dos participantes já tinha experiência com modelos de reconhecimento de imagem ([01:20:44](#01:20:44)).

* **Cenário de Negócios e Conjunto de Dados MNIST** O cenário de negócios apresentado por Oleksandr Saienko é a automação do reconhecimento de dígitos manuscritos em correspondências (códigos postais) para um correio, exigindo um modelo de Machine Learning. Danilo Castro identificou que o ponto de partida deve ser a organização de um conjunto de dados. Oleksandr Saienko confirmou que o aprendizado de máquina supervisionado será usado e mencionou o conjunto de dados MNIST, que é embutido no TensorFlow, como uma opção ideal, pois contém dígitos manuscritos já divididos em partes de treinamento e teste ([01:20:44](#01:20:44)).

* **Problema de Classificação e Função de Ativação Softmax** Oleksandr Saienko identificou que o problema de classificação de dígitos é um problema de multiclasse, no qual as classes são mutuamente exclusivas ([01:22:53](#01:22:53)). Eles explicaram que, para fornecer um nível de confiança ou probabilidade para cada uma das 10 classes (dígitos de zero a nove), a função de ativação Softmax deve ser usada na camada final da rede. A função Softmax garante que a soma dos valores de saída (logits) para cada classe seja exatamente um, transformando-os em probabilidades ([01:25:42](#01:25:42)).

* **Função de Perda de Entropia Cruzada para Treinamento** Para penalizar o modelo por previsões incorretas ou previsões corretas com baixa confiança, Oleksandr Saienko indicou que a função de perda de entropia cruzada (Cross Entropy Loss) é apropriada para o treinamento do modelo. Eles explicaram que essa função, que usa uma função logarítmica, penaliza mais o modelo se a previsão errada tiver um nível de confiança alto. Para a função de perda, os rótulos reais são codificados em *one-hot*, e as probabilidades de previsão do modelo são usadas ([01:28:30](#01:28:30)).

* **Implementação do Modelo Linear e Camada Flatten** Oleksandr Saienko instruiu os participantes a começarem a implementação do modelo linear no notebook \`lab\_linear.ipynb\`, usando uma camada de achatamento (*Flatten*) para transformar a imagem de entrada de 28x28 pixels em um vetor unidimensional de 784 pixels ([01:31:27](#01:31:27)). Anderson Valerio da Silva confirmou a necessidade da camada *Flatten*. O primeiro modelo linear usará essa camada de *Flatten* seguida por uma camada *Dense*, com Softmax como função de saída ([01:34:13](#01:34:13)).

* **Cálculo de Parâmetros e Funções de Camada** O modelo linear, que é uma rede totalmente conectada com 784 entradas e 10 classes de saída, terá 7.840 pesos (784 \* 10\) e 10 vieses (um para cada classe), totalizando 7.850 parâmetros ([01:36:49](#01:36:49)). Oleksandr Saienko explicou que a API Sequencial do Keras será usada para construir o modelo, começando com a camada *Flatten* e seguida pela camada *Dense* ([01:38:40](#01:38:40)). Por padrão, se nenhuma função de ativação for especificada na camada *Dense*, ela usará uma função linear, mas a Softmax deve ser explicitamente adicionada como a camada de saída ([01:41:13](#01:41:13)).

* **Carregamento e Pré-processamento do Conjunto de Dados** O método de utilidade \`load\_mnist\` carrega o conjunto de dados embutido, separando-o em dados de treinamento e dados de teste (usados como validação para simplificação). Como a função de perda de entropia cruzada esparsa exige que os rótulos sejam vetores de probabilidade, o \`to\_categorical\` é usado para transformar os rótulos numéricos em codificação *one-hot* ([01:38:40](#01:38:40)) ([01:43:44](#01:43:44)). Oleksandr Saienko destacou que o pré-processamento dos dados inclui um mapeamento para normalizar os valores de pixel de 0-255 para o intervalo de 0 a 1, essencial para a eficiência do algoritmo de otimização ([01:46:28](#01:46:28)).

* **Instruções para o Notebook de Laboratório** Oleksandr Saienko orientou os participantes a completarem as seções *to do* no notebook \`lab\_linear.ipynb\`, que envolvem a implementação do modelo linear sequencial, a função de escala e a configuração do conjunto de dados. Eles enfatizaram que os participantes devem tentar implementar o código por conta própria para maximizar o aprendizado e que o notebook de solução pode ser consultado, se necessário ([01:41:13](#01:41:13)) ([01:48:43](#01:48:43)). O objetivo final é limpar todos os testes e avaliações antes de avançar para a próxima seção sobre o modelo profundo ([01:51:39](#01:51:39)).

* **Revisão e Discussão do Laboratório** Oleksandr Saienko iniciou a discussão do laboratório, confirmando que os participantes não tinham perguntas pendentes ([01:53:58](#01:53:58)). Ele então começou a explorar o *notebook* e os resultados do modelo, focando na definição da arquitetura do modelo e na camada *Input* ([02:10:51](#02:10:51)).

* **Definição da Arquitetura do Modelo** Oleksandr Saienko explicou que a forma mais simples de definir o modelo inclui camadas *Flatten* e *Dense* com ativação *Softmax*. Ele destacou a importância de adicionar explicitamente uma camada *Input* (por exemplo, 28x28) para garantir que o *model summary* exiba o número correto de parâmetros, que para o modelo em questão é 7.850 ([02:10:51](#02:10:51)).

* **Tamanho do Lote (*Batch Size*) e Desempenho do Modelo** Oleksandr Saienko explicou que o \`None\` na saída do resumo do modelo é um *placeholder* para o tamanho do lote (*batch size*), e embora seja possível especificá-lo explicitamente (por exemplo, 100), isso restringe o modelo a usar apenas esse tamanho de lote, o que não é ideal ([02:14:07](#02:14:07)). Ele observou que a precisão do modelo atual é de quase 90%, mas que isso não é suficiente para casos de negócios como o reconhecimento de dígitos para endereçamento postal, onde é necessária uma precisão muito maior para evitar erros graves ([02:17:17](#02:17:17)).

* **Extrapolação para Reconhecimento de Palavras (OCR)** Matheus Barbosa perguntou se o treinamento de um modelo para reconhecimento de palavras (OCR) envolveria o uso de imagens de letras ou um conjunto de dados completo de palavras. Oleksandr Saienko respondeu que, para o OCR, são necessários modelos mais complexos que requerem o fornecimento de palavras (ou sentenças), pois o processo envolve primeiro reconhecer a área dos caracteres e depois usar técnicas específicas para encontrar a palavra correta no vocabulário, o que é mais complexo do que a classificação multiclasse ([02:19:15](#02:19:15)).

* **Visualização de Pesos do Modelo** Oleksandr Saienko demonstrou como visualizar os pesos aprendidos pelo modelo (mapa 2D de pesos), explicando que os pesos positivos e negativos atuam como uma máscara, amplificando o sinal em áreas prováveis para um dígito específico e adicionando impacto negativo em áreas não específicas. Ele destacou que essa visualização ajuda a entender como modelos lineares simples podem produzir resultados significativos ([02:24:19](#02:24:19)).

* **A Necessidade de Redes Neurais Profundas (DNNs)** Oleksandr Saienko introduziu a discussão sobre por que são necessárias redes neurais profundas, usando um *playground* interativo (baseado em TensorFlow.js) para demonstrar que um modelo linear simples só funciona bem para padrões de dados linearmente separáveis ([02:26:56](#02:26:56)). Ele ilustrou que para padrões não lineares mais complexos (como padrões circulares ou espirais), o modelo linear falha ([02:30:17](#02:30:17)).

* **Funções de Ativação Não Lineares** Oleksandr Saienko explicou que, embora o uso de engenharia de *features* (como elevar ao quadrado ou multiplicar variáveis de entrada) possa melhorar o desempenho em padrões não lineares ([02:30:17](#02:30:17)), adicionar mais camadas lineares sem funções de ativação não ajuda, pois o resultado final permanece uma aproximação linear. Ele enfatizou que são necessárias funções de ativação, como a *ReLU*, para introduzir transformações não lineares e permitir que as redes neurais resolvam problemas de separação complexos, como os padrões em forma de hexágono ([02:32:42](#02:32:42)).

* **Arquitetura de Redes Neurais Profundas e Extração de Características** Oleksandr Saienko demonstrou que adicionar camadas ocultas e neurônios permite que a rede encontre características mais sofisticadas, com a primeira camada frequentemente capturando padrões lineares e as camadas subsequentes combinando as saídas de formas não lineares. Ele observou que, embora a teoria sugira que uma única camada oculta é suficiente para aproximar qualquer função (com um número infinito de neurônios), o uso de múltiplas camadas (*deep neural network*) é a forma como a rede realiza a engenharia de *features* automaticamente ([02:38:23](#02:38:23)).

* **Problemas de *Overfitting* e *Underfitting*** Anderson Valerio da Silva e Oleksandr Saienko discutiram que uma rede neural muito complexa para dados simples pode levar ao *overfitting*, onde o modelo memoriza o ruído dos dados em vez de generalizar ([02:41:50](#02:41:50)). Oleksandr Saienko também mencionou o cenário oposto (*underfitting*), no qual se um modelo não apresentar *overfitting* durante o treinamento, ele provavelmente não é complexo o suficiente para os dados ([02:45:12](#02:45:12)).

* **A Técnica *Dropout* para Regularização** Oleksandr Saienko introduziu o *dropout* como a técnica de regularização mais popular para redes neurais, usada para lidar com o *overfitting*. A ideia é desativar aleatoriamente unidades (neurônios) durante a etapa de treinamento, o que força a rede a não depender de neurônios específicos. Ele enfatizou que o *dropout* é usado apenas durante o treinamento, e durante a inferência, todos os neurônios permanecem ativos ([02:48:05](#02:48:05)). Oleksandr Saienko recomendou usar o *dropout* como uma "regra de ouro", pois ele pode levar a melhores resultados de perda de log e precisão, mesmo que adicione alguma redundância à rede ([02:51:03](#02:51:03)).

* **Transição de Modelo Linear para Profundo** Oleksandr Saienko apresentou a próxima seção sobre a expansão de um modelo linear para um modelo profundo, destacando a necessidade de adicionar camadas ocultas, especificar a função de ativação (ReLU) e, opcionalmente, adicionar uma camada de *dropout*. Eles criaram uma rede com duas camadas, uma camada de *dropout*, e mantiveram as camadas de entrada e saída, notando que o input e o output são os mesmos, mas agora usam 64 neurônios em vez de menos para maior complexidade ([02:53:21](#02:53:21)). Oleksandr Saienko também demonstrou como visualizar o resumo da rede adicionando uma camada *placeholder* para especificar as dimensões dos dados de entrada ([02:57:35](#02:57:35)).

* **Treinamento e Resultados do Modelo Profundo** Oleksandr Saienko mencionou que, embora seja recomendado começar com a implementação do zero, a adição de um grande número de camadas pode desacelerar o processo de treinamento ([02:57:35](#02:57:35)). Eles observaram que a precisão alcançada no treinamento foi de quase 97%, o que consideraram uma melhoria significativa, pois o modelo agora consegue capturar padrões não lineares nos dados de entrada ([03:00:09](#03:00:09)).

* **Introdução às Redes Neurais Convolucionais (CNNs)** Oleksandr Saienko iniciou uma visão geral das CNNs, abordando as razões históricas de seu surgimento e introduzindo a operação de convolução e as camadas de *pooling* ([03:00:09](#03:00:09)). O principal problema dos modelos de camada totalmente conectada (*fully connected layers*) para imagens de alta resolução é o número massivo de pesos (exigindo bilhões de pesos para classificação de 100 classes em imagens de smartphone de 3k megapixel), além da ineficiência no uso de dados de imagem, onde muitos pixels não contêm informações úteis sobre o objeto de interesse, e a extrema sensibilidade a pequenas mudanças na imagem ([03:17:59](#03:17:59)).

* **Evolução da Engenharia de Características em CNNs** Historicamente, a abordagem inicial envolvia a criação manual de filtros (como filtros de Car e outros) para extrair características (linhas verticais/horizontais, pontos) usando uma janela deslizante. No entanto, após 2012, as CNNs introduziram a abordagem inovadora em que as características intermediárias são aprendidas automaticamente pelos dados, tornando a engenharia de características parte da rede neural, em vez de um processo manual ([03:20:37](#03:20:37)). A operação de convolução é explicada como a aplicação de um filtro (kernel) a uma parte da imagem (matriz 3x3), utilizando um produto escalar que move a janela por toda a imagem para gerar uma nova imagem de saída ou vetor bidimensional ([03:23:12](#03:23:12)).

* **Exemplos de Filtros de Convolução e Aplicações** Oleksandr Saienko explicou o conceito de filtros, notando que o resultado de um filtro depende de seus valores, citando um exemplo em que um filtro de "uns" em toda parte resultaria em um desfoque da imagem após a normalização ([03:25:56](#03:25:56)). Eles demonstraram no notebook a criação manual de dois filtros (*har filters*) que, quando aplicados, amplificam diferentes tipos de bordas na imagem de entrada ([03:28:28](#03:28:28)). O uso de diferentes *kernels* permite que o modelo capture diferentes padrões na imagem, como detecção de bordas horizontais e verticais ([03:34:09](#03:34:09)) ([03:39:38](#03:39:38)).

* **Arquitetura de CNNs e Eficiência** O modelo AlexNet, uma das primeiras arquiteturas de rede convolucional, foi destacado, utilizando camadas convolucionais e de *max pooling*, onde a ideia é combinar múltiplas camadas convolucionais ([03:34:09](#03:34:09)). Oleksandr Saienko enfatizou que os valores dos filtros são aprendidos durante o treinamento, o que é a essência da engenharia de características automatizada para imagens. A natureza dessas operações (multiplicação matemática) torna o uso de GPUs e TPUs mais eficiente devido à capacidade de processamento paralelo ([03:37:22](#03:37:22)).

* **Detalhes da Operação de Convolução e Parâmetros** Oleksandr Saienko discutiu os parâmetros importantes na convolução, como *padding* (adicionar uma borda para manter o tamanho do *feature map* de saída igual ao da imagem original) e *stride* (o passo usado ao mover a janela do kernel) ([03:42:20](#03:42:20)). Eles explicaram a complexidade do kernel, que deve corresponder ao número de canais da imagem de entrada (por exemplo, 3 canais para RGB) e que a saída da operação de convolução com múltiplos kernels resulta em múltiplos *feature maps* ([03:44:33](#03:44:33)).

* **Introdução à Camada de Max Pooling** Oleksandr Saienko apresentou a camada de *max pooling* como uma técnica de redução de dimensionalidade, que, no caso de um filtro de 2x2, reduz a dimensionalidade em 75%. O mecanismo envolve a aplicação de uma janela e a seleção do elemento máximo dentro dela como o elemento de saída, e embora a razão pela qual funciona não seja óbvia, é eficaz para reduzir as dimensões ([03:46:53](#03:46:53)). O próximo laboratório envolverá a implementação de uma CNN simples, combinando camadas convolucionais com *max pooling* e uma camada densa final ([03:49:23](#03:49:23)).

* **Tipos de Modelos de Imagem e Domínios de Aplicação** Oleksandr Saienko iniciou uma discussão sobre os tipos de modelos e domínios de imagem com os quais os participantes estão trabalhando. Silvia Claudino Martins Gomes compartilhou que trabalhou com classificação e, mais recentemente, com YOLO para detecção de objetos ([03:51:58](#03:51:58)). Herbert Muraro explicou que a equipe delus usa ferramentas como OCR de documentos para processar informações relacionadas a processos médicos, embora eles não usem especificamente ML em imagens, ele já explorou o uso de ML para impressões digitais ([03:54:33](#03:54:33)).

* **Ajuste de Conteúdo do Curso e Possibilidades Futuras** Oleksandr Saienko expressou interesse em ouvir ideias de projetos para o curso, indicando que poderia ajustar ou adicionar casos interessantes relevantes aos projetos dos participantes ([03:51:58](#03:51:58)). Oleksandr Saienko observou que, devido aos *insights* compartilhados sobre detecção de objetos, eles poderiam incluir mais informações sobre modelos como VLM (Visual Language Model) e outros modelos de detecção de objetos além do YOLO, que permitem fazer perguntas sobre as imagens ([03:54:33](#03:54:33)).

### Próximas etapas sugeridas

- [ ] Concepcion Diaz fará um resumo rápido de todas as etapas do laboratório 'training at scale' para explicar elementos e tópicos em detalhe e responder a perguntas.  
- [ ] Concepcion Diaz tentará resolver o problema com a instância do TensorBoard e mostrá-lo antes do final do curso.  
- [ ] Concepcion Diaz cobrirá a parte de hyper parameter tuning com Vertex AI após Oleksandr Saienko ensinar sua parte sobre modelos de imagem, séries temporais e texto.  
- [ ] Oleksandr Saienko tentará consertar o problema de visualização e mostrará o resultado mais tarde.  
- [ ] Oleksandr Saienko enviará um comando no chat para a instalação e execução do x tor board.  
- [ ] Oleksandr Saienko fará uma visualização melhor do funcionamento do kernel com canais durante a próxima sessão.  
- [ ] O grupo começará amanhã com o notebook 'image models minist CNN lab', implementando uma rede neural convolucional simples.

*Revise as anotações do Gemini para checar se estão corretas. [Confira dicas e saiba como o Gemini faz anotações](https://support.google.com/meet/answer/14754931)*

*Please submit bugs via [buganizer](https://b.corp.google.com/issues/new?component=1419801&template=1877548&customFields=1362289%3ACJTTgg67cKiSlWXnfGfbDxIYOAIIigIgABgFCA&customFields=1464251%3Astandard) and provide feedback via a [breve pesquisa.](http://go/tnfm-feedback-form?confid=CJTTgg67cKiSlWXnfGfbDxIYOAIIigIgABgFCA&detailid=standard) Either link will grant you a shiny Moma badge.*

# 📖 Transcrição

13 de nov. de 2025

## Sul America: Google Cloud Advanced Solutions Lab for AI/ML \- Transcrição

### 00:00:00 {#00:00:00}

   
**Luan Jesus:** Pode deixar.  
**Anderson Valerio da Silva:** Hello  
**Danilo Castro:** No.  
**Anderson Valerio da Silva:** deixa até  
**Concepcion Diaz:** So I think we can start. Let me share my screen. So today we will start with a I think is a a very important lab because it's a lab that recap everything that we have seen till now because if we think about what we have already seen is we already know all the multiple different pieces so where is okay here so we know that if we want to define the model architecture we already are able to create this withas using both API sequential API but now we are working with the functional API for much more complex implementations because we don't want to work with the Rira we want to manipulate this Ra to increase the predictive power of our we will perform feature engineering with the kasrocessing layers and as we already mention when we are doing the feature engineering with the kas processing layer at the end of the day all of them will be packaged together so we will have exactly the same transformations perform at inference time and we will not have the training serving sq and also we already saw that if we want to create efficient input data pipelines we will be using the dataset API so until now you are just reading CSD files from the datet API but in the lab that you will perform now the row data exist already in BQU so insid of query we have big amount of data under one table and what we will do is programmatically we will access to query from our notebook to take some of these examples for training validation and testing and we will ingest then this information using the dataset API to be able to train the model but also something that we will be doing now because we will simulate a building production system will be  
   
 

### 00:03:44 {#00:03:44}

   
**Concepcion Diaz:** that instead of just performing the training also in the notebook in the world band we will perform the training at scale using the vertex AI training service and then we will predict the model using the vertex AI prediction service and as we already saw yesterday and is what you will be performing in this lab when we are working With the vertex AI training service, we need to have package our training code in a container and we have two different methods or we use previl containers so we don't need to create the container but we need to create a source distribution package in the format that vertex AI needs and put this package in Google Cloud storage bucket. So the vertex AI training service will go and take this package and will create the container for us and then perform the training or we can use custom containers in which instead of need to create the Python distribution package we will create the container image ourself and we will put the container image in our artifact registry. So then the vertex AI training service we go take the image that is created by us and make the training in any of these both cases when the training is finished the safe model always is safe in Google Cloud storage so now to perform the prediction service the vertex ai prediction service we go and take the safe model from the Google cloud storage backet and also in this case we will normally use a prebild container we will specify okay when you want to make the deployment to create the end point use a previl container and the system will create an end point and will hold the trade model under end point and all of that will be hold in the cloud.  
   
 

### 00:06:04 {#00:06:04}

   
**Concepcion Diaz:** So then we will be able to submit online prediction job request and obtain responses. So you will perform now this lab that I will say that is one of the more important labs of this part because it will break up everything that we have done till now. So what you need to do is if you are in our workband you need to go under our ASLML immersion folder then you need to go under notebooks but now we need to go to another folder that is called building production ML systems. So now we need to go under building production ML systems and from here if we go to solutions we will have two laps training at scale and hyper parameter tuning. So we will start with this training at scale in which as I mention we will have all this process and also all this process so we will train and deploy a real ML model. as if you will do something similar production. So we will start with that. I will give you half an hour because this is much more longer for you to run this notebook. But later don't worry because we will make a recap of this lab and I will do a quick recap of all the different steps to explain all the different elements and topics in detail if you have any question. Clear? So let me share my screen and always Leras  
**Matheus Barbosa:** I'm sorry I was turning on my instance.  
   
 

### 00:11:17

   
**Matheus Barbosa:** What's the name of the notebook?  
**Concepcion Diaz:** Yes, you need to go to a new folder that is building production systems in solutions training X  
**Matheus Barbosa:** Ah ok. I'm the right one just to make sure.  
**Apresentação de Concepcion Diaz:** Ó  
**Pedro de Abrantes Fernandes:** Excuse me, I'm having troubles on setting up the board given an error. Normal it's a problem with data sets, right?  
**Concepcion Diaz:** Yeah, it's because we are having a now with the new version of warent. Also, I have this issue. Don't worry, don't worry, I will show you now. We will run everything together.  
**Pedro de Abrantes Fernandes:** Okej. Okej. Thank  
**Concepcion Diaz:** প্রশ an issue with the metadata so that we will try to solve as soon as All of you already finish the lab. Thank you Anderson Felipe. Great. So let's start to to review everything together because I think this is as I mention can be a a pretty complex lab but it's a lab that up everything that we have seen till now. So I want to to make a recap of this lab step by step. So let me share my screen.  
   
 

### 00:34:10 {#00:34:10}

   
**Concepcion Diaz:** Cool. So as I mention here we will be putting together all the different pieces that we have seen till now. So first we import all the different libraries as always and we establish the environment variable like our project our region and also what we want to do here is we want to ensure that we have created a bucket that we will use for this lab. So here nothing new created the first thing that we want to do here we will interact programmatically with bquery. So if I go under my project and I go underquery I already delete everything because I submit before test the lab but I delete everything. So you see that under my project I don't have any data set. So what we want to do here is use the big query client to programmatically create first a data set under my project that will be called taxifair. So you see how we are having integration between our workbench and all the different GCP services that we have inside of Google cloud. So when I submit this cell will see data set created and if now we go to query we need to see that we have now the data set created but the data set is empty yet. Now what we want to do is we want to create two different tables under this data set. Look how we want to create a table that will be called feature engineering training data that will be hold under the data set that is called taxif and we will create another table that will be called feature engineering valid data that will be hold under the same datet what's happen what we are using here is this original table this original table is a super super big table 70 millions of rows and forble  
   
 

### 00:36:37 {#00:36:37}

   
**Concepcion Diaz:** to have all data in memory of our machine so this is why we will take a subset of these examples in our feature engineering table and our validation table and our training data also what we want to do is we want to perform some kind of feature engineering directly Why? Because if you see what I am doing here is from the original table we are filtering which are the columns we want to take because the original table if we go and you check this table you will see that this table contains a lot of different columns we don't want to take all the columns we are filtering and we are only taking these columns and also something that we are doing is Sols and fair amount are divided into different columns. We want to combine them in one unique column that we call fair amount. And also something that we want to do is this. Remember this is the way that we have to ensure reproducibility. Sorry the timer silent. the timer. So also something that we want to do is to be able to compare different architectures we want to ensure reproducibility that means every time that we run the same query we need to obtain the same results and this is why we are using that and if we look at this if now I have created this function what I am doing is I am taking one column remember when I apply the has function this each of the different values for this column will have a different integer value if they are if they are equally distributed if I calculate module 1000 I will have 1000 possible different rest 0 1 2 3 till 999 and now I  
   
 

### 00:38:49 {#00:38:49}

   
**Concepcion Diaz:** am just sampling the rows in which when I perform this operation they are equal to are 1000 rows from the original table this is clear good and also I am doing some kind of feature engineering why because I want to take only rows that are correct that contains correct information a lot of time we have dirty data so for example trip distance cannot smaller than passenger counts can be smaller than fair amount when you take a tax in Manhattan the initial cost is .5 so fair amount can be smaller than that and also we are filtering the latitudes and longitude values to have exactly locations in size of manta so this is why we are ensuring that the row that we are checking contains valid data so if i perform that what we want to do now is you will see how the system will create the table so now under our data set we don't have any table will training table under the datet. So you see here my data set and here we have the training data and if we see the training data we have the column that we already specify and if we check the metadata we have around 1 million of rows. Now if we go and run the second one for validation in this case be much more smaller because we divide by 10,000 that means we are taking one every 10,000 rows from the original table so if this first one is around 1 million this will be around 100000 so when we submit that and when the query already finished You see here the validation table and the metadata will be around 100000 rows.  
   
 

### 00:41:23 {#00:41:23}

   
**Concepcion Diaz:** Cool. So what we have done until now is we are working we start from our warbent and from our wordbent programmatically we already interact with bitqu and what we have done is we create a datet that is called taxif and tabl training table and validation table now the next step that we will perform here is to be able to train at scale using vertex ai training service we normally move the data into Google cloud storage bucket so what we want to do here is just export the data that we have in these tables. CS files in Google Cloud storage andactly want to do here. What we are doing is extracting the data from the different tables as CSB files. And if the data is very good is very big enough to fit in one unique CSB file we want to split them in multiple CSB files with this prefix for the training data and this prefix for the validation data. So when we do something like that, if now we are going to Google Cloud storage, if we go to our buckets if we go to the project, you see here that we have because I run it before I have another time stamp from the other day but the last Let me check today is 13\. No, this is 11\. Let me check it. Okay. So here we have this created.  
   
 

### 00:43:38 {#00:43:38}

   
**Concepcion Diaz:** So you see that we have tax ah because I already train it. So I have under taxif under here I have different days in which I train that. So one of them is the latest one that I just create. So if here we see these files programmatically you see that for training we have this CSB file and for validation we have this CSB file. And if we read this information you see that we have in each of this CSB file we this represent each of the different rows that represent each of the different examples. So here I am seeing the first two examples. This is the fair amount. These are the values for the different features. This is the fair amount and this is the value for the different features. And now we have this data save here. So we have this data save here. You see the 13 of November this is the data that we will use to train our model. Okay. Until now is clear. Good. So we know that we need to perform a lot of different steps to be able to train a model using vertex AI training. So the first thing that we need to do is we need to refactor the code into a Python package. To refactor the code into a Python package normally as a convention we create a package inside of a trainer folder.  
   
 

### 00:45:16 {#00:45:16}

   
**Concepcion Diaz:** And remember in this trainer folder we need to have an init. That will be model. Pi that will contain all the model configuration and tas. That contain all the different commandline arguments that will be passed at execution time. So if we go first to the model, so you see that we want to write all this code into the model. And rememberp will be a file that we will not touch later because we will also create a task. Task. And task. Pi is the file that contains all the different commonline arguments that we can change the value at execution time. So the heart of the code will be here in the model that if we think about this code this code is very long and is very complex why because it contains a lot of information if we think about what we have in this code. So we import all the different libraries and first we have different helper functions like par CSV or create dataset. They are helper functions for reading and cleaning the data because before the AI can learn the pattern it needs to read the data. So how we are doing that with this function CSV rows we have the data as CSV files in this format. So it's just lines of text. So what this function is doing is just taking one line and separate it at the commas and separate the label that is fair amount from the different features.  
   
 

### 00:47:13 {#00:47:13}

   
**Concepcion Diaz:** So this is exactly the unique thing that we are doing here and creating examples features comma label that's it then we already know that to be able to inest the data in an efficient way we use the data set API it's like creating an assemble line that find the files read these files using the par CSB function that we just defined suffle them when we are working with training. So that's it. And then we have another helper function that is this pars L and longitude that a smaller function just to graph the location latitudes and longitud vales. So then we have these values and we can use these values in the next step because now in the next step what we want to do we want to normalize why because we have coordinates that can be minus 72 is super different that a fair amount that can be 30 so this is why we use this adapt and normal so remember the first thing that we need to do at before are normal is we need to scan all the data to calculate the mean and the standard deviation because later we will use these numbers to make the standardization so this is exactly what we are doing here and remember that the adapt method is exactly the ones who make this job for us and make our life much more easy. So now we have already find the mean and standard deviation for all the latitudes and longitude values.  
   
 

### 00:49:11 {#00:49:11}

   
**Concepcion Diaz:** So now we can perform the feature engineering and you see that here we are performing higher amount of feature engineering than what we performed yesterday. So here the more important function is this transform function. Why? Because we will see that this transfer function in this case is taking the row data and is creating a new better ways to pass the information across the AI. What we have first normalization so use the steps that we the values the mean and standard deviation that we are using we calculating here to all the GPS coordinates into a small standard range of values then also remember we want to calculate a the feature cross of the latitudes and longitude. are here are new feature. We are creating a ecl feature. So we invented a new feature that we call euclidian that will just calculate the strict line between pick up location and drop of location. In reality for sure we know that a taxi cannot follow the straight line because you have buildings in the middle but we will try to create that to use them as an extra feature to see if it had some kind of value. So we normalize we create this euclidian distance then we discreticize remember the GPA coordinates are exact floating points. So we create buckets because we draw like a grid over the map and groups exact points into square buckets because after we discreticize the latitudes and longitudes remember what we do is the feature cross.  
   
 

### 00:51:20 {#00:51:20}

   
**Concepcion Diaz:** So the feature cross as we already saw from yesterday will combine the pickup square and the drop of a square. So the idea is that it will help AI learn specific routes like for example going from the airport to Chelsea Google office is around 1 something like that. And finally we have an embeding layer that remember that turns all these super sparas vectors in this case of a list of 10 numbers and this embeding vector is a language that the deep part of the model the newland network understand very well because is de so these are all the feature engineerings and now we build our model so this is the brain extractor And remember we have performed a independent input column perit of the features. So we are able to apply the transformations per each of the different features. So the inputs take the location of the data transform rounds the engineer steps that we defined before to perform the feature engineering. And then we have the dense layers that are the layers of neurons and the code loops through different parameters. you see the number of neuron size. So we can define for example square brackets 32 16 this means that we have two hidden layers with 32 neurons and 16 neurons and then we will have the final output that will be the predicted firm and we put all together with the train and evaluate function. So this is the main control room that ties everything together.  
   
 

### 00:53:10 {#00:53:10}

   
**Concepcion Diaz:** Okay. So here we have everything together to run all the training code. So you see here that we have the setups to read our different settings. So which are our settings batch size, learning rate also we make some kind of cleaning. We delete the all model files if we already have the model created. So we start fresh and runs the adapt normalized function to get the mean and standard deviation to be able to perform the feature engineering. Then we build the DNN model to create an empty brain and then we train this model ok and we train this model over a number of epox and once this model is already trained we save this model. So this is this big model pi and the pi we are using the arch library for python to define all the different command line arguments that we can pass and remember that the taskp is the one that we will call because task that pi will be the one who make the call to model that so what's happen when we train scaling in the cloud this has a comp try to run it locally to see if python module is created correctly so this is exactly what we are doing here so before we already pay money we want to see if this is able to run locally and if this is giving me good results will training job into the cloud until now clear good so here we can see that running locally and going well but if now we want to move that to vertex AI remember we have two different methods and exactly what we have here method container container if that is the prebil container so remember when we are working in our laptop our code is a bunch of files that we have in a folder but now we need to send this code to Google cloud so we need to grab  
   
 

### 00:55:52 {#00:55:52}

   
**Concepcion Diaz:** this code intoallable packages so this is why Why we are using this kind of line. So with this magic command we want to put this code into setup. And here what is important to understand we have this from setup tools import find package and setup. What we want to do here this will import all the tools that we need to grab our code. So this setup tools is an standard library in Python that we use to create installable packages. So if we here which are the arguments that we are specifying the name that we want to create for the box for the package the version and here this package equal find packages is a super helpful line. Why? Because instead of us having to list every single file like model.p.p init.pi. this command automatically will scan all the folder and will put all the files inside of the package. So we run that and now remember we need to create this in the format distribution that the system expect and copy that into Google Cloud storage bucket and once we have this under Google Cloud storage bucket if you go to your bucket you need to have taxif and you have there the Python source distribution that the system expect to perform the training. So now we are able to submit this first training. So when I submit all this first training remember because we have the tasp look all the different things that we can pass at execution time and also remember we can specify the kind of machines that we want to use to perform the training and here because we are working with the first way to work to perform the vertex AI training service here we are working with a prebuilded container So we need to specify which is the  
   
 

### 00:58:13 {#00:58:13}

   
**Concepcion Diaz:** prebuilt image that we want to use and where is located our s distribution code that exist under our bucket. So if now we run that so you see here that we specify the prebuilt image and where is located our source distribution package when I submit this job if now I go under vertex AI Under training custom jobs, you see here that we have our training job. First, you see this message that said pending. What is pending? The system is turning on the infra that it needs to be able to submit the job. So is turning on the machines and in few seconds we will see that the training job start to appear. So remember to perform this training job we are just taking the short distribution package from our Google cloud storage bucket and vertex AI is creating the container for us. Clear perfect so I submit that few days before because I test all the labs and for me was around 18 minutes to have the job finish in your case the job the first job already finished and how much time it requires can you check So probably something similar, right?  
**Anderson Valerio da Silva:** 22  
**Danilo Castro:** Mais  
**Concepcion Diaz:** So okay perfect so this is the first way to do it. So we have this working and we are having an issue because also remember what I mentioned in the past is inside of vertex AI when we are running tensor board instance tensorbard instance are track under experiments.  
   
 

### 01:00:49 {#01:00:49}

   
**Concepcion Diaz:** So we are having a a bag now with the new version of workbench. So it's something that we will try to solve and we are able to show you before we finish the cort. So this is why the tensor instance is not working. So we see the first the first way to do it with prebild container.  
**Danilo Castro:** Sorry, could you back to the prevation why not working training part in experiment in the experiment?  
**Concepcion Diaz:** In my case, no. In my case is not safe in experiments. This is why in my case not working.  
**Danilo Castro:** All right.  
**Concepcion Diaz:** If I go to experiment tracking, if you look my request met store not found.  
**Danilo Castro:** Mhm. Got it. Yeah, I'm not there yet.  
**Concepcion Diaz:** when working fine automatically struck an experiment here and if you go inside of experiments to tensor instance you will have here also a tensor link to see all the graphs okay  
**Danilo Castro:** Yeah, the mine mine is still training yet. So, but I will try later.  
**Concepcion Diaz:** perfect so this is First way to do it. So what is the second way to do it with a custom container? So we have all the training code under this folder that is called taxifir and taxif we have the different under taxif sorry and trainer folder we have the init.p model.p and task.pi.  
   
 

### 01:02:36 {#01:02:36}

   
**Concepcion Diaz:** So when we are working with the custom mode, we want to packetize this code ourself in a container and this is exactly what we are doing here. To be able to do that first we need to create a docker file. So if we look at this docker file it's a super easy docker file. I specified the base image and I said copy all the code from this directory. Create this working directory inside of the container. And when you want to execute this code, you need to execute this code in Python environment and you need to go to trainer and you need to run tou that file. So we create this docker file. Once we have created this docker file we need to create the docker image and we need to put this docker image in our artifact registry. So if we go to artifact registry in the setup that we did the first day we already create a ripo here that is called ASL artifact ripo. So what we want to do is we want to push the container image that we will create with our code into our ripole. And remember that I mention to you that the convention that we use is in the name of the docker image that we want to create specify first as a prefix the location where you want to push it and then the name that you want to assign.  
   
 

### 01:04:12

   
**Concepcion Diaz:** So if I want to call it taxifair training container the image URI will be the location of the artifact registry sl the name that I want to assign to the image. So this is just to be able to authorize to push to artifact registry and with this command docker build I will build the container image with the docker file that I just create and with the name that I just defined. And when we have this I push that how with docker push directly I push that in our artifact registry. So if I run that now you will see how we start to create the container. So we create the container locally in this machine. But when this container is already created now we need to push this container into a our artifact registry. And as soon as we have this container already in the artifact registry now we are able to submit the training job but we don't need to specify any prebuilt container image because we already create the container ourself what we need to specify is which container image we want to use for this training job. So as soon as the container image finish and push to the registry we will be able to submit this second training job. Wow, it's taking to much time today.  
**Danilo Castro:** Indeed.  
**Concepcion Diaz:** So, it's all clear.  
**Danilo Castro:** Yeah. when you when you use in the prebild container when you use the the find packages what STK the Python STK was doing here is trying to find every dependence that you have in your Python and find a proper image already prebed image what what doing  
   
 

### 01:06:52 {#01:06:52}

   
**Concepcion Diaz:** No, no. This time packages is that we don't need to specify by hand the name of all the different files that need to package. It will go across all of them and put all of them.  
**Danilo Castro:** But there is no docker image in the first one. Python package.  
**Concepcion Diaz:** Exactly. Because because the docker image will be created by vertex AI. So this is why we need to specify when we submit the training job.  
**Danilo Castro:** All right. Mhm.  
**Concepcion Diaz:** training need specify the prev container that we want to use so it will use this base image and will create the container for us with the python distribution package. This is why we need to pass the location of the Google cloud storage backet where the distribution package exist but not the container because we don't create any container. In contrast in the second method because we create the container ourself and we put the container in the artifact registry we only need to specify where is the container.  
**Danilo Castro:** for me. Yeah.  
**Concepcion Diaz:** This is why I said that for me is better the second method the first method. Let's see if this is running yet. So now okay today is a strange day for me. Why? We are not recording the meeting so I can tell to you now I need to go to a meeting with the president of the government of Spain.  
   
 

### 01:08:39 {#01:08:39}

   
**Concepcion Diaz:** So I need to left early because I need to go with a lot of people from Google policy department blah blah blah blah blah blah. So now we continue teaching his part Alexander. So the part that is missing from this first block is hyper parameter tuning that don't worry because for sure I will cover that but I will cover after Alexander teach his part that will be images time series and text. Ok so today we will start now Alexander with his part let me see because this container already finish and now I am able to submit this new training job so if everything is working fine now under our custom jobs we need to have two different jobs so in my case the first one that I submit is already training but the second one is impending jet because the system is turning on the infradas is needed to create the training job so what is missing this part this hyper parameter tuning with vertex ai so don't worry because as I as I said this is something that will be cover for sure but now I will pass the B to Alexander that to explain image models. Okay, clear and I will see all of you again tomorrow.  
**Danilo Castro:** Ja. Ok. Good luck.  
**Concepcion Diaz:** Thank you very much. It's a strange meeting. I know.  
**Anderson Valerio da Silva:** Vai  
**Concepcion Diaz:** So, thank you very much.  
   
 

### 01:10:32 {#01:10:32}

   
**Oleksandr Saienko:** Ja. Great.  
**Danilo Castro:** Bye bye. Aí,  
**Felipe Barbosa Leite Fernandes:** Vaií.  
**Oleksandr Saienko:** Great. So today I'm gna start with a new topic which is models machine learning models for images for image recognition but before we start I want to double check that which version of workbench instance currently you have configured because there is a kind of weird issues with the recent version and to avoid this So just to check let me share my screen to to show that can you please open this tab which is workbench when you have currently you should have just one instance and what I want to check is the version so as you can see I number m54 and can you type in chat which current version do you have 134 okay then we we should be fine Because I found that 135 there is a issues with image rendering as always kind of dependency issue. Great then we should be good. So I would suggest maybe let's take a minutes break and I will start a new topic kind of from fresh page.  
**Danilo Castro:** Right. Right.  
**Oleksandr Saienko:** take in Let's start. Can you see my screen?  
   
 

### 01:18:46 {#01:18:46}

   
**Oleksandr Saienko:** All good. Yeah, that that's really cool topic. I really like image work with working with images and that's kind of remind me time when the first KL competition was related to images like dogs and cats and that in that time that was very hard to build a kind of good image classification model. Yeah. So, let's start with something simple and then we will go kind of more and more advanced stuff. So today I'm gna talk about kind of how to work with datet for image classification and then we will build simple linear model for image classification and then we will discuss why it's not really good idea to use linear model for image classification. Then we will discuss the how to make it better and we will we going to create a deep neural network for image classification and then I will kind of provide you more details about how to prevent overfeitting specifically for deep neural network and kind of dropout layer that's one of the popular technique. By the way, quick thumbs up. How many of you already working with image recognition models or maybe have such experience? Thumbs up, thumbs down if if no no such experience.  
   
 

### 01:20:44 {#01:20:44}

   
**Oleksandr Saienko:** Oh, so from what I see most of you already working with images. Cool. So let's imagine that you running post office and you have bunch of different mails envelopes and basically your task is machine learning model to recognize handing digits. Yeah. And the first question let's say so the business kind of scenario is that you need to automate the process of recognizing handing digits basically to then read those zip codes and those mails to destination first question what should be our start point to build machine learning Any kind of ideas on this where we should start?  
**Danilo Castro:** organizing a dataset.  
**Anderson Valerio da Silva:** M.  
**Oleksandr Saienko:** Oh yeah, exactly. So for this purpose we can use supervised machine learning. Yeah. And to build a model we need to train kind of train data first. And we are lucky because tensor flow already mentioned contains build in several data sets that is just amazing in terms of create kind of models to play with and that's kind of quite popular data sets and one of them is datet which contains in digits and actually kind of split into a train train and test part which is pretty cool.  
   
 

### 01:22:53 {#01:22:53}

   
**Oleksandr Saienko:** We don't actually need to kind of deal with data preparation. It's already built in. Yeah. And that's what it looks like. So each digit is just 28 by 28 pixel which is actually quite small uh for kind of in terms of modern uh cameras on on phones etc. So it's pretty small picture but it's enough to recognize the digit. Ja and first question is that okay we have training data set what kind of problem machine learning problem we are dealing with remember that we have regression classification multicass multilabel just to make the same page.  
**Matheus Barbosa:** Multilabel Mulass  
**Oleksandr Saienko:** So yes multi so there is a difference kind of quite common kind of question so multiass means that all of your classes are mutually  
**Anderson Valerio da Silva:** Class.  
**Oleksandr Saienko:** exclusive it means that if you have one class there is no chance to kind multilabel when you can kind of deal with several objects in your picture like not only one cat but also dog and maybe other objects and in that case you can detect several classes and that's a multilabel but for our use case specifically we are working with just a single class per and more thanes multi sout classes expecting scenario yeah 10 classes from zer to n so we have 10 handwriting digit So just to start with we have our image that is basically probably it's too early.  
   
 

### 01:25:42 {#01:25:42}

   
**Oleksandr Saienko:** Another question what if our model someh need to provide us information there is a prediction but actually not sure that's how confident that kind of prediction is how to deal with that so our kind of confidence remember with there is a way that model will provide us not only kind of final class  
**Danilo Castro:** the confidence. Ja.  
**Oleksandr Saienko:** but also kind of distribution across all of the kind of classes for probability per each class and for this specific scenario when all of the classes mutually exclusive what kind of function we can use here as a kind of final layer of our network to soft max exactly sig is not working here because for binary classification and that's a soft max  
**Anderson Valerio da Silva:** Soft max.  
**Oleksandr Saienko:** exactly so basically our sorry input values can be just the floating point numbers per each class but soft max function kind of transform it in a way that all of this output values the total sum of those kind of values per class will su exact one and we can say that it's kind of confidence level or probability for such label and in that way that's actually example of wrong prediction but Just again to rec up what we already learned. Yeah, let's say we have input image here and that's a output of our model output of soft max function and output saying okay there is a 70% of confidence that that's a six.  
   
 

### 01:28:30 {#01:28:30}

   
**Oleksandr Saienko:** Yeah, but actually in this specific scenario as you can see more looks like a five and we can say that oh that's a wrong prediction and real one real label is five but just a 3% of confidence and to kind of evaluate our we can use for final evaluation of the model but during model training so what will be the best way to deal with this kind of situation when we have false predictions how to penalize or how to make our kind of sensitive for those missed kind of predictions or even another scenario by the way to make it more clear that let's assume that we have a six here six and six that's our prediction and output of this model just 70% so model is really and in another iteration we say that okay the confidence is 90% yeah so we need to measure this somehow to adjust our weights so we need to choose better proper loss function and as we already learned there is crossy function and key if predictions are really wrong model output is not corresponding the output label that we are expecting and if confidence score is quite high for this wrong prediction we need to penalize model more if quite small we shouldn't kind of penal to much that's why we are using this kind of cross entropy la which is uses logarithmic function to kind of make this dependency so from in this function we have actual probabilities which is just one hot encoded Because here is our label have six.  
   
 

### 01:31:27 {#01:31:27}

   
**Oleksandr Saienko:** So probability is 100% because that's our label. For all other digits we have zero and that's our probability distribution from our model. So in that way we can take this kind of probability from our prediction and use this formula to get cross entropy loss that's pretty easy. That's just more like a recup. Any questions on this? All good. Great. So then let's jump on a notebook. So let me find the exact one. Y can you see my screen? All good. Sometimes screen sharing is I also have this issue. So let's open our workbench. You should be see folder named image models. And now what I suggest is to start with lab. itself. So you can choose one linearn lab open there is to do sections here for example here we have a do section and what I would suggest to make it kind of more efficient to memorize and all of the first just try to implement this to do function yourself so in that case we need to implement linear model and to to provide you more details on what exactly we will implement in this notebook Just let me go back to slides.  
   
 

### 01:34:13 {#01:34:13}

   
**Oleksandr Saienko:** So that's exactly a case for our post office. We need to use input image which is 28 by 28 pixels. learn this kind of den network the input for this network should be a one dimensional vector so we need to add a transformation with that will take our 2D image dimensional vector and transform it into one dimensional vector of 784 pixels. Ok just to recap what kind of layer tenser flow layer or better to say carus layer because it's more like abstract we can use to to create this kind of transformation from two dimensional tor to one dimensional tensor.  
**Anderson Valerio da Silva:** FL need 28 plus  
**Oleksandr Saienko:** Exactly. So we need to kind of make it all of this rows kind of take one row line up with the previous row and etc etc and that way we can get this one dimensional vector and our first model will be a linear model. It's pretty it's just regression sorry linear model kind of regression only difference that our output function will be a soft max that will basically convert this output vector which is logits into a kind of probabilities vector. So the question is that okay how many parameters on this model we are expecting if this fully connected layer fully connected network  
   
 

### 01:36:49 {#01:36:49}

   
**Anderson Valerio da Silva:** How many parameters for what?  
**Oleksandr Saienko:** Sorry model so for this specific linear model we have weights and biases how many weights do we have and how many do we have here  
**Anderson Valerio da Silva:** How many parameters for what?  
**Oleksandr Saienko:** we are expecting 784 inputs and 10 classes as an output. So that will be because each our input pixel will be connected for with each output.  
**Anderson Valerio da Silva:** It's the com. Yeah, you need to multiply.  
**Oleksandr Saienko:** Yeah.  
**Danilo Castro:** Yeah.  
**Oleksandr Saienko:** So it will be 74 times 10 zer so it will be more than six sorry 7 k weights but also what about biases  
**Danilo Castro:** 84 times. 10  
**Oleksandr Saienko:** yeah it's just 10 because bias it's just additional kind of value for each input. So in total that will be seven 8 zero. I have a new device. I will try to use it but it's will take the time. Great. So just a quick recap on what we already learned. Yeah. So that's a utility method.  
   
 

### 01:38:40 {#01:38:40}

   
**Oleksandr Saienko:** That's kind of just utility method that will help you to load the data set is built in. Yeah, it's already split on train data and validation data only tricky part that for validation data it it's actually it might be confusion here because to simplify this specific exercise we currently assuming that our test data will be used as a validation data which is kind of simplification add training fs and that you will get kind of test data but we will use it as a validation data just to simplify our process and as you remember to train a model we need to use modelfit we need to pass our train data validation data number epox and number of steps per epoc that's kind of hyper parameters that we just we can play with those parameters but that's more like experiment and there is a part when we are kind of need to save our model which with expected format yeah just to make a kind of snapshot And by the way I'm not sure here and that's basically our model so we will use sequential API here and our first step of course we need to flatten our input two dimensional array first. Then we will use dance layer and the question is what the activation function in case if we are not kind of specifying any activation function explicitly.  
   
 

### 01:41:13 {#01:41:13}

   
**Oleksandr Saienko:** So for and the key idea of dense layer the tricky part that if you are not specifying any activation function at all it will use just linear function and kind of but in theory that's even not a neural network it's more like a linear model there is no any kind of nonlinear function here at all and our goal for now is just to check what the result we will have in  
**Danilo Castro:** Ja.  
**Oleksandr Saienko:** this kind of scenario. Of course you can say that linear models that's not something that should be good for image models. Yeah. iss more will kind of step byep so after this dense layer we need to apply soft max function yeah so just to rec up dance layer by default uses just linear function actually there is no activation function at all so you need to explicitly specify activation function if you want to add this activation function and of course the soft max our output layer then in this helper method that should kind of build this architecture for us we need to use model compile to specify model optimer our loss function and our matric just to check validation on validation step and that's something that you need to implement in lab notebook because for my experience it's it's much more efficient when you try to implement something yourself and Even if you don't remember some maybe syntax or specific names, you can open the second notebook with a solution in this kind of separate tab.  
   
 

### 01:43:44 {#01:43:44}

   
**Oleksandr Saienko:** Yeah. And then sometimes maybe take a quick look but in any case will be better to implement yourself that it's much more efficient to memorize all of this stuff in that way. Great. What next do we need to know is our load datet method? Yeah. So as I already discussed we need to use build in datet data set there is two parts. So it's the output of this data set will be basically a tle of tles. So there is a first tle which contains first element as a our images itself as a two dimensional arrays and corresponding labels and the second tle again the first element of this tle is test images set and corresponding labels. Yeah. And here we just need to depend our input attribute just to assign x and y from training part or from test part. Yeah. So that's just a condition depend on our input attribute and also remember that we have a two kind of function that is cross entropy loss and cross entropy spars and for this specific scenario we will use just cross entropy laws but it required that labels SL modelation algorithm is expecting not just a single label because in our training data set we will have will have labels like this just a number but we need to transform it into a vector with corresponding FL kind of probability on specific position and that's why we have this transformation to categorical.  
   
 

### 01:46:28 {#01:46:28}

   
**Oleksandr Saienko:** So we have number of classes and that's our input labels. So now we need to transform it to using a TF data set that you already familiar from our premous sections. Next question why we need this transformation here? Let's start with this one first. So when we are using dataset map and we have some kind of function here. Any ideas what what that's kind of the purpose of this transformation? Remember that our original image is gray scale image and it's 8 bit per pixel and each kind of 8 bit pixel value is from to 255\. Yeah. But to make our model kind of more efficient in terms of optimization algorithm, that will be really great to scale those values into a range from zer to one. It's kind of mean max normalization. Yeah, because normalization there is also a bit of confusion here because normalization kind of white term.  
**Danilo Castro:** Ja.  
**Oleksandr Saienko:** Sometimes we can say normalization more like a standardization to convert our values in a form that we are expecting as a mean is one and standard deviation. But here I'm talking about min max normalization.  
   
 

### 01:48:43 {#01:48:43}

   
**Oleksandr Saienko:** It's more like a scaling. So we need to scale range zero to 225 into a range from zero to one and that's exact function that you need to implement in your notebook. Yeah. So let's try to start with this notebook first. Again, if you have any questions, feel free to ping me and will maybe discuss something more because a variety of different topics that we can discuss here. In case if you kind of not comfortable maybe with syntax or with the slayer names just open solution notebook in the separate tab suggest to in any case try to implement all of the code yourself with two do sections. Let me jump on the notebook.  
**Danilo Castro:** Right.  
**Oleksandr Saienko:** Ja. So first that will be a great to explore the data set itself. So this error kind it's library dependencies related to KUDA which I don't have. So that's not an issue here. And as you can see we have input images 10 classes 28 by 28 sorry and the next step you can explore different for example image number let's say 25 so that's a image corresponding to element from data index 25 visualization by the way you can also take a look on the original which this one not looks good then we can we can set something like this yeah so now as you can see that's original values from zer to 225  
   
 

### 01:51:39 {#01:51:39}

   
**Oleksandr Saienko:** gray scale image. And here is the most interesting part. So here you need to implement your sequential model sequential linear model and then you need to implement scale function and all of the stuff related to one hot and coding scale how to the process your input put images to kind of apply scale function here and create data set. We already familiar with data set API so that should be right now. Then here we have a kind of tests. So if your code is valid then you should have a valid model. Oh yeah, I forgot that you also need to there is another to do here to specify training and evaluation data number of etc. Yeah, there is a tensor board actually maybe I I have an instance that should work with board so maybe I will show you later. And remember that we have this model checkpoint and bunch of tests. after you get all of the test cleared then we are done. So we have also evaluation it's more like to check your output results.  
**Danilo Castro:** Ok.  
**Oleksandr Saienko:** So you need to finalize all of this two just before extend to a linear model to deep model because that will be our next section.  
   
 

### 01:53:58 {#01:53:58}

   
**Oleksandr Saienko:** Yeah. Any questions so far?  
**Danilo Castro:** No. Question.  
**Oleksandr Saienko:** Great. So let's maybe take No. I saw thumbs down is no question.  
**Anderson Valerio da Silva:** It's  
**Oleksandr Saienko:** Ok great. So let's maybe take 15 minutes for this task and then we will discuss results. And that's basically pretty cool task. I really love the the way how then we can interpret our results. So I will set a timer. on background I will share timer.  
**Danilo Castro:** All Aí,  
**Oleksandr Saienko:** M. Let's continue. So please thumbs up if you already manag to pass all of the tests in this lab. Yeah. Question. Ja. That was a question or thumbs up.  
**Alexandre Neto:** No, just times  
**Oleksandr Saienko:** Ah ok. Ok any questions so far? All clear anys questions? So then let's explore our notebook and the results.  
   
 

### 02:10:51 {#02:10:51}

   
**Oleksandr Saienko:** Just try here is my notebook. So the most kind of interesting part is how to define the model. Yeah. Let me double. See screen all good and the easiest way is just to specify basically three layers flat then dense layer and need to specify number of classes output and apply soft max by the way you also run this models summary and the tricky part that if you specified your network in that way then it will show zero because there is no information for model in your architecture. input that's why model summary shows zer kind of if you want to explic your input data you can mention it on the flat itself or even better just to add additional input layer is just kind of input data explic data dimensional vector 28 by 28 after that you should see a proper numbers in model summary. output of the flatten layer is 784 zero parameters because we don't have any parameters here flatten is just a transformation there is no parameters then we have a dense layer and expected output shape is just a 10 and here is our number of parameters that we already defined number 7 840 plus 10es in total 78 50 yeah so that's the number of parameters that model will kind of optimize to tune your neural network and soft layer without any parameters by the way there is you see that there is a here  
   
 

### 02:14:07 {#02:14:07}

   
**Oleksandr Saienko:** non it's because it's a place holder for your bch size it's not really typical but if you want to specify bch size explicitly it doesn't really make much sense. But just to show you to provide you an idea it's it should be a second parameter in your input layer. So in that case you see that now we have 100 here. 100 just ach size not flexible because in that case you should use only this b size even in prediction time which is not really good so Sorry.  
**Danilo Castro:** Alexander, I think I think I think you I have question for that. I don't I don't know if if just what you explain or not. So the bad size like if I want to have lots of different amnists or whatever are different doc I don't know how to say that but there is a different 28 by 28 um  
**Oleksandr Saienko:** Ja. Угуm.  
**Danilo Castro:** elements so here we have like 100 characters 28 by 28 so the flat fl and you got the first time that that image by 28 image enters in that model they calculated everything for us but I can also do this by typing the way you're doing right now right so input layer 28 by 28 and say so you can specify FL  
   
 

### 02:16:08

   
**Oleksandr Saienko:** Ja.  
**Danilo Castro:** do that for you. That's right.  
**Oleksandr Saienko:** Exact. Yeah, exactly. So that's the way. So this is not mandatory. So it's kind of optional. So because during this model model build time it's not really important because it will get the real size of your input data. Ja during mod training time.  
**Danilo Castro:** Bas on the training.  
**Oleksandr Saienko:** So yes.  
**Danilo Castro:** So if the training is 100 so they got like flatten this to 100\. Yeah.  
**Oleksandr Saienko:** Yeah. So that's why the only problem that if you want to take a look on model summary then you will get this kind of empty data because you are you are not your model have no idea what's your data dimensions. Yeah, that's why if you need this yeah it's kind of just I showed the way how to specify this kind of explicitly.  
**Danilo Castro:** Ja.  
**Oleksandr Saienko:** That's that's not really aff on your model performance or that's just as a kind of it's more like a restriction I would say rather than Yeah.  
   
 

### 02:17:17 {#02:17:17}

   
**Danilo Castro:** Ja. Ja. Ja.  
**Oleksandr Saienko:** So that's the Yeah. Thank you. That's pretty good question. Yeah. So actually we don't need this input layer here. It's just more like a placeholder. Ok great. So then as you can see now we there is a method that is implemented to kind of fit your model. Yeah, model. Fit. We have two callbs here checkpoint that is just periodically dump all of your weights to a folder and tor board just to explore your charts and your model training process and let's take a quick look on the model training process. So we have 10 epochs and 100 steps per each epoch and actually as you can see so we have a training clause and sorry accuracy and validation accuracy and validation loss and actually it's pretty good. You see that it's almost 90% but it's not not good enough for our business case. Yeah. Because if you will kind of 10% chognize your digit in not correct way that will be totally destroy your mailing business because of you will kind of get the wrong address.  
   
 

### 02:19:15 {#02:19:15}

   
**Oleksandr Saienko:** need accuracy the key idea any Ja.  
**Matheus Barbosa:** It's I have a question about in in a greater scale. I mean if I wanted to to make a model that recognized words, would I train a model using images using letters or I would have to have a datet full of words instead?  
**Oleksandr Saienko:** Yeah.  
**Matheus Barbosa:** Can I extrapolate to other not viable?  
**Oleksandr Saienko:** Yeah. It's a pretty good question. So you talking about OCR optical character recognition system. So when there is more complex models that you are right to train such kind of models you need to provide kind of sentences because model itself will take it's much more complex just just multi class it's it will take actually I'm worked with this kind of area a lot so first you need to recognize area of your characters because sometimes you will get an image if it's let just picture on some random board or you will get a lot of empty space and first you need to get the area of the specific word or something and then another step you need to specific technique to kind siz finalement be search technique vocabulary all uns is a or for example but there is in our vocabulary there is that is matching some of this class there is a high chance that that's exact word rather than something that is not topic  
   
 

### 02:21:51

   
**Matheus Barbosa:** Mhm.  
**Oleksandr Saienko:** maybe will cover this bit more details later but you are right to train such kind of model you need to provide the whole kind of not a sentence but word let's say like word by word yeah great  
**Matheus Barbosa:** Thank Ja.  
**Oleksandr Saienko:** question thank you ok let's back to notebook. Okay. And here is very interesting stuff here. So also there is a code that you can plot your architecture kind of. You see that we have a flat we have 28 by 28 and probably you don't have maybe in your notebook but that's not really important. just visualization of the just to let you know that there is a way to kind of create such kind of cool picture and then put it into PowerPoint presentation. Great. So then we have this tests but the most interesting part actually it's a evaluation because here you can just take a look on the characters that is not properly recognized but the most important probably um I did with different color scheme but you should see pretty similar picture. So this one is really important because here you can define your digit for example let's let's start from one and there is a way how to visualize your weights actually that's a 2D map of weights that learn modess as ourights can positive or negative but it's more or less kind of distributed around zero.  
   
 

### 02:24:19 {#02:24:19}

   
**Oleksandr Saienko:** for example for digit we have a lot of kind of concentration of positive weights as a kind of this vertical line but there is a lot of kind of negative area weights outside this kind of vertical line so pry much works as a kind of mask amplifying signal in area which is most probable for your specific hand digit and in opposite just kind of add negative impact in areas which is not specific to this character so I would say that's May one of the benefit of such simple model easy explainable. So if you if you will go to zero for example yeah you see that zero is the same we have kind of mask that is showing that okay there is a area that we need to amplify and there is area that we need to kind of add negative value and that output after we apply this kind of all of this sum that will be something that help in that way we did opposite transformation we will got all of weights and just transform it in opposite way to to get such cool pictures yeah so for ex but for some digits so obvious for example seven So I will suggest to play with really interesting stuff. So once again that's a linear model and as you can see even simple linear mod we can get meaningfuls any question so far? All good.  
   
 

### 02:26:56 {#02:26:56}

   
**Oleksandr Saienko:** Then let's jump back to our presentation and let's try to find the way how to make our model better. Okay. Ok now let's try to discuss why we need actually deep neural networks. That's the the question and there is a very good playground. So I I would prefer to show kind of interactive demo then rather than explaining slides. So there is a pretty good interactive visualization. It's actually based on tensor flow tensorflow.gs. There is a framework that is under the hood using JavaScript. So you you even can open yourself as well. I will just share my screen and so let's try to recap a few moments and then get more it's actually very good way to get more intuition about how neural network works under the hood. So our model created actually use a linear activation function there is no activation function and that's a simple example visualization so we have just two input variables here x1 and x2 and they are kind of linearly increasing and that's the output so our goal is just to classify have data patterns like this one like more like this and like this and our simple linear model is there is no hidden layers here just two inputs and two weights yeah and in case linear separation linear model works pretty good very fast ideal solution I would say yeah but in case if our data pattern much more complex even this one yeah no no solution  
   
 

### 02:30:17 {#02:30:17}

   
**Oleksandr Saienko:** here no good solution or this one so as you can linear model not able to work with nonlinear patterns. So one of the I would say old school approach is to create features feature by using feature engineering we can apply kind of different nonlinear transformation to our input data. for example what if I will get take x1 and just use square of x1 that's additional feature kind of handcrafted feature. What if I will add the same feature for the second variable? Ja what then if I will create kind of multiply x1 by x2 ok what if i will take what cosine so one of the way is just to use very simple linear model but to create many different nonlinear features and as you can see now much better maybe not but at least this pattern works So now our model works much better. So by using manual feature engineering we are able to create feature that is kind of really helpful and as you can see in that case it's a weights yeah that is clearly showing that those two features so important that we can solve our problem to classify those classes mostly using those two features Another problem let's say the siral kind sir yeah that not really good so there is no such kind of feature that helps us a lot to solve the specific problem okay so how to deal with this let's discuss another option let's go back to sorry to all of the stuff.  
   
 

### 02:32:42 {#02:32:42}

   
**Oleksandr Saienko:** What if I will add more layers here? Yeah, maybe even more neurons for each layer, but that's not not actually neurons yet. What will happen here? Any ideas? Is this really helpful such kind of architecture?  
**Danilo Castro:** Let's see.  
**Oleksandr Saienko:** Not really. And the reason is our activation function is still and it doesn't matter how many layers they all line and the final result will be linear approximation.  
**Danilo Castro:** Still linear.  
**Oleksandr Saienko:** So this kind of network also can help.  
**Danilo Castro:** อ  
**Oleksandr Saienko:** And that's why we need activation function because we need to introduce kind of nonlinear transformation to make it work. So now we already learned that we have real which is I would say the most popular function. It's pretty simple. And then let's add a real for our linear function. As you can see it doesn't work. But if let's say add one layer for example four neurons let's see what happened now we are using activation function and now each neuron so for this problem it's still not network hidden layer and neurons able to solve this basically to show of course it will work for this as well because it's kind of linear separation let's try with this one oh and this one picture is pretty interesting you see hexagon  
   
 

### 02:35:13

   
**Oleksandr Saienko:** this hexagon and if we will explore picture activation kind of final map on each neuron you see that each neuron is basically under the hood combines those two values and separating some point but because we have number of neurons and each produces this kind of separation then after we we can combine everything together we will get kind of nonlinear separation which is pretty good. here engineering here now by neural network itself so this kind of intermediate neurons hidden layer neurons manag to find some features that in total in in final kind of layer able to after combination to make it much more smooth. But what about this which one?  
**Danilo Castro:** Alexander that one is not connected is because not contribut or just another layer just represented in the same like the blue dots one.  
**Oleksandr Saienko:** that yeah so for some reason there is so weights for this specific neuron is important you see that the output is actually contributing yeah and and the is  
**Danilo Castro:** Yeah.  
**Oleksandr Saienko:** even positive but because we have this nonline line linear input needel input function on some level to add you see that the is quite high  
**Danilo Castro:** Yeah.  
**Oleksandr Saienko:** it adjust those weights and bias to get this specific pattern this which is you see it's it's on edge actually that's why it's kind neon able to find some pretty simple actually linear feature because under the hood us nonlinear function it works like a thresold after linear combination of all of this outputs we we get such picture and that's pretty cool so we  
   
 

### 02:38:23 {#02:38:23}

   
**Oleksandr Saienko:** are able to catch this specific pattern more pattern as to find some approximation but it seems that the pattern is too complex here actually there is a kind of question so how many layers do we need how many neurons or each layer do we theorem that you can approximate any kind of function by using only one hidden layer but not really something that we need because to approximate any kind of function we need infinite number of neurons that's the first problem I for maybe we need maybe few but the key problem is that the way how it works it's not kind of extracting patterns it's memorizing your input data so hidden layer can work as a way to kind of memorize your data which is not really something that we are looking we want we want to kind of general our data but for this specific example let's add few let's say second hidden layer and add sorry add maybe few more neurons here something like this let's play with this stuff oh you see now we have much better result and we But here is the trick. The first layer you see that the here the pattern is linear all of this it's just a single line but from different angles kind of. But the next layer contains much more kind of sophisticated patterns here, here because each of this neuron able to combine outputs from prev layer in some specific nonlinear way and then by combining those patterns able catch those separation neural network to kind of feature engineer our input data under the hood and create such cool features so yeah you can think of this layers each layer kind of more and more complex feature engineering  
   
 

### 02:41:50 {#02:41:50}

   
**Oleksandr Saienko:** and of course you can say okay why we just can add as many hidden layers as possible there is of course limitation for this demo works even better. Yeah. And the pattern on last layer, you see almost the same pretty similar to our separation kind of space. Ok so that's pretty cool just visualize and play with this stuff I would recommend you to play with this to get more intuition and this way to learn how it works under the really helpful to understand those kind of dependenci so another point is that why it's not network number any ideas if we have kind of build such architecture and potentially we can work with simple data with simple patterns with complex pattern What will be the kind of problem with such I would say over over kill network?  
**Anderson Valerio da Silva:** Maybe because if I have many to simple data can be take over fitting.  
**Oleksandr Saienko:** Exactly. Yes, that's the exact problem because if your data actually is more or less kind of simple patterns but your network is very complex your network will just not let's say instead of generalize your data will catch all of the noise from your input data and memorize most of your data. and with new data it will work not the key reason overfeitting because to avoid overfeitting you should find the kind of optimal solution for for your network architecture but there is a way how to make it more easier because instead of tweaking kind overfeitting one hand and kind of create network  
   
 

### 02:45:12 {#02:45:12}

   
**Oleksandr Saienko:** able to catch your data patterns other hand that's pretty complex task as well so there is some pretty actually it's a set of different techniques but general idea we can regularation network network in case overfitting just simple idea but by the way there is another question is opposite if you training neural network but you see there is there is nofitting on training data data almost similar kind of score prediction is there any kind of signal that you should do something else here so that's the idea that I would say if you build a model and you start to train your model and it's not overfitting yet, then probably your model is not enough complex for your data. That's kind of opposite side of this game. Yeah. So, let's go back to our presentation. Yeah. So that's already learned that okay complex features not easy to catch those patterns by using linear transformation that we need to nonlinear kind of stuff. Of course we can feature engineer some of this kind of unswl swirl but that's not a good case that's why we need or other activation function sorry I just missed ok yeah and basically as many hidden layers you're adding as much much more complex patterns our try to create a deep neural network for our input data so let me jump on oh before that sorry i forgot last things drop layer so how to deal with overfitting and very simple So  
   
 

### 02:48:05 {#02:48:05}

   
**Oleksandr Saienko:** problem with overfeitting that your network basically can memorize all of your data including your noise and you will get pretty good result on training data set but bad result let's say much more let's say on your validation or your test data because network can memorize and there is a proof regularization of kind of quiz so we have l1 l2 regularization for linear models but for specifically for neural network dropout is the most popular technique for this so drop out pretty simple idea let's on training step units on next training step other unit so we just randomly kind of switching off neurons but on the next step that will be at different neurons addation process you can there is a kind of pretty similar how ensemble models works like random force you have let's say collection of weak classifiers but then you are combining results of those classifi and you get better model it's a bit pretty similar so you can treat this kind of network as a set of different networks which that is sharing sharing part of the weights most of the weights but and there is also a lot of kind of a lot of confusion about this method itself first that drop out is only during mod training during model inference there is a technique that adjust weights to make it kind of work for inference so the idea is that for inference time when you basically trying to use your model to predict on new dat you need to keep all of your neurons active Actually all of the frameworks doing this under the hood just a few parameters but just good to know.  
   
 

### 02:51:03 {#02:51:03}

   
**Oleksandr Saienko:** So it's just for model training and we are lucky because you don't need to kind of implement all of the stuff. All you need is to add layer and specify dropout rate. It's basically probability certain it's kind of percent of neurons that will be switched off during model training but on each step that will be a different part of neurons and there is a picture from original paper. the name of this paper drop out simple way to prevent overfitting and that's kind of pretty cool result with drop out so I would say the key point here from my kind of more experience is that of course you can build model without dropout and at some point this model will be even less neurons and will be bit s kind May a bit faster because drop out kind of redundancy to your network but in terms of how even in terms of outputs the log loss etc with drop out you can get much better results than just without dropout layers but the network layers even less expensive but that's not important use drop out that's golden rule ok great so let's jump back to our  
**Danilo Castro:** This is the one that we already did,  
**Oleksandr Saienko:** Yeah, yeah, we just Yeah, that's I tried to enable Torer board. Unfortunately not today.  
   
 

### 02:53:21 {#02:53:21}

   
**Oleksandr Saienko:** I will try to fix this and show you later. So, can you see my screen? All good. Yeah. All good. Looks good. So now our next section is extend a linear model to deep model. And as I mentioned before we need to add hidden layers and we need to specify activation function and also we need to add dropout layer. Actually it's up to you. You can experiment to kind of practice to experiment with different number of layers, number of neurons, etc. So here we manage to kind of create network with two layers one dropout layer but as you can see our input layer is the same our output layer is the same. It's also soft max and dance layer also.  
**Danilo Castro:** But we just 64 instead of not just prev now got 64 make it more complex and  
**Oleksandr Saienko:** Ja. Ja. Ja. Right. But now we have Let me jump to this picture.  
**Danilo Castro:** use drop out  
**Oleksandr Saienko:** Yeah.  
   
 

### 02:54:50

   
**Oleksandr Saienko:** So now we added the hidden layers. Just let me find specific picture. So that's our goal for this lab. So our input vector the same 784 but now we can add as many hidden layers as we want. Yeah, just to experiment with and you can specify different number of neurons. You can increase decrease it.  
**Danilo Castro:** Ja.  
**Oleksandr Saienko:** In our case I I just added two layers but another important that don't forget to add activation function real otherwise it doesn't make sense because without activation function linear transformation  
**Danilo Castro:** Ja. Ja.  
**Oleksandr Saienko:** Great great let's back to our So it's this.  
**Danilo Castro:** And if and if I want to add board  
**Oleksandr Saienko:** So I I can send you okay yeah there is a build in actually you can try to run this one I just will send in our chat you can just create a  
**Danilo Castro:** А  
**Oleksandr Saienko:** cell is it ok so in a cell just need to x tor board there is an extension and then and then and then run this command in the next cell. There is no guarantee that it will work because in my case I will configure it probably will show later because in my case I get error know maybe this time that will work yeah it's it's separate service and there is a kind of wpper around the tenser board for notebooks but it seems broke.  
   
 

### 02:57:35 {#02:57:35}

   
**Oleksandr Saienko:** Yep. So let's jump on the lob. Again I would recommend you to start with implementation uh just to implement it yourself. Is it yeah so there is no to do here just then try to run it maybe you can experiment with different number of layers but another problem with lay with huge number of layers that your training process will slow I need to run it from scratch. Again, if you want to visualize the architecture, in that case without specifying input layer just let me find Yeah. So you see that without specifying input layer you will get this kind of empty summary. So if you want to visualize network summary you can just add I can put it in the chat just layer to just place holder just to specify dimensions of your input data. And ok there is a model training process going here. So let's make maybe another 15 minutes break. Yeah. And then we will jump on another topic. Let's try to play with different layers and maybe if you have any kind of questions we can discuss this. But now you should see that the results the accuracy and the loss.  
   
 

### 03:00:09 {#03:00:09}

   
**Oleksandr Saienko:** So it's almost 97% in my case which is pretty good. Yeah. So it's significant improvement. Yeah, because now our model able to catch nonlinear patterns in your input data. So 15 minutes break and then we will continue set this any question so far? All good. Great. Let's continue in 15 minutes. Great. Let's continue. Any question so far? Great. So our next kind of step is to create something more complex and basic introduction to convolutional neural networks. So next section is overview of convolutional neural network the kind of historical reasons why they appeared. Then we will deep dive into convolution operation itself explore different parameters and then we will discuss pulling layers and as a final step as always we will try to implement this stuff ourself. Yeah. So let's start with the the problem. Yeah. So as you already see that we can basically create image models even without convolution just using deep layers kind of just using kind of full connected layers.  
   
 

### 03:17:59 {#03:17:59}

   
**Oleksandr Saienko:** It's even worked not not as good as expected I would say but it works. The key problem here is that if let's say we have a image 3k let's say pictures or for example megapixel resolution it's like typical resolution picture taken from smartphone it's actually 3 264 for example 2 and also we have a three channel for colors RGBL 24 million of input vector size and if we want to classify 100 classes that will be 2.3 billion weights. So that's the first problem that work with such dense networks fully connected layers require a lot of weights and it's it's slow training slow inference it's slow resource a lot of resources another I would say it's a key issue is that Okay, let's take a look on this picture. We have a cat here. Yeah. And we have bunch of surrounding space which is doesn't contain any useful information for us because if we want to classify our object like cat and dog for example classification problem in such kind of fully connected network. each pixel in that case individual input for this network and actually even in this picture we have like most of pixels contain any information about our object so it's very unefficient in terms of using our input image data second problem Ok if created our model in that case this kind of model extremely sensitive to any kind of  
   
 

### 03:20:37 {#03:20:37}

   
**Oleksandr Saienko:** shift even if you shift your image for few pixels your performance will decrease dramatically because you are treating each pixel individually and this picture not able to kind So recognize the same even the same picture for few pixels that's obvious problem and it appears that for such kind of image classification object detection it's much more important on how pixels are placed near to each other than rather than where they are located. on on which part of this image and the first approach that was kind of historically appeared is that okay instead of using pixels as a kind of input features let's try to create a features manually and there is a bunch of different filters like car filters, filters. The idea is that you just can take part of the image, it's kind of sliding window that we will detect some specific parts of the image. created filter that can detect I don't know vertical lines horizontal lines dots maybe different other stuff and in this kind of first approach was that ok let's create all of this hard filters manually and then use those output of those filters as a features to our fully connected layer deep neural network. approach actually was pretty popular before 2012 but then the first kind of that was very famous competition I forgot imagine I don't remember exact name but exact this year first kind of automated machine learning mod all of intermediate features was created not by human but learned by data  
   
 

### 03:23:12 {#03:23:12}

   
**Apresentação de Oleksandr Saienko:** Eu sei  
**Oleksandr Saienko:** by using convolutional neural network and basically it contains two parts second part that we already exactly network created we have output which contains the soft max layer which kind of output just the probabilities of per class and we have let's say few fully connected layers just a flat kind of network but all of this feature engineering part that's something new and that's exactly the kind of innovative approach that was introduced by using convolutional convolutional neural networks. So before that was a manual feature engineering but now it's a part of neural network. So to start with let's recup or explore what is the convolution itself. pretty simple idea that it's basically operation that takes part of image. In that case just three by pixels of input image and apply a convolutional filter. So it's a transformation basically it's a dot product. mathematical product but using different kernels so filters itself learned by neural network that's the key idea by using different kernels we can extract different features from our input image and basically what we are doing Here we just done moving this window across the image pixels and as a result we will get output kind of picture.  
   
 

### 03:25:56 {#03:25:56}

   
**Oleksandr Saienko:** not really a picture just layer two dimensional vector let's say and each pixel on this vector will be kind of information about what kind of what the level of this specific feature detected in this area. If it's let say line then this and our filter also able to detect lines kind of this value will be high and the number of filters also can be different it can be 16 maybe 64 etc so it it's a bit kind of complex picture. currently we just working with over simpimplified kind of version the convolution operation itself what does it mean yeah so each pixel on this 3 by3 input matrix so we can treat it as a matrix element uh we just need to multiply it by corresponding element in our filter min 0 by one by one and then sum all of this results and that's our result any questions so far looks pretty Simple. Yeah, right.  
**Danilo Castro:** kinds of it's like taking an average of things that matricial matrix average of everything Yeah.  
**Oleksandr Saienko:** It really depends on your filter because like one of the corner case let's say just to provide you more intuition let's assume that all of the values all of the values in this filter is just one one one what the value we will have It's multiplied by number of elements.  
   
 

### 03:28:28 {#03:28:28}

   
**Anderson Valerio da Silva:** the same matrix.  
**Danilo Castro:** Ja.  
**Oleksandr Saienko:** idea if all of here we take a sum of all of those elements because each input element we will multiply by one and they take a sum yeah and then so then normal output of such image will work like bluring because value of pixel will be affected by value of each surrounding pixel will and then we can get so after normalization of final result we will get kind of blured image which is not something that we are expecting because we want to detect the feature but even this blurring can provide us useful information about how let's say about pixel in how pixel level on this area opposite example if we will use for example here it will be one and all of the surrounding pixels will be minus one that's basically very good way to show you using notebook because that's I really like to show kind of real life examples rather slides. Let's just jump up to our notebook. Yeah. So we have a notebook which is called two amist CNN and the very beginning of this example. So what you can see here we have input data set exact same and you can choose different image in that case can use zero for example and here I'm just manually created a two filters.  
   
 

### 03:31:15

   
**Oleksandr Saienko:** It's basically this har filters. As you can see just contain like one column of negative numbers then column zero and one colum of positive numbers but if I then apply this kind of filter so this filter just to provide kind of analy this exact matrix is corresponding to this filter and our input image corresponding to our yeah so to our input image just let me check it okay yeah and let's take a quick look on the result so there is a first kernel and the second kernel and then try to visualiz output after such convolution so you see that we have kind of a picture that is showing different edges but zero is not really good example I really like this for number oh yeah that's a good example we have an input image applying those two and we have two images have on the horizontal detector we detected vertical line vertical line. So by using this specific transformation with a corresponding filter we're able to amplify areas where our pixels kind of in a row and or all other pixels for example this horizontal line is not it's just a little bit upper level but the second filter as you can see is vertical ages where able to detect vertical age here and horizontal ages not so important. So that's the key idea of this filters.  
   
 

### 03:34:09 {#03:34:09}

   
**Oleksandr Saienko:** So as I showed just discussed bluring. Yeah. If I will add instead of say just using one one kernel you see here so here original image and here is output of filter blur image. So by using different kernels I can kind of catch different patterns on my picture. That's the key idea of this filters. Does it make sense? Ja. Great. Okay, let's jump to our presentation. and the h as you can see it's pretty simple mass just multiplying corresponding elements and then just taking some sorry so here is the exact explanation so first we just sliding around the image. output image of convoluted features from this operation. So all of those elements we just multiplying each other and that's our result. So one by one one by 0 zero here another one zer so we have three elements three as a output value yeah and that's as an example that's a architecture of first one of the first kind ofvolut networks alnet and to provide you moreails this network used this convolution layer and filters kernal size is 11 by 11 which is actually quite high today most the most popular kernel size is 3 by3 But that's not only single such layer.  
   
 

### 03:37:22 {#03:37:22}

   
**Oleksandr Saienko:** There is also max pulling layer which we will take into kind of bit later but there is another convolutional layer. So the idea is that we need to combine number of this kind of convolutional layers. So output of this layer here is output and then we need to apply another set of the similar transformation using other kerns. Let me find there is a pretty cool picture. Yeah. So let's assume that we have image as a input and we have one filter that is for example can detect edges and another filter can detect brightness on this specific area and just the two filters but in real networks we have 16 46 like and all of those filter values training process automated feature engineering for images and that's why for for such kind of models that works with images and then we will take more take a look on how to use this kind of models for time series and then pretty similar ideas even for text. This kind of kernel requires a lot of multiplication mathematical operation and then for such kind of operation it's much more efficient to use GPUs TPUs that can execute this in a parallel. Yeah. And that's an example of applying this filter to original image.  
   
 

### 03:39:38 {#03:39:38}

   
**Oleksandr Saienko:** So we can detect horizontal edges, we can detect vertical edges. So by using two filters then we can create kind of feature map. So yeah, probably that's a good explanation on the output. Ja. So it's kind of map of extracted features that we are able to detect during kind of scanning our input image and we will get number of feature maps. kernels will output feature maps that's pretty good analogy and just to provide you more high level overview so first convolutional layer able features if like by different lines like horizontal lines lines from different angles kind of stuff next layer pretty similar on demo that I showed next layer able to combine those lines into a more complex pattern so we can extract this kind of texture more comple on kind last layer there is even a lot of different investigation that you can find for example if this network was trained animal images you can find image kind of part of tail or or even eye or some parts of animals let's say and the idea is that by combining there is a quiz all of the stuff in our output layer fully connected layer it will be much more efficient detection and for classification of your images let me Yeah, sorry to much details on this stuff.  
   
 

### 03:42:20 {#03:42:20}

   
**Oleksandr Saienko:** Any questions so far? Because we need to add bit more details around all other parts and then we can combine all of this together.  
**Apresentação de Oleksandr Saienko:** Er  
**Oleksandr Saienko:** Sounds good. Any questions so far? Ok, great. There is a set of parameters for example here is our original image and as you can see if we are using 3 by3 kern we will lose some part kind of of pixel because we can't move originally our kernel out of the picture. That's why one of the technique is padding. So we just can add another kind of layer additional not layer additional kind of border for your picture and then for the purpose that we can get output feature map in the same size of your original picture. parameter specify this on your size. So by using tensor flow or car you can use this con 2D layer which is basically contain set of parameters number of filters. So it that's a number of this kernels to extract your features kernel size. So if you will use just three it will automatically take this into account like 3 by th but originally you can you need to provide a tle like three something like this ping is the same.  
   
 

### 03:44:33 {#03:44:33}

   
**Oleksandr Saienko:** it means your output should be the same as your image input and input input shape like number of b size height weight and number of channels so it's your input image parameters another hyper parameter it's a stright so it's a step that you are using when you are moving over step one pixel just number of pixels that we can you can use different stripes also hyper parameter and that's pretty cool visualization so here as you can see we have input picture and let's say that we have input channel in that case it can picture that contains red green blue colors and here is the tricky part because there is a lot of confusion around how kernel is works because previously we worked with kind of over simplified visualization but actually your kernel is not just a 3 by3 it's just it also contains number of channels because your kernel if your input image sorry if your input image contains three channels like red green blue then your kernel also should contain three channels and this actually three channels can contain different numbers so it's not 3 by3 3 by channel. So as you can see we have two outputs. So we have two kernels one kernel with three channels. Second kernel with three channels and that's two outputs.  
   
 

### 03:46:53 {#03:46:53}

   
**Oleksandr Saienko:** And the way how is needs to be combined, it also will be a tensor just a single tensor with different number of layers. So we have one then second probably better to visualize this on the picture. Ok. probably don't have much time on this. I will show better visualization during our next session. Ok. So we have few more minutes I would su jump on notebook. So next notebook is image models minist CNN lab. That's just already showed and basically your goal is to implement simple convolutional neural network. So as you can see we have convolution 2D also we have max pulling probably let me provide you just simple idea around pulling it's not really it's very easy to explain but it's not really easy to understand the purpose of pulling So that's an output of your feature map. it's output of your convolution operation and instead of using output as we can reduce dimensionality in that case we are reducing by 75% and the way here we are doing we just also using kind of window and with in that case we are using max pulling so we are taking maximum element from this window and using it as a output element for corresponding output.  
   
 

### 03:49:23 {#03:49:23}

   
**Oleksandr Saienko:** So max pulling filter is like a dimensionality reduction transformation main purpose just reduce number of dimensions there is even paper named ok max plling shouldn't work but it works something like this so it's not obvious why we just can use maximum element it works but you can treat it as feature in specific area will much more important related to some other features and we can take only value of this feature as a next step something like this probably it's over simplified but I guess you got the idea. Any questions so far? Great. So tomorrow we will start with this notebook. So here you need to implement this kind of network by combining convolutional layer. So you can see we have 16 different kernals with 3 by3 size and currently we have just one channel because we have gray scale picture and by the way the output of convolution layer also can be with activation function in our case it's rel padding input shape and all of the stuff so that's first convolutional layer then we can reduce dimensional layerly convolut layer again max ping layer again so that's exact way how to create this more and more and more complex features and finally as you can see we it's pretty simple network that we built in our first lecture is just a flatten dance layer layer in that soft max layer not separate transformation just part of layer but the same in that case if you create something like this and then just  
   
 

### 03:51:58 {#03:51:58}

   
**Oleksandr Saienko:** so it it's the same as in that case this layer will be linear and then soft marks it's a separate But in the end of the the same architecture. Okay. Great. Any questions so far? Any sorts ideas? Maybe other questions? I'm just curious and from what I see a lot of you already working with images. What kind of kind of domain area is just regression classification something more complex like object detection or what kind of models are you working with? Anyone can share a bit? Maybe I can share more insights for my experience. Any questions? Any sorts or just experimentation with images?  
**Silvia Claudino Martins Gomes:** I worked with classification but it's a long time ago many things and then I work with yol.  
**Herbert Muraro:** Ah.  
**Oleksandr Saienko:** Yol. Aha.  
**Silvia Claudino Martins Gomes:** Ja.  
**Oleksandr Saienko:** For object detection mostly. Good to know. Do you have a by the way that's maybe too early but we will have a project in the end of this course if you have any kind of idea already that will be great to share because in that case I can maybe adjust add some more interesting cases relevant to your projects.  
   
 

### 03:54:33 {#03:54:33}

   
**Herbert Muraro:** I don't you guys can hear me.  
**Oleksandr Saienko:** Ja.  
**Herbert Muraro:** Yeah. Okay.  
**Oleksandr Saienko:** Ja. Ja, ja, ja.  
**Herbert Muraro:** Well, on our team here we use um several tools but not specifically using image in machine learning on on on image specifically but obviously we use let's say prepared tools like um document OCRs and and things like  
**Oleksandr Saienko:** Угу.  
**Herbert Muraro:** that. our cases here as we treat a lot of documents and we treat a lot of information that comes from from processes related to to medical processes. So these are more related to document, interpretation document, reading document.  
**Oleksandr Saienko:** Угуm.  
**Herbert Muraro:** So this is what we use more but obviously uh we do have other software providers that provide tools to detect face uh leaving face and things like that. So these are interesting things that that we could explore and I have explored in the past the use of ML for fingerprints and to detect the the details of the fingerprints and create layers and etc. So this is basically what I know more about the the image part for Mãe,  
**Oleksandr Saienko:** M good. Thank you. Thank you for such insights. That's interesting. So probably actually we even have some LA related to object detection. So if it's relevant I can share more because besides yolo there is a bunch of other models for object detection and nowadays you can easily use vlm which is there is a large language model and there is another visual language model and basically the cool uh part that you can add your image and just ask a question.  
**Herbert Muraro:** M. Mhm.  
**Oleksandr Saienko:** Okay. What's in this picture and Yeah. Or we will take a look on this later but there is a also we are moving kind of in iterative way. So great. So that's all from my side for today. Thank you very much for your attention and engagement.  
**Alexandre Neto:** Thank  
   
 

### A transcrição foi encerrada após 04:09:30

*Esta transcrição editável foi gerada por computador e pode conter erros. As pessoas também podem alterar o texto depois que ele for criado.*