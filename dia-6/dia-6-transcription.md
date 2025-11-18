# 📝 Anotações

17 de nov. de 2025

## Sul America: Google Cloud Advanced Solutions Lab for AI/ML

Convidados [Concepcion Diaz](mailto:condiaz@google.com) [Oleksandr Saienko](mailto:osaienko@google.com) [ASL Operations](mailto:asl-operations@google.com) [Danilo Jose de Castro Junior](mailto:danilo.junior@sulamerica.com.br) [Fabio Andreotti](mailto:fandreotti@google.com) [alexandre.neto@sulamerica.com.br](mailto:alexandre.neto@sulamerica.com.br) [allan.barbosa@sulamerica.com.br](mailto:allan.barbosa@sulamerica.com.br) [anderson.valerio@sulamerica.com.br](mailto:anderson.valerio@sulamerica.com.br) [felipe.barbosa@sulamerica.com.br](mailto:felipe.barbosa@sulamerica.com.br) [luan.jesus@sulamerica.com.br](mailto:luan.jesus@sulamerica.com.br) [Matheus Azevedo Barbosa](mailto:matheus.barbosa@sulamerica.com.br) [rodrigo.perlin@sulamerica.com.br](mailto:rodrigo.perlin@sulamerica.com.br) [silvia.gomes@sulamerica.com.br](mailto:silvia.gomes@sulamerica.com.br) [pedro.abrantes@sulamerica.com.br](mailto:pedro.abrantes@sulamerica.com.br) [Sulamerica | ASL | \[v AMER - 25 - 003\]](mailto:vamer.25.003@asl.apps-eval.com) [herbert.murano@sulamerica.com.br](mailto:herbert.murano@sulamerica.com.br) ~~[Wanja Hvorov](mailto:wanjah@google.com)~~ ~~[Daniela Kwaks](mailto:dkwaks@google.com)~~ ~~[Miriam Ramos](mailto:miriamramos@google.com)~~ ~~[Hercules Guidone Junior](mailto:hercules.guidone@sulamerica.com.br)~~

Anexos [Sul America: Google Cloud Advanced Solutions Lab for AI/ML](https://www.google.com/calendar/event?eid=MGN1cDQ4Y201bHU2dG1pdGdobnUxNDVncThfMjAyNTExMTdUMTIwMDAwWiBrbWFuZnJlZG9uaWFAZ29vZ2xlLmNvbQ) 

Registros da reunião [Transcrição](?tab=t.o9knaa2aseff) 

### Resumo

A reunião, com a presença de Danilo Castro, Rodrigo Perlin, Anderson Valerio da Silva, Oleksandr Saienko, Herbert Muniz Muraro e Luan Jesus, focou inicialmente na revisão do Transfer Learning e em estratégias de fine-tuning para modelos pré-treinados, seguido pela introdução e explanação detalhada sobre o Aprendizado Não Supervisionado e a arquitetura de Autoencoders, incluindo seu uso para detecção de anomalias. Posteriormente, Oleksandr Saienko introduziu o tópico de Dados de Sequência, como séries temporais, e discutiu a preparação de dados para treinamento usando janelas deslizantes, engenharia de *features* com funções de janela do BigQuery SQL e a criação de um modelo de classificação (regressão logística) usando BigQuery ML (BQML) para prever a direção da mudança de preços de ações.

### Detalhes

*Tamanho das anotações: Padrão*

* **Boas-vindas e Acompanhamento de Laboratório** A reunião começou com Danilo Castro, Rodrigo Perlin, Anderson Valerio da Silva, Oleksandr Saienko e Herbert Muniz Muraro se cumprimentando. Luan Jesus também se juntou à reunião. Oleksandr Saienko perguntou se havia alguma dúvida, e Danilo Castro expressou ter muitas. Oleksandr Saienko verificou o *status* do último laboratório, observando que era lento e que o grupo provavelmente retornaria a ele para fazê-lo funcionar ([00:00:00](#00:00:00)).

* **Revisão de Transfer Learning** Oleksandr Saienko fez um rápido resumo do tópico anterior, Transfer Learning ([00:00:00](#00:00:00)). Eles explicaram que, especialmente com uma pequena quantidade de dados, é eficiente usar recursos de modelos pré-treinados em grandes *datasets* como o ImageNet. O método envolve "cortar" a rede antes da camada densa, reutilizando o *backbone* do modelo pré-treinado e adicionando uma camada *softmax* para treinar apenas a parte correspondente às novas classes, o que é mais rápido do que treinar do zero ([00:06:14](#00:06:14)).

* **Estratégias de Fine-Tuning e Recursos** Oleksandr Saienko discutiu estratégias para usar modelos pré-treinados ([00:08:57](#00:08:57)). Para conjuntos de dados pequenos, é possível congelar as camadas de extração de recursos e treinar apenas as camadas adicionadas. Alternativamente, o *fine-tuning* de camadas pré-treinadas é possível, mas requer taxas de aprendizado baixas para evitar o "esquecimento catastrófico". Eles mencionaram o uso de um agendador de taxa de aprendizado, como o decaimento de cosseno, para este fim ([00:11:07](#00:11:07)). Oleksandr Saienko também destacou que plataformas como Hugging Face e Keras Hub oferecem muitos modelos pré-treinados para reutilização ([00:08:57](#00:08:57)).

* **Introdução ao Aprendizado Não Supervisionado e Autoencoders** Oleksandr Saienko introduziu o tópico de treinar modelos sem dados rotulados, perguntando à turma como lidar com grandes volumes de dados não rotulados para tarefas como *clustering* ou detecção de anomalias. Danilo Castro reconheceu que isso se enquadra no aprendizado de máquina ([00:13:29](#00:13:29)). Oleksandr Saienko então discutiu a ideia de autoencoders convolucionais, que usam redes neurais convolucionais (CNNs) em uma arquitetura de codificador-decodificador para encontrar padrões comuns nos dados ([00:15:33](#00:15:33)). O objetivo é reconstruir a imagem de entrada (ou dados) após a compressão em uma camada intermediária de baixa dimensão, chamada *bottleneck* ([00:18:14](#00:18:14)).

* **Funcionamento dos Autoencoders e Detecção de Anomalias** Oleksandr Saienko explicou que o treinamento de um autoencoder envolve o cálculo da perda comparando a imagem de entrada com a imagem de saída reconstruída, usando métricas como o erro quadrático médio (MSE) ([00:18:14](#00:18:14)). Danilo Castro confirmou que o processo envolve replicar parâmetros do codificador de forma inversa no decodificador para encontrar uma representação mínima (*bottleneck* Z) ([00:25:09](#00:25:09)). Oleksandr Saienko esclareceu que o *bottleneck* é uma representação de baixa dimensão dos dados de entrada. Um uso principal é a detecção de anomalias: se a entrada não for típica, o autoencoder não conseguirá reconstruí-la adequadamente, resultando em uma alta perda de reconstrução ([00:22:08](#00:22:08)) ([00:29:27](#00:29:27)).

* **Arquitetura e Implementação de Autoencoders** Oleksandr Saienko detalhou a arquitetura de um autoencoder *vanilla* (simples), composto por um codificador (com camadas convolucionais e uma camada densa para a representação latente) e um decodificador (com camadas densas e transformações opostas, como \`Conv2DTranspose\`) ([00:29:27](#00:29:27)) ([00:33:31](#00:33:31)). Eles mencionaram que o tamanho do espaço latente (*bottleneck*) é um hiperparâmetro. Eles observaram que, embora o *max pooling* não seja usado no exemplo simples, é possível em técnicas mais avançadas ([00:25:09](#00:25:09)) ([00:31:27](#00:31:27)).

* **Visualização do Espaço Latente e Clustering** O resultado do codificador, o espaço latente, é uma representação de baixa dimensão dos dados de entrada que pode ser usada eficientemente com algoritmos tradicionais de aprendizado não supervisionado, como K-means. Oleksandr Saienko explicou que, nesse espaço 2D de baixa dimensão, os dados de entrada semelhantes (como dígitos escritos à mão) ficam próximos uns dos outros ([00:35:50](#00:35:50)).

* **Cálculo de Limiares de Anomalia e Uso Adicional** Oleksandr Saienko discutiu como calcular um limiar de anomalia usando a perda de reconstrução. Ao analisar o histograma de perda para o *dataset* de treinamento, é possível usar o valor médio e o desvio padrão (por exemplo, 2 ou 3 *sigma*) para definir um limite. Se um novo registro estiver fora desse limiar, ele é considerado uma anomalia ([00:38:31](#00:38:31)). Além da detecção de anomalias e do *clustering*, os autoencoders podem ser usados para remover ruído (*denoising*) dos dados de entrada, pois tentam reconstruir a imagem original com base nos recursos extraídos ([00:43:27](#00:43:27)).

* **Início do Laboratório sobre Autoencoder** Oleksandr Saienko instruiu os participantes a iniciar o laboratório "auto encoder anomaly detection". Eles recomendaram que os participantes tentassem implementar as tarefas de *to-do* por conta própria antes de consultar a solução para facilitar a memorização ([00:43:27](#00:43:27)). O laboratório envolve a criação e o treinamento do modelo autoencoder, a visualização da distribuição do espaço latente e o cálculo do erro quadrático médio (MSE) ([00:46:10](#00:46:10)).

* **Revisão do Laboratório de Autoencoder** Oleksandr Saienko dedicou 30 minutos a um laboratório de autoencoder, enfatizando que a compreensão do seu funcionamento interno fornece intuição para modelos futuros, como autoencoders mascarados ([00:48:35](#00:48:35)). Ele revisou o laboratório, que se concentrava na detecção de anomalias usando uma arquitetura simples de codificador e decodificador com um espaço latente bidimensional para facilitar a visualização ([01:20:24](#01:20:24)). Eles observaram que as amostras de entrada correspondentes ao mesmo dígito se agrupam no espaço latente, o que demonstra uma representação compacta dos dados de entrada, e sugeriram que a aplicação de algoritmos de agrupamento simples, como K-means, nos dados brutos produziria resultados semelhantes. Danilo Castro confirmou que, embora o autoencoder não saiba o que é cada número, as etiquetas são usadas para visualizar onde os clusters estão localizados ([01:22:40](#01:22:40)).

* **Visualização do Espaço Latente e Detecção de Anomalias** Oleksandr Saienko demonstrou a visualização do espaço latente, explicando que, ao gerar pontos no espaço e usá-los como entrada para o decodificador, é possível visualizar a imagem de saída, observando que o decodificador pode gerar a imagem de saída ([01:24:46](#01:24:46)). Eles também detalharam a detecção de anomalias, que envolve a criação de uma distribuição de erro absoluto médio (MAE) de treinamento para definir um limiar (usando 2 ou 3 sigma) e identificar amostras que não se assemelham aos dados de treinamento ([01:27:15](#01:27:15)). Imagens invertidas ou ruidosas tiveram perdas de reconstrução significativamente mais altas do que o limiar, o que as marca como anomalias, embora o autoencoder possa ser usado para reduzir o ruído em imagens ruidosas ([01:29:02](#01:29:02)).

* **Introdução aos Dados de Sequência** Oleksandr Saienko introduziu um novo tópico sobre dados de sequência, que incluem dados de séries temporais, texto, áudio e dados de saúde, e contrastou-os com dados tabulares e de imagem ([01:30:59](#01:30:59)). Eles explicaram que a diferença fundamental nos dados de sequência é a existência de uma ordem onde os valores são relacionados. Um exemplo de lançamento de moeda foi usado para ilustrar que, embora pareça uma sequência, se os resultados forem totalmente independentes, não é realmente um dado de sequência ([01:34:29](#01:34:29)). Em contraste, a linguagem é um dado de sequência porque tem uma ordem significativa de palavras, e as imagens também são consideradas dados de sequência porque a relação dos pixels vizinhos é importante, o que é o motivo pelo qual o janelamento é usado ([01:36:49](#01:36:49)).

* **Tipos de Modelos e Problemas de Sequência** Oleksandr Saienko discutiu os três tipos principais de modelos de sequência: sequência para um (entrada de sequência, saída de um valor) e sequência para sequência (entrada de sequência, saída de sequência). Eles identificaram a tradução como um problema de sequência para sequência. O legendagem de imagens é um caso mais complexo, pois pode ser visto como um objeto de entrada (a imagem) com uma descrição de sequência de saída, mas a sequência para sequência também pode ser uma resposta ([01:39:38](#01:39:38)). Para a resposta inteligente (smart reply), o modelo original era de sequência para sequência, mas agora é mais comum usar a classificação de texto (sequência para um) por ser mais eficiente e gerar respostas repetitivas, embora a geração de texto (sequência para sequência) seja mais precisa ([01:41:55](#01:41:55)).

* **Preparação de Dados de Treinamento de Sequência** Oleksandr Saienko abordou como preparar dados de treinamento para sequências, especificamente para séries temporais. Eles descreveram o problema principal: usar registros históricos com uma janela deslizante para prever o último valor como rótulo, e a necessidade de usar uma porção desses registros para extração de recursos. Eles apontaram o desafio de ter apenas um registro para treinamento ao tentar prever o último valor, sugerindo a necessidade de usar uma janela de tamanho menor *n* para obter mais dados de treinamento ([01:44:34](#01:44:34)).

* **Cálculo do Número de Registros de Treinamento** Oleksandr Saienko discutiu a fórmula para calcular o número de registros de treinamento que podem ser criados a partir de dados históricos de tamanho T usando uma janela de tamanho N. Eles afirmaram que a resposta correta era B, *max(0, T \- N \+ 1\)*, explicando que se N for maior que T, o resultado será zero ([01:47:27](#01:47:27)). Saienko detalhou o processo de deslizamento da janela de características e do rótulo alvo por um registro por vez em dados de séries temporais unidimensionais para gerar o conjunto de dados de treinamento ([01:49:56](#01:49:56)).

* **Tamanho da Janela Deslizante e Perda de Informação** Oleksandr Saienko levantou a questão do impacto de usar uma janela deslizante muito pequena, com Danilo Castro sugerindo que isso poderia inviabilizar a previsão. Saienko concordou, afirmando que reduzir o tamanho da janela leva à perda de informação e pode impedir a captura de padrões em dados de séries temporais ([01:52:10](#01:52:10)). Eles enfatizaram que, embora o uso de janelas pequenas possa gerar mais registros, o tamanho ideal da janela depende da periodicidade e dos padrões dos dados, citando exemplos de padrões horários, semanais e anuais que precisam ser considerados ([01:54:03](#01:54:03)).

* **Previsão de Séries Temporais e Tipos de Problemas** Oleksandr Saienko diferenciou entre vários tipos de problemas de séries temporais, como modelos de *forecasting* (previsão futura, como vendas no varejo) e *nowcasting* (classificação de um evento que está ocorrendo, como detecção de fraude). Eles mencionaram que o *nowcasting* para detecção de fraude requer transações históricas para um usuário ou terminal específico ([01:59:47](#01:59:47)). Saienko também citou a estimativa de probabilidade de um evento (como um terremoto) em um período futuro como outro tipo de previsão de séries temporais ([02:01:49](#02:01:49)).

* **Projeto e Fontes de Dados** Oleksandr Saienko descreveu um miniprojeto que envolverá a exploração de dados de séries temporais simples, engenharia de características e modelagem usando BQ ML, com o objetivo de implementar modelos de séries temporais mais avançados como etapa final. Eles mencionaram que os dados usados serão preços de ações de 10 anos, com quase 3 milhões de registros, incluindo dados de várias séries da lista S\&P 100 ([02:01:49](#02:01:49)). Saienko também observou que os dados contêm preços de abertura e fechamento ([02:04:23](#02:04:23)).

* **Engenharia de Características e Divisão de Dados** Oleksandr Saienko explicou que a engenharia de características para séries temporais envolve a extração de características usando uma ou mais janelas móveis. Eles destacaram a importância de dividir os dados em conjuntos de treinamento e teste de forma temporal, onde os dados de teste devem estar localizados após a data final dos dados de treinamento, para evitar *target leakage* ([02:04:23](#02:04:23)). Saienko detalhou como uma *feature table* é criada transformando valores históricos em colunas que correspondem ao rótulo atual ([02:06:49](#02:06:49)). Eles também mencionaram o uso da função \`lag\` do SQL para deslocar valores por um número específico de linhas, o que é útil para obter diferentes compensações de tempo ([02:10:01](#02:10:01)).

* **Execução do Laboratório de Exploração de Dados** Oleksandr Saienko orientou os participantes a iniciar o primeiro laboratório de "Exploração de Dados" e a executar todas as células para carregar os dados necessários no BigQuery ([02:10:01](#02:10:01)). Eles explicaram o uso de comandos *bash* e utilitários de linha de comando do BigQuery (\`BQ\`) e do Cloud Storage (\`GSutil\`) para carregar o arquivo CSV dos preços históricos em uma tabela do BigQuery ([02:13:12](#02:13:12)). Saienko pediu aos participantes que executassem o laboratório, mencionando que a saída de um método específico seria um *dataframe* do Pandas ([02:15:49](#02:15:49)).

* **Revisão do Laboratório e Conteúdo dos Dados** Após o tempo de codificação, Oleksandr Saienko revisou o laboratório, confirmando que a execução das células cria tabelas no BigQuery, incluindo a tabela \`price\_history\` com o símbolo da empresa, data, preço de abertura e fechamento. Eles descreveram as tabelas adicionais criadas: S\&P500 (com o nome completo da empresa e setor) e a tabela EPC (com ganhos por ação relatados e previstos) ([02:18:29](#02:18:29)). Saienko observou que o gráfico de tempo para uma empresa específica (Google) demonstra o uso de uma janela suave (média móvel) ([02:42:34](#02:42:34)).

* **Exploração de Dados de Séries Temporais e Engenharia de Features** Oleksandr Saienko introduziu a exploração de dados de séries temporais usando BigQuery SQL em notebooks Jupyter, exemplificando a comparação de preços de ações de empresas como S\\\&P, Google e IBM. Ele mostrou o uso de células mágicas para integrar comandos BigQuery SQL e gerar dataframes ([02:45:07](#02:45:07)). Oleksandr destacou o tópico complexo de engenharia de features em dados de séries temporais, especialmente quando se lida com diferentes números de registros históricos por grupo (por exemplo, por cliente) ([02:47:34](#02:47:34)).

* **Abordagens de Engenharia de Features para Séries Temporais** Oleksandr discutiu o desafio de lidar com diferentes contagens de registros em séries temporais, propondo o método de transposição de dados para criar features como "uma hora antes", resultando em uma matriz transposta ([02:50:06](#02:50:06)). Para lidar com registros ausentes (por exemplo, quando faltam dados para "quatro horas antes"), ele mencionou o "padding" como uma forma de imputar valores vazios, embora reconhecendo que a abordagem mais comum para séries temporais é usar métricas estatísticas agregadas (como média, mínimo, máximo e desvio padrão) em janelas de tempo específicas, o que é mais intuitivo para lidar com diferentes números de registros ([02:52:30](#02:52:30)).

* **Criação de Features Agregadas Usando Funções de Janela do BigQuery** Oleksandr explicou como criar features agregadas usando funções de janela analíticas no BigQuery SQL ([02:54:32](#02:54:32)). Ele detalhou a sintaxe para definir a janela, usando \`PARTITION BY\` (por símbolo da empresa) e \`ORDER BY\` (por data), e como especificar o tamanho da janela (por exemplo, \`5 PRECEDING\` para os 5 dias anteriores), para calcular métricas como o preço mínimo de fechamento nos 5 dias anteriores ([02:57:31](#02:57:31)). Ele também mencionou o uso de \`ARRAY\_AGG\` em vez de funções agregadas para obter os valores brutos como um array, preservando os valores originais e a ordem dos registros, o que é útil para estruturas de dados aninhadas ou repetidas ([02:59:41](#02:59:41)).

* **Reenquadramento de Problemas de Regressão como Classificação** Oleksandr sugeriu que, em vez de prever o preço das ações (uma tarefa de regressão), é frequentemente mais útil prever a mudança ou a direção (crescimento, queda ou estabilidade), reenquadrando o problema como uma tarefa de classificação ([03:02:20](#03:02:20)). Ele citou um exemplo anterior onde prever um ângulo de 0 a 360 graus com um modelo de regressão levou a uma baixa precisão, mas converter a tarefa para classificação, prevendo o ângulo com passos de 5 graus, melhorou significativamente os resultados ([03:05:39](#03:05:39)).

* **Processo de Criação Automatizada de Features com BigQuery** Oleksandr demonstrou o processo prático de engenharia de features usando BigQuery, começando pela criação de uma tabela de delta de preços para normalizar a mudança ([03:08:11](#03:08:11)). Ele detalhou a criação automatizada de features de séries temporais usando funções de janela, implementando um método Python auxiliar para gerar partes da instrução SQL que combinam diferentes funções de agregação (mínimo, máximo, média e desvio padrão) com diversos tamanhos de janela (por exemplo, 5 e 20 dias) ([03:33:42](#03:33:42)). O processo resultou em um grande número de features adicionais, incluindo estatísticas agregadas e dados brutos para uso posterior em modelos como Redes Neurais Recorrentes (RNN) ([03:37:14](#03:37:14)).

* **Preparação de Dados para Modelagem** Oleksandr Saienko detalhou o processo de filtragem e normalização da mudança de preço em três classes: "down," "up," e "stay". Eles enriqueceram o conjunto de dados final com informações adicionais de uma tabela EPC, incluindo recursos como "reported earned," para criar um conjunto de dados robusto. O conjunto de dados resultante inclui a empresa, o setor, a direção (o alvo classificado) e recursos adicionais, permitindo uma exploração de recursos para verificar distribuições e garantir a significância dos recursos ([03:42:31](#03:42:31)).

* **Criação de Modelo com BigQuery ML** Oleksandr Saienko enfatizou o objetivo de construir um modelo para prever a mudança de preço usando o BigQuery ML (BQML), destacando o poder da ferramenta para criar quase qualquer tipo de modelo sem mover dados para fora do BigQuery. Eles usaram a regressão logística, enquadrando a tarefa como um problema de classificação com "direction" como a coluna de rótulo (alvo), e especificaram todos os recursos criados anteriormente para treinar o modelo ([03:45:48](#03:45:48)). Eles também sugeriram abordagens alternativas, como tentar regressão linear, que exigiria a mudança do alvo para a mudança normalizada e a exclusão de recursos derivados dela para evitar vazamento de alvo ([03:48:46](#03:48:46)).

* **Estratégia de Divisão de Dados e Avaliação do Modelo** Oleksandr Saienko abordou a divisão do conjunto de dados em partes de treino e teste, observando que o método usado simplifica o cenário, potencialmente usando uma parte das empresas para treinar e outra para testar, embora seja mais como um "cenário de playground" ([03:48:46](#03:48:46)). O último laboratório se concentrou na modelagem com BQML, onde eles usaram funções de avaliação integradas para obter métricas como precisão, recall e acurácia. Os resultados iniciais indicaram que o modelo não era "realmente bom," e eles planejaram discutir os resultados e o uso do AutoML e redes neurais para modelagem de séries temporais no dia seguinte ([03:51:25](#03:51:25)).

### Próximas etapas sugeridas

- [ ] Oleksandr Saienko discutirá os resultados do laboratório de modelagem e tentará usar o Auto ML amanhã.  
- [ ] Oleksandr Saienko discutirá mais detalhes sobre o modelo amanhã.

*Revise as anotações do Gemini para checar se estão corretas. [Confira dicas e saiba como o Gemini faz anotações](https://support.google.com/meet/answer/14754931)*

*Please submit bugs via [buganizer](https://b.corp.google.com/issues/new?component=1419801&template=1877548&customFields=1362289%3AzMCy0q6-Vefg5NWud3X0DxIYOAIIigIgABgFCA&customFields=1464251%3Astandard) and provide feedback via a [breve pesquisa.](http://go/tnfm-feedback-form?confid=zMCy0q6-Vefg5NWud3X0DxIYOAIIigIgABgFCA&detailid=standard) Either link will grant you a shiny Moma badge.*

# 📖 Transcrição

17 de nov. de 2025

## Sul America: Google Cloud Advanced Solutions Lab for AI/ML \- Transcrição

### 00:00:00 {#00:00:00}

   
**Danilo Castro:** Morning.  
**Rodrigo Perlin:** Hello.  
**Anderson Valerio da Silva:** H bar morning.  
**Danilo Castro:** Ah.  
**Oleksandr Saienko:** Hello.  
**Herbert Muniz Muraro:** M.  
**Oleksandr Saienko:** Let's wait few more minutes. Any question so far?  
**Danilo Castro:** A lot.  
**Oleksandr Saienko:** Sorry.  
**Danilo Castro:** A lot.  
**Oleksandr Saienko:** A lot. Oh, that's great. That's great. That's a good sign. Have you managed to finalize the last lab?  
**Danilo Castro:** Yeah. No, I didn't. Yeah.  
**Oleksandr Saienko:** It's I know it's too slow. Yeah, because there is a changes in the slap and I found that too slow. So yeah, probably we will back to the slab at some point to make it work. But yeah, I guess the main idea is that just explore the way of how to find tune and existing networks hello So.  
**Luan Jesus:** Hello. Good morning.  
**Oleksandr Saienko:** minut Let's start. So I will start with a quick recup of our previous topic.  
   
 

### 00:06:14 {#00:06:14}

   
**Oleksandr Saienko:** Any questions so far? Ok. So then just let's start a quick recup and we will then we will jump on a new topic. Yeah. Great. So last time uh we explored what the transfer learning is. Yeah. So basically especially if you have small amount of data of training data it makes sense to use to train your model not from scratch kind of because random initialization require actually a lot of data and a lot of time but using kind of features that already pretrained by using another huge data set and there is a very popular Imaginate data contains 21 kta 14 million images and 21k class categories. It's huge and in that way you can create very good features for your feature extraction part of your network. That's the the goal and we found that instead of creating from scratch you can easily basically load this model the question is what part of model we need to load yeah and we found that because if we are moving from initial input layer to our output like soft max layer one when we are moving our kind of weights become more and more and more specific to to your use case to your output classes that's why we need to cut our network just before the dance layer and in that case you can reuse existing pretrained models backbond and add layer soft layer corresponding classes in that case you can train only this part and it's much will be much more efficient and faster than train your whole model from scratch.  
   
 

### 00:08:57 {#00:08:57}

   
**Oleksandr Saienko:** Yeah. And but if you kind of data set like more specific, so if small datet and your classes is not really something extraordinary then you even use this backbone as is as is without fine tuning. a betters even unfreeze those layers and kind of fine tune your backbone as well but instead of retraining it from scratch fine tuning will require much less efforts in terms of time and and data set as well. And we found that there currently there is several very popular repositories and probably hugging face is the most popular and you can find a lot a lot of different pretrained models. life of AI engineer currently much easier and caras also provided caras hub where you can find different models not only for images text models embeddings different kind of models and you can reuse those models in your projects so yeah so we found we can reuse mobile net backb for our feature engineering so backb it means that we are loading only those kind of feature extraction layers layers that is creating feature maps as a output and then we can add our own dense layer to create kind of train model to classify for your classes. Yeah. But there is a tricky part here. Yeah.  
   
 

### 00:11:07 {#00:11:07}

   
**Oleksandr Saienko:** So if you want to use this pretrain model as is, you can kind of freeze those layers and train only your layers that you added. Yeah, that's the easiest approach and fastest approach. But as I said before, if you want to kind of find tune to make those feature extraction layers more specific to your task, maybe you have some images which is not really typical features for the datet that was trained for this model. then probably it makes sense to find tune but the problem is that if your learning rate is too high you there is a issue named catastrophic forgetting so basically you can destroy those features that's already trained in this model for this purpose there is a special technique where you start your learning create from zero let's say almost from zero kind of linear way that means up period and then slowly decreasing learning so that's the kind of technique to avoid catastrophic forgetting during your fine tuning and that's what we saw in our previous lab. So there is a special scheduler for learning great named cosine dec quicker cup on what we learned last time any so far to find May for cases not yet. Ok great. So let's continue.  
   
 

### 00:13:29 {#00:13:29}

   
**Oleksandr Saienko:** Today I want to start with something that is really will help us to understand the more advanced technique in our future lectures. And the question is that ok here we are talking about that we can train our model. using our own data which is labeled datet. So we have labels because to train our model we need to somehow calculate loss. It can be cross entropy loss if it's classification. regression can any kind of sample to calculate loss. Okay. What if I don't have labeled data? Let's say I have ton of images but they are not labeled. How to train a model to for example to cluster this data or for anomaly? any sorts any ideas how to deal with that?  
**Danilo Castro:** No, it's all the machine learning the answer. I don't know how to achieve  
**Oleksandr Saienko:** Yeah. Please thumbs up if you already familiar with unsupervised model techniques like K means clustering or HDB scan or any unsupervised techniques in general. Yeah. So I guess that's pretty much common. Yeah.  
   
 

### 00:15:33 {#00:15:33}

   
**Oleksandr Saienko:** instead of training model using labels there is a set of techniques that is allowing us to kind of find common patterns in your data and grope those examples somehow that corresponding specific patterns together for for example using K means clustering you can kind of cluster separate your data into different clusters by using diff there is a kind of distance matrix like eucidian distance but this kind of techniques pretty works pretty good on tabular data like when you don't have a lot of dimensions just a few dimensions exp  
**Apresentação de Oleksandr Saienko:** Outro  
**Oleksandr Saienko:** way on how to use convolutal neural network will start pretty similar example but then I will show you that the key ideas from the network called auto encoders is significantly kind of involved in different areas helpful for other cases. Quick question what if instead of using this output layer with a soft max function I will kind of use those outputs  
**Apresentação de Oleksandr Saienko:** Er  
**Oleksandr Saienko:** as is and I will kind of create the same network but in opposite Does it kind of sounds weird or does this work? I guess the major question okay we have convolution here is it possible to use convolution in opposite direction instead of using kernel to create kind of those filter and extract features is it possible to use feature map with corresponding kernel to get our initial picture any ideas yeah so it you can do this and that's the key idea of convolutional  
   
 

### 00:18:14 {#00:18:14}

   
**Apresentação de Oleksandr Saienko:** Ora  
**Oleksandr Saienko:** auto encoder yeah I will switch to another slides one Yeah. So the key idea of auto encoders is that instead of using our softmax layer we are using kind of intermediate layer low dimension maybe few neurons here intermediate layer and then we are basic reflecting all our input layers in opposs  
**Anderson Valerio da Silva:** Ну  
**Oleksandr Saienko:** good any questions so far and the question is okay how to train this kind of model how to calculate loss and the answer that okay we can use input image very general idea not only images you can use for example tab data or what else but key idea is that after you apply all of this opposite kind of transformation in reverted order you will get output with the same dimensions if our input was Sorry, our input was image 28 by 28 and then we can say our network kind of feat all of this feature extraction layers and our dense layer the output of this will be kind of low dimensional vector but then we are using the same architecture but inverted decoder out the same dimensional vector also 28 by 28 and by using input image and output image we can calculate a difference kind of loss in in this specific scenario let's imagine for ex pixel image and pixel of output of this network and calculate the difference and then kind of calculate the sum absolute difference in that way we can calculate for example mean square error square error and use function kind of network and this layer in between it's kind  
   
 

### 00:22:08 {#00:22:08}

   
**Oleksandr Saienko:** of low dimensional representation of your data it called bottle neck layer so instead of using kind of soft marks layer we are using this bottle layer and before bottleck layer we have encoder and after bottleck layer we are using decoder conceptually kind of the same network but in reverse order so that's more like representation of the same network So what the idea of let's say after training this model what needs to be done to use this network for different use cases so basically this bottle neck layer output of this layer form of embeding input and if input original training data set contains all of handwritten digits from zer to n and your network will be able to reconstruct the image input data tr network but in case if input for this network will be something that is kind of unusual not a digit some kind of weird stuff yeah then because of this battleneck layer network will be not able to properly reconstruct your input image.  
**Apresentação de Oleksandr Saienko:** Tro  
**Oleksandr Saienko:** kind of distorption here in that case you can compare your input and output of this model and we can say that oh that's kind of anomaly that's not something that our model able to reconstruct so one of the use case for auto encoder for this kind model that's anomal detection but not only the use case auto encoders they are used in different forms because that's the simple kind of vanilla auto encoder but there is varety of different more advanced architectures but they are based all on auto encoders yeah  
   
 

### 00:25:09 {#00:25:09}

   
**Danilo Castro:** Yeah. So what we're doing here is just like getting all the parameters that in the encoder and replicating the same parameters but in reverse architectury on the decoder. Right? So you insert this they converted to the bottleneck the the Z dimensional representation and got the same apply in reverse and try to find the same thing back.  
**Oleksandr Saienko:** Ja.  
**Danilo Castro:** It's not adjusting anything and just just math calculation back and forth.  
**Oleksandr Saienko:** Yes, exactly. So, so in that case, yeah, that's very good question. So, in that case, you are trying to find kind of very compact representation of your input data in this very very low dimensional space.  
**Danilo Castro:** All right. So, so this is what I'm trying to find like what is the minimum representation that makes my difference the zero I don't know like zero difference. So if I comp too much I kind of have a loss in the representation when I try to reconstruct back and if long so this is my trade to find out what is the Z what is the dimension  
**Oleksandr Saienko:** Yeah.  
**Danilo Castro:** of Z  
**Oleksandr Saienko:** Yeah. So dimension of Z kind of hyper parameter. So you should decide what the number of neurons is enough to properly reconstruct your data from input.  
   
 

### 00:26:58

   
**Oleksandr Saienko:** That's yeah that's a tricky question but we will take a closer look on this but in general so this part encoder is just a dimensionality kind of reduction part and decoder is the  
**Danilo Castro:** H  
**Oleksandr Saienko:** opposite. So it's kind of way how to so here your data kind of in compressed form and then each point of the space corresponding to some kind of set of input features and this decoder is just trying to reconstruct your original input by kind of using those extracted features here and applying all of the steps in reverse order. So probably that will better to show this stuff. So let's assume you have this feature map. So that's exact convolutional scenario. We have a filter with specific kernel and when we are training convolutional neur network for image classification there is our input image and by using convolution convolution yeah we we able to get this output single output value which is detected is there any kind of feature corresponding to this filter it's kind of bit over simplification feature level applying filter will get specific feature let's say and you have remember that we have number of feature maps and in all those features in our output layer and as a final result you will get something pretty similar to your original picture.  
   
 

### 00:29:27 {#00:29:27}

   
**Oleksandr Saienko:** Does it make sense? Sounds good. Great. So let's let's back to our picture here. So in that way as I said before if your model kind of you are trying to predict to pass something that is not really model was trained with kind of new set of patterns. If your bottle neck is is low enough to kind of restrict all of this outers then you will get something like this which is not really your kind of input and then you can calculate difference by per pixel difference and you see that oh there is a very high value that's probably anomal And let's just quick look on the auto encoder itself. It's kind of vanilla auto encoder. Pretty sim kind of first step on this auto encoders journey because there is a variety of different more advanced auto encoder architecture. So there is a sequence layer sor sequence API we are using sequence API. And our first layer is just input layer. convolutional layer con to d and then apply second convolutional layer and we can flatten and that's basically so after flatten we will have one dimensional vector and then we can create layer  
**Apresentação de Oleksandr Saienko:** Tur  
   
 

### 00:31:27 {#00:31:27}

   
**Oleksandr Saienko:** and you can specify this lat dimension so that's a kind of hyper parameter else but that's a good way for to experiment with different dimension sizes depend on your use case. I will talk about this later and name of this part of the network is encoder.  
**Apresentação de Oleksandr Saienko:** Er  
**Oleksandr Saienko:** Yeah.  
**Danilo Castro:** o  
**Oleksandr Saienko:** So just two convolutional layers one flatten and one dense. There is a tricky question here. You might say that okay we have max pulling layer and and basically it's a reduction layer. Is it possible to use max pulling layer in this kind of auto encoder? Actually it's it's possible. Of course it's a bit tricky because by using max pulling we just losing seven like part of our data because we are we are using only maximum value from the whole window. Yeah, there is a set of techniques which is kind of more like works upsamppling basically you can put this max value on the whole pixels in a opposite operation. But I mean that I don't want to go into detail I mean there is a set of techings that is doable and in this specific scenario we will not use max pooling here just two convolutional layers and here is our decoder so you see that we need to use same dimension latent dimension vector and I'm using encoder arch dimensions.  
   
 

### 00:33:31 {#00:33:31}

   
**Oleksandr Saienko:** input size lat space one dimensional lat space and doing opposite transform using first den layer that is kind of trying to extend my input vector into number of dimensions output flat layer. So I'm just in that way by using indexes I just need to get the same size of our decoder layer then reshape it's transform opposite to flaten. By using flaton we have multi kind of two dimensional input or three diimensional input. Yeah. And by using reshape I can do opposite from one dimensional vector I can reshape it into multiimensional vector. idea and instead of convolution to D layer there is a opposite transform conf to D transpose so you see that it's pretty much the same but the same order but in opposite way with inverted transformations. So you can easily code this and will be our part of our next lab. Any questions so far? Yeah. And and of course we need to use the same activation functions, the same stride all of this kind of as much as the same as our encoder. So there is a number of parameters for decoder bottle neck. Yeah.  
   
 

### 00:35:50 {#00:35:50}

   
**Oleksandr Saienko:** And here is the final method. It's kind of utility method to create encoder. So we have build encoder utility method input shape. our image input shape and latent space dimension number of number of dimension for laten space decoder it's also we are using our utility method here and then by using those encoder decoder we creating another kind of sequential API and first part is encoder the second is decoder so we are kind of wpping two parts with another sequential API block and that's it we can build this model and here is another pretty important idea. Our input data is kind of high kind of dimension data because it's just image. Yeah. And by using encoder we are kind of transforming all of this into a very low dimensional space. And in this very low dimensional space basically we can use kind of traditional techniques for unsupervised learning even k means very efficiently because it's much less number of input data. Ja and even can me here our input data is 28 by 28 and it it will be crazy to use even can means for such data it's will be too slow but here we have just two dimensions and we can plot in in a 2D space and here you can see that the most let's say similar input data is kind of closed to each other.  
   
 

### 00:38:31 {#00:38:31}

   
**Oleksandr Saienko:** So there is a set of part of the space which is corresponding to digit one there is a part of the space corresponding to dig zer etc. So if using this representation with clustering algorithms, you will see this picture and that's pretty cool and that's actually widely used in many different forms. Any questions so far? And quick note that not only for images this kind of technique auto encoder technique universal dimensionality reduction technique. You can use this if you have very sparse input data let's say or even tab tabular data or even audio data. And okay another point that let's say we have our training datet and potentially for each input record for each image we can calculate this reconstruction loss and we can create kind of histogram. Ja. So what is the distribution for this loss function mean square error for our input for train data set for example? Ja and we can find average value and deviation of this and we can easily find the kind of threshold which can say that there is a 99% of your input data will be in this space. If your input record on new data is kind of outside of this distribution after some specific threshold that we can define we can that's kind of anomaly area.  
   
 

### 00:40:59

   
**Oleksandr Saienko:** Yeah. So if we found that reconstruction loss is too high we can treat it as an anomaly. So we see that we have already several areas to uh kind of apply this kind of for use case for anomally detection and we can use this with clustering algorithms to cluster your data to find kind of similar sets of your input data. That's that's widely used. So we can calculate reconstruction laws. So let's just review the same but more close look and the code. So now we have auto auto encoder model and we can use predict method on a new data. And the idea is the so there is a method called car losses mean absolute error and reconstruction exactly after your predict method. Yeah. And that's your train sample. So that's the way how to calculate your loss function for training. And in that case we just in that way we we can build this histogram for your training data and by using mean value and standard deviation multiplied by sigma. remember that 3 sigma yeah it's here is 2 sigma so we can say that I don't remember exact number something like 99% as far as I remember a chance that if this value is out of this range that's kind of not typical out of distribution so and that's the way how to define the threshold other uses  
   
 

### 00:43:27 {#00:43:27}

   
**Oleksandr Saienko:** use cases for encoder let's say you have noisy data as a input and the fun fact that by using auto encoder you can reconstruct your original image without kind of the noising because remember that under the hood it uses extracting features from your input data and then it tries to reconstruct original image by using this features and it works like a denoising input data. Ja. So one of the idea is to use this auto encoder approach to remove noise from your data. So input image we can add some noise kind of corrupted but auto after auto encoder you will get original image. Okay. So any questions so far? Sounds interesting. Cases can be used. Let's jump on a lab. We have lab Second in the folder image models called auto encoder anomaly detection again I recommend you open two notebooks one notebook is lab with this two do blocks. So here is the lab. So here we have some original description and that's the to do to do block. That's something that you need to implement.  
   
 

### 00:46:10 {#00:46:10}

   
**Oleksandr Saienko:** Of course, you can just take a quick look how it's implemented in a solution and try to implement it yourself. That's my recommendation. That's much more easier to memorize all of this stuff. Then you need to just ensure that model properly created by using summary. Yeah. And here as you can see we have summary model and the same for decoder.  
**Apresentação de Oleksandr Saienko:** Oké,  
**Oleksandr Saienko:** So then we need to build decoder then there is a method to calculate mean square error. Yes, currently it's mean square error. There is also approach with mean absolute error but here it's mean square error and yeah so then you can visualize this latent space during model after model training. It's not okay. It's here that shouldn't be too slow from what I see that should take just a few minutes to train this encoder model and then you should see this kind of map distribution for different digits. here for each digits have data with different colors. us low dimensional data really compact and you can work now with different traditional and supervised machine learning techniques to work with this low dimensional representation and that will work much more efficient than on original data okay here we visualizing decorder and Yeah.  
   
 

### 00:48:35 {#00:48:35}

   
**Oleksandr Saienko:** So let's spend I would say 30 minutes on this lab and then we will discuss the results. Any questions?  
**Danilo Castro:** Não.  
**Oleksandr Saienko:** Good. So I will start timer 30 minutes timer. If you have any questions or any issues feel free to ask here in a background so let's try to implement this auto encoder. really important to understand how auto encoder kind of works under the hood because it it will provide you much more intuition for our next models because there is a different kind of variations of auto encoder like masked out encoder and auto encoder techniques kind of one of the techniques to edings techy for generes. Great.  
**Apresentação de Oleksandr Saienko:** Tur Tur Er  
**Oleksandr Saienko:** Great continue. Any questions? Sorry, let's review this lab. You hear me? All good. Yeah. Is it this lab is so successful? So I see a lot of thumbs up.  
   
 

### 01:20:24 {#01:20:24}

   
**Oleksandr Saienko:** Yeah.  
**Apresentação de Oleksandr Saienko:** Er  
**Oleksandr Saienko:** Ok. Let's review this lab. Okay. So this lab related to anomaly detection but as I said before it's really good to get more kind of intuition by using the slab because a lot of concepts from the slab is kind of reflected in in other areas. So that's the implementation of your encoder layer just two convolutional layers one flat layer and one den layer. So it's pretty simple and then for kind of to make it simple we just using two dimensional lat laten space. It's really easy to visualize because just two axis. Yeah. And pretty much the same architecture for a decoder layer. Yeah. So we have input layer with lated dimension size. We have dense layer which is kind of inverted copy of dense layer from your previews and part of the network from encoder. Yeah. So output shape is the same as input shape from encoder layer. Then we have this R shape which is kind of opposite option compared to flatten and to convolutional 2D transpose layer which is kind of opposite transformation to convolution and that's our decoder.  
   
 

### 01:22:40 {#01:22:40}

   
**Oleksandr Saienko:** Yeah. And finally we have combined both together. We have loss ms loss. So just to mean square error and that should by the way that should be much faster to convolve and this one is pretty important. So here we just trying to plot all of this values into two dimensional space. Yeah. But color of each pixel corresponding to our label. But our encoder actually have no idea what this digit is. So auto encoder uses just input image and it tries to recogniz sorry rebuild kind of the same picture by using only information and coded in this latent space. But as you can see all of this input reference samples corresponding for example to zero, they are kind of grow pretty much in the same space area. The same for one for se etc. So it's really compact representation of your input data and and you should be able to get the pretty much similar picture if you using this row data and apply kind of simple clustering algorithms like K means it will also show yeah  
**Danilo Castro:** Yeah. from the where each number is right because like they don't know that this is zero  
   
 

### 01:24:46 {#01:24:46}

   
**Oleksandr Saienko:** Ja. Ja. Exactly. Yeah, yeah, yeah. That's what I'm talking. So, uh auto encoder itself have no idea what this number is. But as you can see all of this because yeah, we are used the label to kind of use this as a color to understand where all of those labels are located. Yeah. So that was the question or Yeah. Yeah. Exactly. And I mean that this kind of very good showcase that in case if we don't have any label at all by using pretty simple clustering algorithms like Kustering you will be able to get those clusters also make sense Yeah, that's the idea. So it's kind of way how to reduce your dimension size from your input data and get this compact representation and that's pretty popular technique in in different areas. Ja. And the next the next example is what we are trying to achieve is to visualize this space. Yeah. So if we have two dimensions what if we just kind of generate just kind of points from the spa space just kind of scan all of the space and each our each point of the space we just use as a input for our decoder and visualize the output.  
   
 

### 01:27:15 {#01:27:15}

   
**Oleksandr Saienko:** Ja. And that's exact kind of picture. So by using decoder you can basically generate output image. Yeah. And that's a pretty good example. So you see that we have in this kind of set of values closes to minuses we have shapes pretty much kind of similar to zero. Yeah. In this space at two this is one nine etc. So it's pretty much good visualization on how this lat spac looks like.  
**Danilo Castro:** Very interesting how the ones becomes choose.  
**Oleksandr Saienko:** Ja that's and then there is a example how to detect anomalies. Yeah. So we can calculate so first of all we can kind of create distribution in this case we are using mean absolute error when there is a training clause distribution and we can calculate mean and standard deviation and then by using mean and standard deviation using 2 sigma or 3 sigma we can define a threshold and we can say is threshold of stuff after the threshold that probably not that is similar to our train data. Yeah. And that's a pretty good example.  
   
 

### 01:29:02 {#01:29:02}

   
**Oleksandr Saienko:** So we have original data set and reconstructed. You see that reconstruction losses lower than our thresold. So we can say that that's good that's follows the patterns in our data. This one also looks good. This one also looks good. This one as well. Okay. This one this one also almost very close to threshold but we can say that it's just inverted. Yeah. And here we have kind of five but it's even almost reconstructed but reconstruction loss is higher than thresold so more anomally here again you see that reconstruction losses much higher and even reconstructed image is really not something that is looks like original image again but the most interesting example if we inverted image in white digit on black background we are using kind of black color for digit itself and white background and see reconstructed image is totally different and reconstruction loss is pretty high and that's that's definitely anomalia that's not something that we're expecting Y and and noisy data. Yeah. So we have original image with kind of noisy data but you see that in the in reconstructed image it's it's not so noisy.  
   
 

### 01:30:59 {#01:30:59}

   
**Oleksandr Saienko:** It's even more or less looks like a six. Of course there is some distortion but but the noising it works basically construction is high because original image is quite noisy yeah so that's kind of way how to use auto encoders for to reduce noise in your Yeah. Any questions so far? just to provide you more idea. So auto encoder that's something that's even available in a big query. So you can use auto encoder in a bquery ml and you can create auto encoder by with stabiler data and it's pretty good for anomaly detection. also can create embeddings because basically this input layer sorry this bottle neck layer that talk about yeah this two floating point numbers is just basically it's embedding of your input data of course that's one of the way how to create embedding for your Any questions? All good. Great. So now then let's start a new topic. So we already explored the way how to work with tabular data, how to work with image data and but there is a variety of other data types and and there is a kind of pretty general idea of sequence data sequences And in our previous section we already explored that by using convolutional layers basically we are creating features so it's a feature extraction layer but what about other data types for example just time serious data or text.  
   
 

### 01:34:29 {#01:34:29}

   
**Oleksandr Saienko:** Yeah, text is also kind of sequence or audio or some kind of health care so that can be a time serious variety of different options for time serious data. So first let's talk about what is the sequence data and and what is the key difference between sequence data and other data types and how to prepare time ser for the modeling and then we try to apply classical approach for the sequence modeling that's our plan So that's pretty simple example. It's very intuitive. Yeah. So we have kind of for example IoT device and this device each second produces us for example temperature measurement, pressure and time stamp maybe but the key point that we have a order. and question okay let's assume that we are flipping coin fair coin and we flip in this coin we have value or tail and have a sequence data or not  
**Apresentação de Oleksandr Saienko:** Tá  
**Oleksandr Saienko:** please thumbs up if it's a thumbs down if no it's not a sequence Yeah, it it it's very confusing because it looks like a sequence data. Yeah, we have a value, we have a time stamp. But the key question is is this values is somehow related? They are not that they are totally independent because each time when you flipping fair coin there is no connection from the previous outcomes.  
   
 

### 01:36:49 {#01:36:49}

   
**Oleksandr Saienko:** So it's not really a sequence data because those results are there is no kind of dependency between those results. There is another example. Let each time when you are flipping the coin is some kind of damage kind of each time kind of more and more unfair coin and the probability for head and tails starts kind of shifting from equal distribution to kind of screwed one. Yeah. So we have original coin as a fair coin and then each time there is some kind of change and we can say that okay if this one the previous outcome showing the result that we can use somehow to get information about the next result that's order and basically we can get some useful information from previous values in that way we can say that's a sequence another common example language. Yeah. So we have a word and we have order meaningful order of all words and that's also a sequence data. What about images? This is the tricky one. We don't have actual time stamps here but the key point that each pixel is not so important in terms of location and kind of pixel itself but it's very important how they are related to or to neighbor pixels because feature what we learned on our that extracting features using pixels and if each pixel is related kind of we can extract information by using several pixels that's also kind of sequence so it's kind of bit tricky one but it's also a sequence data and basically that's why we are using windowing here Because that's that's  
   
 

### 01:39:38 {#01:39:38}

   
**Oleksandr Saienko:** a sequence. What about video? Yeah, we have set of pictures and we have a time stamps for each picture and definitely also a sequence and just quickly discuss input input value set of output values sequence to one when one sequence a input but output is just one value and sequence to sequence sequence sequence as a input and sequence as a output so there is a three types of this sequence to sequence models ok What kind of problem sequence problem translation? So it's definitely sequence to sequence because our original sentence and output sentence is just a sequence.  
**Danilo Castro:** Yeah.  
**Oleksandr Saienko:** What about image captioning? Is it one to sequence sequence to one or sequence to sequence?  
**Danilo Castro:** is a  
**Anderson Valerio da Silva:** Sequ sequ  
**Oleksandr Saienko:** It really depends. Yeah, because how we are talking about image we can talk about image just one object or that sequence of pixels.  
**Danilo Castro:** Yeah.  
**Oleksandr Saienko:** So it's tricky one. I agree. That's tricky one. But in that case we can say that okay image that kind of one object the output is just a sequence of description of this image.  
   
 

### 01:41:55 {#01:41:55}

   
**Oleksandr Saienko:** Yeah, that's the tricky one. I agree that but sequence to sequence here also can be an answer. I would say this one also tricky.  
**Anderson Valerio da Silva:** No.  
**Apresentação de Oleksandr Saienko:** Er  
**Oleksandr Saienko:** What about smart reply? you are writing an email and then you need to respond kind of sorry email and you need to respond and you see that smart reply so what kind of model can be used to generate the smartply Vai.  
**Danilo Castro:** sequence to one sequence of sentences give at least one option but you apply this a lot and I don't know like I think about sequence to one but a lots a lots of sequence to one to generate each one of the could be sequ sequence as well.  
**Oleksandr Saienko:** Yeah, that's also interesting because originally this kind of smart reply model was sequence to sequence but then it appears that it's much more cheaper to kind of create just  
**Danilo Castro:** Угуm.  
**Anderson Valerio da Silva:** Ia.  
**Oleksandr Saienko:** number of predefined pred what kind of index or say what will be the best reply from this available replies it's much cheaper instead of text generation we can use kind of text classification as a sequence to sequence  
**Danilo Castro:** Ja.  
**Oleksandr Saienko:** because by using sequence to sequence you can generate kind of much more precise let say smart reply messages but it's the cost of this model each time kind of generate reply and most of the replies will be very very similar so it's much more optimal to use this kind of classification so in general it's a sequence to one now yeah that's the variety of such examples for recommendation yeah so for recommendation again  
   
 

### 01:44:34 {#01:44:34}

   
**Oleksandr Saienko:** many possible options for example if it can be sequen to one just specific movie by using sequence as input that you already watch or for example you don't have history you just watched one movie and that's only one input yeah and another sequence to sequence so you have some historical records and model can suggest next sequence of movies to recommend there is a possible number of possible options here so it depends So back to our sequence data. So we have value we have another value and we have order and order is very important and let's talk about how to prepare training data set. So the key problem is that let you have historical records size of t historical records and you have a sliding window of size and it means that to training dat historical as your label as a value that you want to predict. Yeah. And you need to take some portion of historical records as a records to use to extract features. Yeah, sounds good. So there is the tricky part one. Let's say we want to predict the the last use the last value of this time serious data. as a label for training and in that case we can use all other historical records to extract features but problem is that ok in that case we have one record for training and definitely that's not something that we can use to train a good model we need at least maybe need use smaller window of size n  
   
 

### 01:47:27 {#01:47:27}

   
**Oleksandr Saienko:** to move this window each time. So let's say I have label here and that's my window size to extract features. I moved label my target that I want to predict. And then I need to move our window here. And in that way I can go from the beginning of my dat to the end and can create kind of number of rows to train my dat create my model. question what in case of using window size n and all my historical data is size t so many record i can create this approach for my training data set what is the kind of formula a b c or d Let's wait. Just you can type answer in our chat. Any guesses? It's also bit tricky. Yeah.  
**Danilo Castro:** Ja. B  
**Oleksandr Saienko:** Ja. Okay. Any other options? Any other guesses? Yeah. So, you are right. It's a B. Because let's say our n we take n higher than t in that case that will be kind of negative value that's why we have this marx zero so if n is too high zero training records we can generate.  
   
 

### 01:49:56 {#01:49:56}

   
**Oleksandr Saienko:** Yeah. t- n \+ 1\. So that's a number of record that we can create. That's a kind of more precise example. So we have time serious data here. We have price for example price for specific product. at time t so this kind of forecasting problem and we have time serious data we know that was before one minute before t9 and 10 minutes prior t0 so we have an record here as a window and that's our target and to create training dat need step of one record and move my window by one record and move my target by one record. So now I have another record. Now I'm trying to predict T1 but I already shifted my window by one starting from T1 to T10. So that's kind of we are moving this window in one dimensional space. in it's pretty similar that we explored and with convolutional neural network when we are moving our convolutional filter over the input image but that was in the 2D space but now we have one dimensional space yeah so and last record will be uh actually that's the last record of our data set because we should use label uh that we already Yeah.  
   
 

### 01:52:10 {#01:52:10}

   
**Oleksandr Saienko:** And all of the data for window corresponding to this label will be T sequence min one and T sequence min 10\. So that's our window. Does it make sense? Any questions on this? Yeah. Windows size, dat size we can generate training dat because if very high number of records that we can generate in that way will be not really high just few records for example if the window is comparable to to data set size if it's our but the question okay What if our window is too small?  
**Apresentação de Oleksandr Saienko:** Ora  
**Oleksandr Saienko:** Potentially we can generate much more records. We can move our window across all of the historical data and generate millions of records. For example, what will be the might be kind of potential issue here? Any guesses? If we are using window to extract features from historical data that is to small or even few records.  
**Danilo Castro:** you will not be able to predict anything going to be to um C.  
**Oleksandr Saienko:** Yeah. So in that case in when we are reducing window size we are losing information and if our window is too small we might be not able to catch the patterns in your time serious data if it's just one  
   
 

### 01:54:03 {#01:54:03}

   
**Danilo Castro:** Ja.  
**Oleksandr Saienko:** or two records there is no kind of much information from historically but it really depends it's just to kind of provide you more ideas around kind of edge cases. If if you want to use all historical records that there is no much records you can create but if you small will lose a lot of information from your historical records. Ok. So and that's the key question. What is the good size of our sliding window? Please thumbs up if you pretty much kind of maybe working specifically with time serious data please thumbs up. Depends on granularity definitely any kind of granularity because time serious data quite wide topic there is a just small exercise let say we have this water sprinkler so 180 in this area. Yeah. And just spread water and the question is you know the data is kind of periodic. So here rotation is one rotation per minute. So that's a period one rotation per minute. So water pressure and rotation speed is constant. What will be the good choice for sliding window in that case? Let's say we for example we are trying to create I don't know predictive maintenance model for this sprinkler and we have we are collecting let's say I don't know uh temperature maybe motor speed some some kind of matrix to to build our model and the question is ok what will be the good choice for sliding window b seconds yeah and any other guesses  
   
 

### 01:57:01

   
**Danilo Castro:** Well, I will guess 2 minutes.  
**Oleksandr Saienko:** minutes yeah so it's just more like for fun but to kind of discuss the the rotation per minut in one minute we can basically observe all of the possible positions of the sprinkler so probably at some positions there is maybe some  
**Apresentação de Oleksandr Saienko:** Ora  
**Oleksandr Saienko:** kind need all the all of the information from this window so that will be at least one minute from my experience that definitely not enough to build a predictive maintenance model but I would say minimum less than that window that will be not possible because definitely you will use you will lose data to build predictive maintenance model so the key option need from your kind of domain expertise you need to get understanding on data pattern proper windows tyle work a lot for example and there is a typical patterns we have hourly patterns each day let's say we have busy hours yeah then we have weekly patterns like business days weekends and yearly pattern so It really depends on what kind of model you want to build. You need to take into account this different patterns. Any questions so far? KK. What does it mean? Anderson. It's is it question?  
   
 

### 01:59:47 {#01:59:47}

   
**Anderson Valerio da Silva:** No, it's because you said that one minute is enough isn't enough to to get all data that you need to time series in that questions.  
**Oleksandr Saienko:** I I would say we need at least one minute, but definitely it's not enough.  
**Anderson Valerio da Silva:** Yeah.  
**Oleksandr Saienko:** I got it. Yes, thank you. Let's talk about time serious prediction. So the idea is that there is a different different type of time serious problems. There is a forecasting models when we are trying to predict something in the future. Let's say for retail you are trying to predict how many items will be sold next week, next month or next year based on your historical records. Yeah. But for example if we talking about fraud detection you have a transaction and this transaction happening right now and you need to decide is it franction or not franction so that's not really a forecasting trying to classify some event that is happening right now for in that case you can now casting con allation fricals need historical transactions particular user or also maybe add data related to trans historical transaction for this specific terminal ATM. Yeah.  
   
 

### 02:01:49 {#02:01:49}

   
**Oleksandr Saienko:** So that's another kind of type of time serious predictions. Another for exle if earthquake what will be the major in the let's say next 26 years if there is a chance that will be earthquake in next 26 years so you need to use kind of estimate this probability in the future and that's also time serious kind of starts on different techniques and there is a mini project so we will start with simple time serious datet with data exploration kind of exploratory data analysis dat is located then will feature engineering techniques then will work on modeling with bik ml by the way please thumbs up if you already working with buri ml models any kind of models no thumbs down if if not yet I'm just trying to Not yet. Ok. Yeah, because it's really so powerful service that nowadays it's you can create different kind of models at scale by using BQ ML. Even auto encoder as I said before can be used with B query and then as a final step we will try to implement time series models with kind of more advanced option. Ok. So we will work with stock prices from actually 10 years stock price data. It's almost 3 million records and so it contains multieries.  
   
 

### 02:04:23 {#02:04:23}

   
**Oleksandr Saienko:** It means that there is a S\&P 100 list. And for each of this record for example we have Google stock data starting from 20 to 2012 and we have two records close and open and close as far as I remember and then that's a picture showing that okay we can apply some moving average and there is a smooth trend. It's more like exploratory data analysis. So the key idea for feature engineering for time serious data is to extract features by using moving window. As I said before, we want to predict something in the future and we need to extract features from this sliding window or even several windows. So first step that we need to take is to split our data into train and test data sets. And with time serious data, it's a bit tricky because you now you shouldn't split it in a random way. You need to predict something in the future. And in that way your test data should be kind of temporal split. All test data should be located after the final date of your training data set. So that's the pretty common mistake when you just use time serious data and you create kind of random you create use random split for train and test data and in that case it will lead to target leakage.  
   
 

### 02:06:49 {#02:06:49}

   
**Oleksandr Saienko:** It might happen that you are trying to predict instead of predict in the future you are use data from future to predict something in the past which is totally doesn't make sense for real use cases. Yeah. So there is a technique to split this data set to train and test. So first we need to create a feature table we need to define windows size and that's the way how to create so original table in that case stock price data so we have a time stamp and we have a value and basically from this kind rec formate features in case historicals hereel want this label for need record prev another colum as a value from record this one so all of prev need as columns corresponding our label in that way then we can use those columns to create featuresy simple approach any question so Ok just take a more closer look on this datet so we have symbol actually it's kind of code for specific company we have a date and we have open price and we have close price and we have tomorrow close price so sequel statement to get information schema. So we have three columns here symbol it's basically code of this one of SNP company date time stamp and price itself.  
   
 

### 02:10:01 {#02:10:01}

   
**Oleksandr Saienko:** Ok probably maybe it makes sense to ok jump first just a bit of more details related to big query syntax there is a log function sequel function yeah that can be used to kind of shift our value by specific number of rows. So it's kind of analytical that can be used with analytical window function. For example here we use this over then partition by it means that each SNP company it's a separate time sequence and then order by that means that in in the sequence we are ordering all of the records by date in descending order it means that it's to get kind of the closest different kind of records different offset time offset related to your label. Yeah. So that's the kind of lacked value and let's jump to our first lab. So we need to go to time serious prediction folder. Let me open this lab. So this type tab lab is located in time series prediction folder. So first lap is data exploration. It's pretty simple lab. So only take part that you need to execute even if you don't want to play kind of implement this lab yourself in from the lab folder in any case you need to execute all of the cells because in that way we need to upload and extract all needed data to query because then we will reuse data for other labs.  
   
 

### 02:13:12 {#02:13:12}

   
**Oleksandr Saienko:** So let me go to this labs lab and quickly explore all of this cells. Yeah. importing all needed libraries and to work with a big quent actually with Jupiter notebook there is two possible options how to work with a big we can use kind of build in command but in this specific way we will use client There is a magic cell that is kind of hck and it will allow us to use Python variables inside sequel to add it inside sequel query. It's just for demo purpose. sequel injection it's not a good practice but just to simplify this lactly use python variables in a sequel statements ok so here we just need to create datet in a big query then in that case we are using bash command and big qu BQ it's a B query utility command so that's our output table we specifying schema here and then what we running is we're trying to kind of unzip a table CSV file. So there is a test data data set that is located inside stock src zip files but we will use only this actually yeah so currently we will use only price history. Yeah. And then the idea is that we unzipping this file then we need to copy it to Google cloud storage.  
   
 

### 02:15:49 {#02:15:49}

   
**Oleksandr Saienko:** Here the command JS using JS util is just copying from local storage to Google Cloud storage and there is a command to basically load this CSV file to a bquery table. So in that way in the same way we are loading EPC it's kind of details about per company details let say and we are creating another table and that's pretty much the same logic to create S\&P500 table so we will explore content of this table laters just command to create those tables. may execute that take not so then we need to explore the price history table utility command execute sequel statement using client and that's the qu itself and we are using python format it's kind of all the way on how to use f string and this symbol it's basically the way how to specify specific company and only single time serious data in that case we want to get data frame and the output of this method will be a pandas data frame and then we will get this data frame and we will use it to create this kind of moving average window that we have close rolling and Yeah. So I would suggest let's take maybe 20 minutes break not break but just let's try to execute the first lab and then we will discuss if is any questions and then we will go to the next.  
   
 

### 02:18:29 {#02:18:29}

   
**Oleksandr Saienko:** Any questions so far? Ok. So I will question.  
**Danilo Castro:** No.  
**Oleksandr Saienko:** Ok. Good. Ok. Then I will set a timer. Happy Coring. Так. Great. Let's continue. So please thumbs up if already final this lab. Yeah, all good. Ok, let's review this lab and talk about the datet that we have now.  
**Apresentação de Oleksandr Saienko:** Er  
**Oleksandr Saienko:** So this lap is basically more like a exploration of the data that we have. So after you executed this threeell cells, you should be able to find this data set in your big query. So if you go to Google Cloud console big query, just type BQU or open BQY tab. Yeah, you should be able to find this stockc dat and there is a few tables. table historical records price history table it contains symbol corresponding to company contains time stamp date open price and close price pretty simple just a historical data also you can find S\&P500 more on the symbol and corresponding company full name so kind of dictionary and also industry is it energy or something else another table it's like additional features so again we have a date we symbol and then as far as I remember  
   
 

### 02:42:34 {#02:42:34}

   
**Oleksandr Saienko:** that's involved sorry earning per share and predicted and and real one I don't remember exact abbreviation but yeah earnings per reported and predicted. Yeah. And surprise that's also kind of matric that depends on those two. I'm not a big expert in stock market prices, but let's work with this data just as a kind of toy data set. So that's let's jump back to our notebook. Ok. So then let's take a quick look on the schema. So this three tables and corresponding data types. So EPC table we have date type for date company name and symbol and the surprises string data and reported EPC earnings per share consensus EPCs flaw numbers data types. Yeah. So price history basically symbol first field is symbol corresponding to kind of company abbreviation date for the specific price history record open and close to floating point numbers and S\&P 500 just more like a details about the industry for this specific company. So then we can just explore chart time chart for the specific company. In my case it's for Google from 202 to 2012 and then you see that we can use a smooth window.  
   
 

### 02:45:07 {#02:45:07}

   
**Oleksandr Saienko:** of 100 records mean value so make it kind of more clear to analyze the trend the next one is that that's an example of how to compare two companies sorry no it's not yeah so it's a kind of SP price compared to Google. So that's total and this specific range. Yeah, it's more like visualization for different companies or for example this one is for IBM. SNP price and IBM price there is a comparison here. Ok. So the next statement so we are using this kind of magic cells. So this by using this command you can use bquery sequel statements and output of this bquery sequel statement will be placed into a data frame. So it's kind of built in to Jupiter notebook. We are using command table expression here. So here aggregated and then there is different charts related year over year percentage increase. For example here you can see what the difference of current year compared to previous year kind of percent increase. So that's for different companies. So it's more like a exploration stock. So this one is for Yahoo.  
   
 

### 02:47:34 {#02:47:34}

   
**Oleksandr Saienko:** That looks pretty interesting. IBM stock price. So there is also total SNP companies list divided by different industries. And the final kind of chart aggregate per different industry and you can see that there is a quite interesting event happening here. Most of the companies goes down and then so that's more like a visual exploration of this chart and this one is more like a smooth charts. So it's just to understand the data itself. because will use data for the next laps. Any questions so far? Maybe any insight that you found interesting from dat? Ok. So then let's jump to another to a new topic.  
**Apresentação de Oleksandr Saienko:** O que é  
**Oleksandr Saienko:** Let's discuss then about feature engineering on time serious data because that's pretty complex actually topic.  
**Apresentação de Oleksandr Saienko:** Tam  
**Oleksandr Saienko:** There is a variety of different approaches here but let's start with something pretty kind of simple way. So now we have a data in our big query. The first question is okay how to create the features and what will be the potential kind of issues with different approaches.  
   
 

### 02:50:06 {#02:50:06}

   
**Oleksandr Saienko:** So we have our time serious data in this kind of way that we have value versus time. Yeah. And after feature engineering, we should have our training data set which contains our label that we want to predict and all of the features that we can use for for model training as a input. But let's assume that we have for example data from retail or something and we have one customer that have only three historical records. Another customer six historical records. That's pretty common situation. Yeah, we have different number of records per customer. So how to make it kind of the way how we can use this data with different number of time series. rows per each group to make it kind of possible to use for modeling create features because as remember even for neural network we have predefined shape number of input neurons so there is a two common approaches one approach is cutting and pudding. That's basically the same way that we discussed. First we need kind of transpose data. We have a label and then we just need to create column one hour prior. So corresponding this label then two hours prior three and four.  
   
 

### 02:52:30 {#02:52:30}

   
**Oleksandr Saienko:** Yeah. So that's kind of looks like a transposed matrix here. So now we have four features and that we can use to predict our label. Looks pretty simple. Yeah, but now let's imagine that we have only three records. We don't have any data for four hours prayer. How we can deal with that? What will be the possible options to kind of use this record to train model as well? Any ideas? No. Ok. Let's take the look on the first pretty intuitive approach. So let's just to put some kind of empty value. So that's approach called padding. We can add pad to the this previous four hours record. Ja. Or another approach we can just shift all of the records and put pad on first column. So that's kind of way which is looks not really good. Yeah. But that's kind of way to impute missing value and use it as a feature.  
   
 

### 02:54:32 {#02:54:32}

   
**Oleksandr Saienko:** But the most common approach for time series is to use instead of using raw features to use kind of aggregated matrics, summary statistics. If we talking about time serious data specifically instead of using CR data we can in this specific time window we can calculate different statistics like a mean value minimum value maximum value standard deviation z score there is a variety of different aggregation matrics that we can calculate and use those matrics as a features like PR min priek et foruster for one week we have kind of for prev week we can have 10 records for previous for this week we have x10 times more records yeah so that's why agregate intuitive approvo kind of different number of records. Does it make sense? Any questions so far? Yeah, great. So in that way actually we can create features. Yeah, that's cool. How to create such features using B. So there is the technique itself like more general terming but in case of series is just simply aggregating features to remove this kind of time information. So in sequel in a big qu sequel first you need to define a window that's our window that we are using to aggregate and create those statistics in that case we are using partition by symbol so we treating each company as a separate time series inf ordering all of the records by date in that case default order is ascending and then we can specify basically our when where our window will start and end compared to current record.  
   
 

### 02:57:31 {#02:57:31}

   
**Oleksandr Saienko:** So in that case between prescending and oneending it means that we have a record current record and our window will be from 1%ing to 5%ing. So that that's our size of the window and inside this window we will calculate aggregation matric. In our case here first one is minimum and this window moving for each record depends on our kind of label. So in that way we can create a feature close mean prior 5 days. Yeah. And in that case it actually doesn't matter.  
**Apresentação de Oleksandr Saienko:** Er  
**Oleksandr Saienko:** If inside this window we we have maybe one record, two record, 10 records, what else? will get minimum value in that in pretty similar way we can create another window partition by company order by date but you see that now we have window  
**Apresentação de Oleksandr Saienko:** Ora  
**Oleksandr Saienko:** kind of bigger 10 20 days instead of 5 days from 1%ing to 20%ing So and we can use average to create this feature and this feature name will be close average prior 20 days. So that's that's the way how to use big query with analytical windowing functions to create features for our time serious model.  
   
 

### 02:59:41 {#02:59:41}

   
**Oleksandr Saienko:** Any questions so far? Ja, great. But sometimes you see that that way actually works but in that case we are actually missing kind of original values are not preserved. creating kind of summary statistics but at some kind of use cases probably we need to work with original data and order of this record also might be important in a big query there is a way how to get original values but instead agtics array specif named array agg thumbs up how many of you familiar with working with please thumbs up and thumbs down if something toally So I guess then you should be familiar with a term called nested fields repeated fields nested repeated fields. kind of structure that looks not like a flat table but more like a base structure. So inside one column you can use kind of nested repeated fields and even so the easiest form is just an array. So in in your column type can be an array. Yeah. And then you can use this array to extract all of the values and iterate or all of the values for example. So it's much more it's kind of extended way to work with tabular data and that's why we have this RA agg.  
   
 

### 03:02:20 {#03:02:20}

   
**Oleksandr Saienko:** So in that way by using this window you can create a column that basically will contain row values as array. So this field is close values prior 260 because we are using 260 from one 260 prevs so we get this value not aggregate value but just array of row values and that's pretty flexible But another pretty interesting point is that okay in our original data we have a stock price but our business goal is to understand where to buy and where to sell. Yeah. So we need to understand is it growing and predict is it is the probability that price will grow or or it will down. In that case probably it makes sense to frame this specific problem not regression not predict price itself but predict the delta the change so we can normalize price and we can say that okay if it's decreasing by 1% then it's we going If increasing then we growing if there is no change if it's like in between this range then we can say that we are kind of stable and instead of predicting price itself we can frame it as a classification task and our label will be this out down up or stay yeah so it's kind of very obvious that that's ah another point that it's much easier to to combine different companies because stock price itself compan oh growing company down easier what will be the best choice to to buy or to sell that's the the whole point so it means that we can apply feature engineering techniques to target as well And we that's pretty common approach as well to to kind of convert regression  
   
 

### 03:05:39 {#03:05:39}

   
**Oleksandr Saienko:** or to classification task. There is one pretty interesting example from my practice. That was several years ago. I worked in my previous company and I worked on a specific use case where target was angle. So that was a specific telecouse case and antenna in a cell tower there is a direction kind of azimut from to 360 and I help to build kind of investigate the problem with the with the model that was built by B accuracy very bad ands that regression model to predict target and target is angle is not reallyous value because differ from zer and 360 iser RMS form that was the problem and solution that instead of predicting the range from to 260 just converted it to multicass task to predict angle with a step of 5 degrees 5 degrees that granularity and the result was totally kind of different classification approach worked just pretty good.  
**Apresentação de Oleksandr Saienko:** Tro  
**Oleksandr Saienko:** Yeah. So that's I mean that each time just double check maybe there is a better approach to reframe your problem or maybe kind of apply feature engineering techniques to your target as well.  
   
 

### 03:08:11 {#03:08:11}

   
**Oleksandr Saienko:** Does it make sense? Great. And let's jump on the next lab. So now let's try to create the features by using big quy. So let me open the tab. So let's start with the feature engineering for time series. There is a pretty cool visualization just to understand what the our feature window and what's the our label. Yeah. So again our magic cell to to be able to use Python variables in a sequel statements. Then let's create a datet. Sorry is the same just because data set already exist. just yeah so yeah because I executed this twice so the idea that our feature engineering output let's say will be located into a different data set called stock market is just to create this datet itself and ok let's explore what number of That's the number of records in this S\&P500. It seems that I have loaded data two times. That's why I have 1000 records here. Okay.  
   
 

### 03:10:25

   
**Oleksandr Saienko:** And now let's create a table which is price history delta. That's exactly what we talked. So probably better to reframe this problem. Yeah. So now we have a kind of delta value compared to kind of between open or not it's tomorrow close and close. We have this delta values. So let's probably take another 20 minutes. I would suggest you to go through through this notebook to understand what the typical feature engineering process and maybe you can suggest additional features waste on your experience and ok and then we will review this notebook and our Next build. So I will set a timer on 20 minutes to work on this notebook. Any questions so far? Great. Let's continue.  
**Apresentação de Oleksandr Saienko:** Ó  
**Oleksandr Saienko:** Any questions? Let's review the slab kind of more. Let's take a more closer look. So we started with this the exploration of the datet we have actually quite a lot of records from price history also we have kind of datet with additional information about industry per each company creating a table to calculate a delta price history delta between tomorrow close and current one.  
   
 

### 03:33:42 {#03:33:42}

   
**Oleksandr Saienko:** from price history and kind of there is qu that you can see here it's tomorrow close minus close as a tomorrow close and close value and that's the the way how we can check what what this column values here Then we can calculate the averages just to double check aggregate on full data set just to understand the values and the next step is quite important because here we are trying to create features time serious features and for this purpose we are using analytics functions or or windowing functions, window functions. Yeah. in a big query it's very powerful feature that is allowing us to to kind of use sequel to create different aggregation over different windows and we even can kind of automate this process because here we are using python method get window function that is there is input attributes here aggregate function which one which function we want to use and number of days it's basically our window size and here we just creating kind of part of sequel statement you see that we just using string to to window function like partition by over date and number of days that's basically our parameter input parameter and the aggregation function itself so that's a helper method to create parts of our final statement and here we just creating two nested loops so we have iterating of different aggregation functions which is just a list we have four different functions mean max average and standard deviation and different window sizes so we have one week currently it's kind of five and sizes and actually here we have list that are kind of adding appending this list all of the combinations while itating over loops n loops  
   
 

### 03:37:14 {#03:37:14}

   
**Oleksandr Saienko:** and final concaten all of the parts all of the elements from this list and that will be our final kind of sequel statement which will contain all different combinations related to window functions with different aggregation techniques. a final kind of as a way to check there is a preview method that is showing 100 first kind of characters here. Yeah, because it's a string. So as you can see we have minimum over five records here five days there is a feature close mean prior 5 days there is another feature close prior 20 days etc etc so that's kind of different combinations that was generated by this kind of automation sequel generation automation ok So then we want to add also row values. Why we need this? Because in our next labs, we also want to use kind of automated feature engineering approach and one of the option actually something that is required for recurrent neural network as a input. data. So we have a lot of different features here. Yeah. So we have symbol date because symbol we need symbol because it's kind of number so it's a multi serious problem. So we have number of time series per each company and we have a date and open close.  
   
 

### 03:39:39

   
**Oleksandr Saienko:** kind of data from our original datet but also you see that we have created quite a lot of features additional different aggregation statistics also there is a raw data from this specific 260 days window that will use later. on the market is just number of real records from historical data. I guess that's the should be the same. Ok. And now let's create a target. So we need to create this kind of normalized price change. So it's basically min scaling here and then we are using percent kind of of of change normalized change. In that case you see that we have something kind of assert statement just to check there is no kind of such big value here just to to test the results. Yeah, that's the way have to create this by using Python. So sorry not visualizing kind of f string here old way of string. And also SP SP changes kind of subquery. So as a total sorry as a final table you see that we actually just added few more records related to normalized change. For some reason I see none here probably is no is no data here that's interesting.  
   
 

### 03:42:31 {#03:42:31}

   
**Oleksandr Saienko:** probably that's just need to filter this stuff and finally we are using the way how to convert our price change kind of normalized prime change into three different classes down up and stay so that's exact statement that we are using to add this kind of Yeah. And and basically that's the where is sorry. Yeah. So that's the check the columns that we have and the direction. And as you remember we have also this EPC table which contains additional information which is reported earned like additional features I would say let's say yeah that's the way how to additional features just to join this specific date from just additional table. So in that way we can kind of enrich our features with a new additional data and that's our final data set.  
**Apresentação de Oleksandr Saienko:** Tro  
**Oleksandr Saienko:** So now we have additional featured change. have a company we have industry from this SNP datet then we have direction which is kind of way that we converted our normaled change into three different classes and three additional features from additional datet that we just joined in the prev yeah so we have a lot of additional features here double check statistics how many down classes stay classes up classes per this datet just count and there is a feature exp ex exploration so for each feature you can just choose specific field and check what is the distribution distribution that calculated more meaningful stuff because if you will see kind of single value that probably feature doesn't make sense there is a different distribution between different features that we created average  
   
 

### 03:45:48 {#03:45:48}

   
**Oleksandr Saienko:** close price versus day of week etc distribution for different months different quarter of the year so now we have this data set that contains quite a lot  
**Apresentação de Oleksandr Saienko:** Ora  
**Oleksandr Saienko:** other so far sounds good all good finally let's try to build a model that's our goal to predict price and and get some value of final presentation for is how to create a model Bury. Okay. Time series with a bik ml time series modeling. said before qu it's very powerful nowadays you can create almost any kind of model with a big query and the another benefits is that you don't need to move data outside the bquery if you have all your data in in bquery already then it's kind of pretty good approach to use bqu ml So model we can use ml and syntax is create model and then we need to specify the kind of datet and the model options in our case remember that we want to use logistic regression because we created kind of we framed our data set as a classification task not a regression so that's why we can use logistic regression here and then in input label column so there is a direction which is basically our target that's the column that we want to predict so that's our label column and then we need to specify all our features we created in our prev.  
   
 

### 03:48:46 {#03:48:46}

   
**Oleksandr Saienko:** So the tricky part here it's more like a simplification but I would suggest you can play with this as well is just the way how we are split data set into train and test part because we already created a feature in that way that that is kind of time independent potentially actually remember that we can use this farm symboling our company so we can use part of companies to train our model and another for test so it's it's kind of approach which is more like a playground scenario data from all companies to train your model and to use this model to predict future but in our scenario that's kind of way to simplify this stuff so now Sorry, I miss my slides. Yeah. And of course you can add additional soron I don't see my slides. Yeah. So and now you even can create more parts here. So you can play with different model types. Sorry instead of classification you also can try to create a linear regression and for linear regression of course you need to change also your our target. So instead of using this classes we can use just normal change and also need to but keep in mind that you should exclude other features that is kind of created by using this normal change.  
   
 

### 03:51:25 {#03:51:25}

   
**Oleksandr Saienko:** You see that you should avoid to add because direction is directly created from this normalized change and you will get target leakage. Yeah. And that's it. Let's try to jump on the last notebook and that's our final love for today. And I hope tomorrow we will get a good model to predict stock prices. more so next lab is modeling bll there is a notebook 3 modeling bll time series prediction bquery and then also will addl So we need to create a data set here feature table. Yeah, there is a just cell to review our data set. That's all of our features that we created on a previous step. And in this scenario we have direction up or down and that's a basically sequel statement to create our model that approach that we are using here we just take set of features and trying to predict direction as a classification problem. Ja. And in the big query also there is a build in evaluation functions and you can get all of the matrics related to model itself like precision, recall, accuracy, F1 score, log loss, RC and as you can see actually not really a good model. will discuss moreails tomorrow. So you can get more details about training info. So the all of the iterations how model was trained you can check evaluation loss and training learning rate duration of each step and create a kind of simple benchmark.  
**Apresentação de Oleksandr Saienko:** Tú  
**Oleksandr Saienko:** So another option this is different there is a percentage of this stuff would suggest yeah have few more minutes let's start this lab and tomorrow we will discuss results and also tomorrow we will try use auto which is pretty buil kind of simplify all of this model training process but the most interesting part tomorrow will be on how to use and neural networks for time series moding ok any questions so any  
**Apresentação de Oleksandr Saienko:** Er  
**Oleksandr Saienko:** maybe you have some kind of similar cases okay then that's all  
**Pedro de Abrantes Fernandes:** M.  
   
 

### A transcrição foi encerrada após 04:11:45

*Esta transcrição editável foi gerada por computador e pode conter erros. As pessoas também podem alterar o texto depois que ele for criado.*