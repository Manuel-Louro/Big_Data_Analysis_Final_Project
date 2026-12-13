# Databricks notebook source
# DBTITLE 1,Introdução
# MAGIC %md
# MAGIC ### <font size="6"><b>Text Mining on Mental Health</b></font>
# MAGIC
# MAGIC
# MAGIC **BigDataCompany, Lda.**
# MAGIC
# MAGIC **Contacts:** 
# MAGIC
# MAGIC Email: BigDataCompany@enterprise.pt
# MAGIC
# MAGIC Phone: 931 423 859
# MAGIC
# MAGIC As requested by the client, this project is meant to be both an assessment of the emotional state of social media posts and a prototype that helps monitor mental health signals at scale.
# MAGIC
# MAGIC To do that we work with two datasets:
# MAGIC
# MAGIC * `mental_health.csv`: around 43 thousand social media posts, each labelled with one of six emotions (Positive, Neutral, Anger, Depression, Sadness and Anxiety)
# MAGIC * `twitter_graph.csv`: follow relationships between Twitter (X) accounts, with follower counts and verified-account information
# MAGIC
# MAGIC We had two main objectives. On one side, we explore the emotional content of the texts and train an emotion classifier. On the other, we study the structure of the account network. At the end we bring everything together in a small streaming component that simulates the continuous arrival of new posts and classifies them in near real time.
# MAGIC
# MAGIC
# MAGIC **Notebook structure:**
# MAGIC 1. Environment setup
# MAGIC 2. Loading the data
# MAGIC 3. Cleaning and preparation
# MAGIC 4. Exploration with DataFrames and Spark SQL
# MAGIC 5. Emotion classification with Spark MLlib
# MAGIC 6. Graph analysis
# MAGIC 7. Spark Streaming
# MAGIC 8. Conclusions
# MAGIC
# MAGIC **Group:** Carolina Gonçalves (20241924); Teresa Vasconcelos (20241864); Matilde Rodrigues (20241873); Rita Rodrigues (20241871); Manuel Louro (20241861)

# COMMAND ----------

# DBTITLE 1,Secção 1: Preparação do ambiente
# MAGIC %md
# MAGIC ## 1. Environment setup
# MAGIC
# MAGIC We start by importing the PySpark functions we will need throughout the work and we fix the seed at 67 in every step that involves randomness. Using the same seed every time guarantees that results are reproducible, both in the train/test split and in the model comparisons.

# COMMAND ----------

from pyspark.sql.functions import col, trim, desc

# COMMAND ----------

# DBTITLE 1,Secção 2: Carregar textos
# MAGIC %md
# MAGIC ## 2. Loading the data
# MAGIC
# MAGIC The first file, `mental_health.csv`, contains social media posts already labelled with one of six emotions. We load it with Spark and immediately look at the schema, the number of rows, and a sample of the data.

# COMMAND ----------

caminho_textos = 'file:/Workspace/Users/manuel.glouro@gmail.com/Big_Data_Analysis_Final_Project/mental_health.csv'

textos = spark.read.csv(caminho_textos, header=True, inferSchema=True)
textos.printSchema()
print('Total de textos:', textos.count())
textos.show(5, truncate=40)

# COMMAND ----------

# DBTITLE 1,Secção 2: Carregar grafo
# MAGIC %md
# MAGIC The second file, `twitter_graph.csv`, describes relationships between Twitter accounts: each row is a link from one account (Source) to another (Destination), with attributes for both, such as follower counts. Because account identifiers are very large numbers, we read everything as text to avoid precision errors.

# COMMAND ----------

caminho_grafo = 'file:/Workspace/Users/manuel.glouro@gmail.com/Big_Data_Analysis_Final_Project/twitter_graph.csv'

arestas = spark.read.csv(caminho_grafo, header=True, inferSchema=False)
arestas.printSchema()
print('Total de relacoes:', arestas.count())
arestas.show(3, truncate=15)

# COMMAND ----------

# DBTITLE 1,Secção 3: Controlo de qualidade
# MAGIC %md
# MAGIC ## 3. Cleaning and preparation
# MAGIC
# MAGIC Before any analysis, we check for missing values and duplicated posts. Duplicates would bias both the exploration and the model, so this is the first quality control.

# COMMAND ----------

print('Missing Text:', textos.where(col('Text').isNull() | (trim(col('Text')) == '')).count())
print('Missing Emo:', textos.where(col('Emotion').isNull()).count())
print('Dup Text:', textos.count() - textos.select('Text').distinct().count())

# COMMAND ----------

# DBTITLE 1,Secção 3: Transformações defensivas
# MAGIC %md
# MAGIC The data arrives reasonably clean, but we still apply defensive transformations: we keep only one copy of each text and remove extra whitespace. At the end we confirm that all six emotions are still present.

# COMMAND ----------

textos_limpos = textos.dropDuplicates(['Text']).withColumn('Text', trim(col('Text')))

print('b4 cleaning:', textos.count())
print('after cleaning:', textos_limpos.count())
textos_limpos.groupBy('Emotion').count().orderBy(desc('count')).show()

# COMMAND ----------

# DBTITLE 1,Secção 3: Auditoria manual
# MAGIC %md
# MAGIC One last quality control, done by hand: we read a random sample of posts and check that the label makes sense. Labelling emotions is subjective (the same text can read as Anger or as Sadness), so debatable cases are expected, but this quick look gives us confidence that the labels are safe to use as ground truth for training.

# COMMAND ----------

from pyspark.sql.functions import rand

auditoria = textos_limpos.orderBy(rand(seed=67)).limit(12).orderBy('Emotion')
auditoria.select('Emotion', 'Text').show(12, truncate=150)

# COMMAND ----------

# DBTITLE 1,Secção 4: Vistas temporais
# MAGIC %md
# MAGIC ## 4. Exploration with DataFrames and Spark SQL
# MAGIC
# MAGIC To explor the data we use Spark SQL. We register both datasets as temporary views and run the queries against them.

# COMMAND ----------

textos_limpos.createOrReplaceTempView('textos')
arestas.createOrReplaceTempView('arestas')
print('Vistas temporais criadas')

# COMMAND ----------

# DBTITLE 1,Secção 4: Distribuição
# MAGIC %md
# MAGIC The first question is the obvious one: how are the six emotions distributed, and how much does each one weigh in the total?

# COMMAND ----------

spark.sql("""
    SELECT Emotion, COUNT(*) AS total,
           ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS percentagem
    FROM textos
    GROUP BY Emotion
    ORDER BY total DESC
""").show()

# COMMAND ----------

# DBTITLE 1,Secção 4: Comprimento
# MAGIC %md
# MAGIC The second question is about the content itself: do texts carrying different emotions also differ in length? We compare the average number of characters and of words.

# COMMAND ----------

# DBTITLE 1,Comprimento por emoção
spark.sql("""
    SELECT Emotion,
           ROUND(AVG(LENGTH(Text)), 0) AS comprimento_medio,
           ROUND(AVG(SIZE(SPLIT(Text, ' '))), 1) AS palavras_medias
    FROM textos
    GROUP BY Emotion
    ORDER BY comprimento_medio DESC
""").show()

# COMMAND ----------

# DBTITLE 1,Secção 4: Gráficos
# MAGIC %md
# MAGIC To make the data easier to read, simple images help. We move the aggregates to pandas and produce two quick charts with matplotlib.

# COMMAND ----------

# DBTITLE 1,Gráfico da distribuição
import pandas as pd
import matplotlib.pyplot as plt

contagem = textos_limpos.groupBy('Emotion').count().orderBy(desc('count')).toPandas()

plt.figure(figsize=(8, 4))
plt.bar(contagem['Emotion'], contagem['count'], color='steelblue')
plt.title('Number of texts per emotion')
plt.show()

# COMMAND ----------

# DBTITLE 1,Secção 4: Gráfico palavras
# MAGIC %md
# MAGIC The same for the average number of words per emotion, which helps show where the length differences come from.

# COMMAND ----------

# DBTITLE 1,Gráfico de palavras médias
comprimento = spark.sql("SELECT Emotion, AVG(SIZE(SPLIT(Text, ' '))) AS palavras_medias FROM textos GROUP BY Emotion").toPandas()

plt.figure(figsize=(8, 4))
plt.barh(comprimento['Emotion'], comprimento['palavras_medias'], color='darkorange')
plt.title('Average words per emotion')
plt.show()

# COMMAND ----------

# DBTITLE 1,Secção 4: Psicologia
# MAGIC %md
# MAGIC ### A reading through psychology
# MAGIC
# MAGIC The length of the texts raises a question from psychology. The literature calls rumination the tendency to go over and over the same negative thoughts, and in writing it shows up as long texts centred on the self. There is also a classic result from James Pennebaker's studies on expressive writing: frequent use of first-person pronouns, such as "i" and "my", is associated with negative affect.
# MAGIC
# MAGIC We start with the pronouns: we count occurrences of "i", "my", "me" and "myself" per 100 words of each emotion, using word boundaries to avoid false positives.

# COMMAND ----------

# DBTITLE 1,Pronomes na primeira pessoa
spark.sql("""
    SELECT Emotion,
           ROUND(100 * SUM(
               SIZE(FILTER(SPLIT(REGEXP_REPLACE(LOWER(Text), '[^a-z ]', ' '), ' '), p -> p IN ('i', 'my', 'me', 'myself')))
           ) / SUM(SIZE(SPLIT(Text, ' '))), 1) AS pronomes_por_100_palavras
    FROM textos
    GROUP BY Emotion
    ORDER BY pronomes_por_100_palavras DESC
""").show()

# COMMAND ----------

# DBTITLE 1,Secção 4: Ruminação
# MAGIC %md
# MAGIC And for rumination, the content: which words dominate the Depression texts? We split those texts into words, remove punctuation and stop words, and count the most frequent ones.

# COMMAND ----------

# DBTITLE 1,Palavras frequentes na Depression
from pyspark.sql.functions import explode, lower, split, regexp_replace, length
from pyspark.ml.feature import StopWordsRemover

stopwords = StopWordsRemover.loadDefaultStopWords('english')

palavras_dep = textos_limpos.where(col('Emotion') == 'Depression')
palavras_dep = palavras_dep.select(explode(split(lower('Text'), ' ')).alias('palavra'))
palavras_dep = palavras_dep.withColumn('palavra', regexp_replace('palavra', '[^a-z]', ''))
palavras_dep = palavras_dep.where((length('palavra') > 2) & ~col('palavra').isin(stopwords))

palavras_dep.groupBy('palavra').count().orderBy(desc('count')).show(15)

# COMMAND ----------

# DBTITLE 1,Secção 4: Valência e ativação
# MAGIC %md
# MAGIC ### Valence and arousal
# MAGIC
# MAGIC To close the psychological reading, we group the six emotions in Russell's circumplex model, the classic reference in the psychology of affect: each emotion is described by two dimensions, valence (how positive or negative) and arousal (the level of energy/agitation). The map is useful because the two negative quadrants call for different responses: high arousal (Anger and Anxiety) is a state of distress and alertness, while low arousal (Depression and Sadness) is a state of withdrawal and apathy.

# COMMAND ----------

# DBTITLE 1,Quadrantes do circunplexo
spark.sql("""
    SELECT
        CASE WHEN Emotion = 'Positive' THEN 'positiva' WHEN Emotion = 'Neutral' THEN 'neutra' ELSE 'negativa' END AS valencia,
        CASE WHEN Emotion IN ('Anger', 'Anxiety') THEN 'alta' WHEN Emotion = 'Positive' THEN 'moderada' ELSE 'baixa' END AS ativacao,
        COUNT(*) AS total,
        ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS percentagem
    FROM textos
    GROUP BY valencia, ativacao
    ORDER BY total DESC
""").show()

# COMMAND ----------

# DBTITLE 1,Secção 4: Gráfico do circunplexo
# MAGIC %md
# MAGIC The same picture as a chart: each emotion is placed on the circumplex, with the bubble size proportional to the number of texts in that class.

# COMMAND ----------

# DBTITLE 1,Circunplexo de Russell
import pandas as pd
import matplotlib.pyplot as plt

contagem = textos_limpos.groupBy('Emotion').count().toPandas()

circunplexo = pd.DataFrame({
    'Emotion': ['Positive', 'Neutral', 'Anger', 'Anxiety', 'Depression', 'Sadness'],
    'valence': [0.8, 0.0, -0.7, -0.5, -0.8, -0.6],
    'arousal': [0.6, 0.0, 0.8, 0.7, -0.6, -0.4]
})
circunplexo = circunplexo.merge(contagem, on='Emotion')

plt.figure(figsize=(7, 6))
plt.scatter(circunplexo['valence'], circunplexo['arousal'], s=circunplexo['count'] / 10, alpha=0.5, color='indianred')
for _, ponto in circunplexo.iterrows():
    plt.annotate(ponto['Emotion'], (ponto['valence'] + 0.04, ponto['arousal'] + 0.04))
plt.axhline(0, color='gray', linewidth=0.5)
plt.axvline(0, color='gray', linewidth=0.5)
plt.title('The six emotions in the Russell circumplex')
plt.xlabel('valence')
plt.ylabel('arousal')
plt.show()

# COMMAND ----------

# DBTITLE 1,Secção 4: Primeira olhada à rede
# MAGIC %md
# MAGIC To close the exploration, a first look at the network itself: how many accounts take part in the relationships, and how many appear as verified. These numbers return in Section 6, where we analyse the graph in depth; there we also normalise the account identifiers, which arrive in mixed formats, so these first counts are a rough approximation.

# COMMAND ----------

# DBTITLE 1,Contagens e contas verificadas
spark.sql("SELECT COUNT(*) AS relacoes, COUNT(DISTINCT Source) AS contas_fonte, COUNT(DISTINCT Destination) AS contas_destino FROM arestas").show()

spark.sql("SELECT `Source Verified` AS verificada, COUNT(DISTINCT Source) AS contas FROM arestas GROUP BY `Source Verified`").show()

# COMMAND ----------

# DBTITLE 1,Secção 5: Pipeline MLlib
# MAGIC %md
# MAGIC ## 5. Emotion classification with Spark MLlib
# MAGIC
# MAGIC The goal of the model is simple: given a new post, predict the emotion. We build an MLlib pipeline with the usual text mining steps: the `StringIndexer` converts the emotion into a numeric label, the `Tokenizer` splits the text into words, the `StopWordsRemover` drops empty words such as "the" and "is", the `HashingTF` turns the words into a count vector, and the `IDF` gives more weight to distinctive words. At the end, a `LogisticRegression` learns to separate the six classes. The `IndexToString` converts predictions back to emotion names instead of numbers.
# MAGIC
# MAGIC The StringIndexer is fitted before the pipeline so that we know the label order, which we need to pass to the converter.

# COMMAND ----------

# DBTITLE 1,Construir o pipeline
from pyspark.ml import Pipeline
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF, StringIndexer, IndexToString
from pyspark.ml.classification import LogisticRegression

indexador = StringIndexer(inputCol='Emotion', outputCol='label')
indexador_ajustado = indexador.fit(textos_limpos)
etiquetas = indexador_ajustado.labels

tokenizer = Tokenizer(inputCol='Text', outputCol='palavras')
remover = StopWordsRemover(inputCol='palavras', outputCol='palavras_uteis')
hashing = HashingTF(inputCol='palavras_uteis', outputCol='features_raw', numFeatures=10000)
idf = IDF(inputCol='features_raw', outputCol='features')
regressao = LogisticRegression(labelCol='label', featuresCol='features', maxIter=20)
converter = IndexToString(inputCol='prediction', outputCol='emocao_prevista', labels=etiquetas)

pipeline = Pipeline(stages=[indexador_ajustado, tokenizer, remover, hashing, idf, regressao, converter])
print('Labels por ordem de frequencia:', etiquetas)

# COMMAND ----------

# DBTITLE 1,Secção 5: Divisão treino/teste
# MAGIC %md
# MAGIC We split the data into train and test (80/20) with a fixed seed, so that results are always the same.

# COMMAND ----------

# DBTITLE 1,Dividir treino e teste
treino, teste = textos_limpos.randomSplit([0.8, 0.2], seed=67)

print('Treino:', treino.count(), 'textos')
print('Teste:', teste.count(), 'textos')

# COMMAND ----------

# DBTITLE 1,Secção 5: Treinar e aplicar
# MAGIC %md
# MAGIC We fit the pipeline on the training set and apply it to the test set. The first rows show the text, the true emotion, and the predicted one.

# COMMAND ----------

# DBTITLE 1,Treinar e prever
modelo = pipeline.fit(treino)

previsoes = modelo.transform(teste)
previsoes.select('Text', 'Emotion', 'emocao_prevista').show(5, truncate=40)

# COMMAND ----------

# DBTITLE 1,Secção 5: Avaliação
# MAGIC %md
# MAGIC We evaluate the model with accuracy and F1. F1 matters especially here because the classes are not perfectly balanced, and looking only at accuracy can hide weaknesses in the smaller classes.

# COMMAND ----------

# DBTITLE 1,Avaliar o modelo
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

avaliador = MulticlassClassificationEvaluator(labelCol='label', predictionCol='prediction')
acuracia = avaliador.evaluate(previsoes, {avaliador.metricName: 'accuracy'})
f1 = avaliador.evaluate(previsoes, {avaliador.metricName: 'f1'})

print('Accuracy:', round(acuracia, 3))
print('F1:', round(f1, 3))

# COMMAND ----------

# DBTITLE 1,Secção 5: Matriz de confusão
# MAGIC %md
# MAGIC The confusion matrix shows where the model gets it wrong. Rows are the true emotions and columns the predictions; the more concentrated the counts are on the diagonal, the better.

# COMMAND ----------

# DBTITLE 1,Matriz de confusão
previsoes.groupBy('Emotion', 'emocao_prevista').count().orderBy('Emotion', desc('count')).show(36)

# COMMAND ----------

# DBTITLE 1,Secção 5: Comparação
# MAGIC %md
# MAGIC For a reference point, we also train a NaiveBayes on exactly the same features. If logistic regression wins by a clear margin, we keep it without question.

# COMMAND ----------

# DBTITLE 1,Comparar com NaiveBayes
from pyspark.ml.classification import NaiveBayes

nb = NaiveBayes(labelCol='label', featuresCol='features')
pipeline_nb = Pipeline(stages=[indexador_ajustado, tokenizer, remover, hashing, idf, nb])

modelo_nb = pipeline_nb.fit(treino)
previsoes_nb = modelo_nb.transform(teste)
print('Accuracy do NaiveBayes:', round(avaliador.evaluate(previsoes_nb, {avaliador.metricName: 'accuracy'}), 3))

# COMMAND ----------

# DBTITLE 1,Secção 6: Vértices
# MAGIC %md
# MAGIC ## 6. Graph analysis
# MAGIC
# MAGIC The GraphFrames library would be the natural choice for this part, but it cannot run on Databricks Free Edition: it needs direct access to the Spark JVM, and the serverless compute, which uses Spark Connect, does not allow that (we tested and confirmed). Fortunately, the questions that matter to the client answer well with Spark SQL.
# MAGIC
# MAGIC Before counting anything, we fix a data quality problem that only becomes visible at this stage: the same account appears in the file written in different formats. Most identifiers are plain digits, but part of them arrives in scientific notation and some carry a decimal suffix, the classic mark of a round trip through a spreadsheet. Joining or grouping on the raw strings would split one account into several, so we normalise every identifier to a single canonical form and count each relationship only once. From the cleaned relationships we take the unique accounts that take part in them: those are the vertices of the graph.

# COMMAND ----------

# DBTITLE 1,Contar vértices e arestas
from pyspark.sql.functions import udf
from decimal import Decimal

def normalizar_id(valor):
    if valor is None:
        return None
    valor = valor.strip()
    if valor == '':
        return None
    if 'e' in valor.lower():
        try:
            manto, expoente = valor.lower().split('e')
            return str(int(Decimal(manto) * (Decimal(10) ** int(expoente))))
        except Exception:
            return valor
    if valor.endswith('.0'):
        return valor[:-2]
    return valor

normaliza = udf(normalizar_id)

relacoes = (arestas
    .select(normaliza(trim(col('Source'))).alias('origem'),
            normaliza(trim(col('Destination'))).alias('destino'))
    .distinct())

vertices = relacoes.select(col('origem').alias('id')).union(relacoes.select(col('destino').alias('id'))).distinct()

print('Linhas no ficheiro:', arestas.count())
print('Pares distintos (origem, destino):', relacoes.count())
print('Contas na rede:', vertices.count())

relacoes.createOrReplaceTempView('relacoes')

# COMMAND ----------

# DBTITLE 1,Secção 6: Graus
# MAGIC %md
# MAGIC Next, the degrees: the accounts that follow the most people (out-degree) and the most followed accounts in the network (in-degree). These are the accounts with the highest potential for spreading content.

# COMMAND ----------

# DBTITLE 1,Graus de saída e entrada
spark.sql("""
    SELECT origem AS conta, COUNT(*) AS relacoes_saida
    FROM relacoes
    GROUP BY origem
    ORDER BY relacoes_saida DESC
    LIMIT 5
""").show(truncate=False)

spark.sql("""
    SELECT destino AS conta, COUNT(*) AS relacoes_entrada
    FROM relacoes
    GROUP BY destino
    ORDER BY relacoes_entrada DESC
    LIMIT 5
""").show(truncate=False)

# COMMAND ----------

# DBTITLE 1,Secção 6: Reciprocidade
# MAGIC %md
# MAGIC Reciprocity is the share of relationships that work in both directions: account A follows B and B follows A back. We self join the edge table against itself with the roles swapped.

# COMMAND ----------

# DBTITLE 1,Calcular reciprocidade
spark.sql("""
    SELECT COUNT(*) AS total,
           SUM(CASE WHEN r2.origem IS NOT NULL THEN 1 ELSE 0 END) AS reciprocas
    FROM relacoes r1
    LEFT JOIN relacoes r2
      ON r1.origem = r2.destino AND r1.destino = r2.origem
""").show()

# COMMAND ----------

# DBTITLE 1,Secção 6: Seguidores
# MAGIC %md
# MAGIC What is left is to know what kind of accounts these are. We look at the accounts with the most followers inside the extract, casting the follower count to numeric (it was read as text).

# COMMAND ----------

# DBTITLE 1,Contas com mais seguidores
from pyspark.sql.functions import max as maximo

seguidores = (arestas
    .withColumn('conta', normaliza(trim(col('Source'))))
    .groupBy('conta')
    .agg(maximo(col('`Source Followers`').cast('double')).alias('seguidores'))
    .orderBy(desc('seguidores'))
    .limit(5))

seguidores.show(truncate=False)

# COMMAND ----------

# DBTITLE 1,Secção 7: Preparar lotes
# MAGIC %md
# MAGIC ## 7. Bonus: Spark Streaming
# MAGIC
# MAGIC To show the client how the classifier would work in production, we put together a small streaming pipeline. The texts are written in batches to a Unity Catalog volume (the only place this compute can write to) as if they were arriving from a live feed, and Spark Streaming reads them as they become available, processing one micro-batch at a time. The classification happens inside the stream, in each micro-batch, with the model trained in Section 5, exactly as it would in production. Because the notebook has to end, we use the AvailableNow trigger, which processes everything available and then stops; in production it would be a continuous flow.
# MAGIC
# MAGIC We start by clearing the folders from the previous run and writing the new batches.

# COMMAND ----------

# DBTITLE 1,Escrever lotes no volume
pasta_lotes = '/Volumes/workspace/default/bda_week9/fp_lotes'
pasta_resultados = '/Volumes/workspace/default/bda_week9/fp_resultados'
pasta_checkpoint = '/Volumes/workspace/default/bda_week9/fp_checkpoint'

dbutils.fs.rm(pasta_resultados, True)
dbutils.fs.rm(pasta_checkpoint, True)

# os lotes entram por classificar, como um feed real
textos_limpos.select('ID', 'Text', 'Emotion').repartition(10).write.mode('overwrite').csv(pasta_lotes)
print('Lotes escritos')

# COMMAND ----------

# DBTITLE 1,Secção 7: Função de processamento
# MAGIC %md
# MAGIC The classification is part of the streaming query itself: the model fitted in Section 5 is applied to the stream, so each micro-batch arrives as raw text and leaves with the predicted emotion. The `processar_lote` function is then called once per micro-batch to aggregate the predictions and save them with the batch identifier, exactly as a real-time dashboard would.

# COMMAND ----------

# DBTITLE 1,Correr o stream
from pyspark.sql.functions import lit

schema_lotes = 'ID INT, Text STRING, Emotion STRING'

lotes_stream = spark.readStream.schema(schema_lotes).option('maxFilesPerTrigger', 1).csv(pasta_lotes)

# o modelo entra na propria query de streaming: o lote chega como texto cru e sai classificado
classificados_stream = modelo.transform(lotes_stream)

def processar_lote(batch_df, batch_id):
    lote = batch_df.groupBy('emocao_prevista').count().withColumn('id_lote', lit(batch_id))
    lote.write.mode('append').csv(pasta_resultados)

consulta = classificados_stream.writeStream.foreachBatch(processar_lote).option('checkpointLocation', pasta_checkpoint).trigger(availableNow=True).start()
consulta.awaitTermination(120)
print('Streaming concluido')

# COMMAND ----------

# DBTITLE 1,Secção 7: Resultados
# MAGIC %md
# MAGIC At the end, we read the results saved by the streaming and look at the emotion distribution of each batch, as if we had been watching the feed live.

# COMMAND ----------

# DBTITLE 1,Ler resultados do streaming
resultados = spark.read.csv(pasta_resultados, schema='emocao_prevista STRING, total INT, id_lote INT')

resultados.orderBy('id_lote', desc('total')).show(12)
print('Lotes processados:', resultados.select('id_lote').distinct().count())

# COMMAND ----------

# DBTITLE 1,Secção 7: Gráfico
# MAGIC %md
# MAGIC The cumulative evolution per batch gives the picture the client would see on a real-time dashboard as posts arrive.

# COMMAND ----------

# DBTITLE 1,Gráfico da evolução acumulada
evolucao = resultados.groupBy('id_lote').pivot('emocao_prevista').sum('total').orderBy('id_lote').toPandas()

acumulado = evolucao.set_index('id_lote').fillna(0).cumsum()
acumulado.plot(figsize=(8, 4), title='Emotions accumulated per batch received')
plt.show()

# COMMAND ----------

# DBTITLE 1,Secção 8: Conclusões
# MAGIC %md
# MAGIC ## 8. Conclusions
# MAGIC
# MAGIC With the 42,518 texts from `mental_health.csv` and the 548,541 rows of `twitter_graph.csv`, which normalise down to 455,015 distinct relationships, we built a complete prototype for monitoring mental health signals on social media. The main results:
# MAGIC
# MAGIC * **Content**: the most common emotion is Positive (23%), but more than half of the texts express negative emotions (Anger, Depression, Sadness and Anxiety). The most curious finding is length: Depression texts average around 176 words, against around 20 for the remaining emotions. In this dataset, whoever writes at length is talking about depression.
# MAGIC * **Model**: the MLlib pipeline (Tokenizer, StopWordsRemover, HashingTF, IDF and LogisticRegression) classifies the six emotions with 91% accuracy and 91% F1, clearly ahead of NaiveBayes (75%).
# MAGIC * **Psychology**: emotional texts use twice as many first-person pronouns as neutral ones (around 11 per 100 words, against 5.5), and the most frequent words in Depression texts include "feel", "want" and "life". Combined with the elevated length, the pattern is consistent with the rumination described in the psychology literature. On Russell's valence and arousal map, 30.5% of the texts sit in the withdrawal quadrant (negative and low arousal) and 27.9% in the distress quadrant (negative and high arousal), against 23% positive emotion.
# MAGIC * **Network**: after normalising the account identifiers and de-duplicating the relationships, around 463 thousand accounts and 455 thousand distinct relationships. Thirteen percent of the relationships are reciprocal and there are no verified accounts, which indicates we are looking at a network of ordinary accounts, not influencers. For the client, this means the monitor must be prepared for volume from many small accounts, not for a few dominant voices.
# MAGIC * **Streaming**: the streaming component classifies each batch in flight and shows the mix of emotions evolving in real time, the skeleton of a surveillance dashboard.
# MAGIC
# MAGIC On the choice of Spark, the work shows its role against the 4 Vs. **Volume and Velocity**: tens of thousands of texts and half a million relationships processed in seconds, with streaming chained onto the same engine. **Variety**: unstructured text and graph in the same environment, with SQL, MLlib and streaming. **Veracity**: distributed, reproducible transformations with fixed seeds. The gain for the client is a single environment that goes from raw data to real-time monitoring.
# MAGIC
# MAGIC Limitations and next steps: the model is a simple bag of words and confuses mostly neighbouring emotions, such as Anger and Sadness. The natural next step would be to try embeddings and richer models, and to connect the streaming to a real data source (Kafka or Kinesis).

# COMMAND ----------

# DBTITLE 1,Esboço da apresentação
# MAGIC %md
# MAGIC ### Presentation outline (10 slides)
# MAGIC
# MAGIC 1. **Who we are and what was asked of us**: consulting context and the goal of the prototype
# MAGIC 2. **The data**: 42 thousand labelled posts and half a million relationships between accounts
# MAGIC 3. **Why Spark**: the problem at scale and the 4 Vs
# MAGIC 4. **What we found in the texts**: emotion distribution and the length signal
# MAGIC 5. **What we found in the network**: ordinary accounts, light reciprocity (13%), no verified ones
# MAGIC 6. **The classifier**: 91% accuracy on six emotions, trained in seconds
# MAGIC 7. **Real-time monitoring**: the streaming component and the dashboard
# MAGIC 8. **What the client gains**: automated triage of mental health signals at scale
# MAGIC 9. **Proposed architecture**: how this would connect to real data (Kafka, dashboards, alerts)
# MAGIC 10. **Next steps**: richer models, more data, integration with the client