from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------
# 1️⃣ Create Spark Session
# ----------------------------
spark = SparkSession.builder \
    .appName("Predictive Analytics for Disease Outbreaks") \
    .getOrCreate()

# ----------------------------
# 2️⃣ Load Dataset
# ----------------------------
data_path = "/mnt/c/Users/PC/Downloads/meningitis_dataset.csv"
data = spark.read.csv(data_path, header=True, inferSchema=True)
print("✅ Dataset Loaded Successfully!")
print(f"Total Records: {data.count()}")
data.printSchema()

# ----------------------------
# 3️⃣ Select & Prepare Features
# ----------------------------
feature_columns = [
    "report_year", "state", "gender", "age",
    "cholera", "diarrhoea", "measles", "meningitis", "malaria"
]

# Convert categorical columns to numeric
indexers = [
    StringIndexer(inputCol="state", outputCol="state_indexed"),
    StringIndexer(inputCol="gender", outputCol="gender_indexed"),
    StringIndexer(inputCol="disease", outputCol="disease_indexed")
]

for indexer in indexers:
    data = indexer.fit(data).transform(data)

# Target column: outbreak_level (can replace with your target variable)
data = data.withColumn("outbreak_level", col("confirmed").cast("double"))

# ----------------------------
# 4️⃣ Assemble Features
# ----------------------------
assembler = VectorAssembler(
    inputCols=["report_year", "state_indexed", "gender_indexed", "disease_indexed"],
    outputCol="features"
)
data = assembler.transform(data).select("features", "outbreak_level", "state")

# ----------------------------
# 5️⃣ Split Data
# ----------------------------
train_data, test_data = data.randomSplit([0.7, 0.3], seed=123)

# ----------------------------
# 6️⃣ Train Model
# ----------------------------
classifier = DecisionTreeClassifier(labelCol="outbreak_level", featuresCol="features")
model = classifier.fit(train_data)

# ----------------------------
# 7️⃣ Predict
# ----------------------------
predictions = model.transform(test_data)
predictions.select("state", "outbreak_level", "prediction").show(10, truncate=False)

# ----------------------------
# 8️⃣ Evaluate
# ----------------------------
evaluator = MulticlassClassificationEvaluator(
    labelCol="outbreak_level",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = evaluator.evaluate(predictions)
print(f"\n✅ Model Accuracy: {accuracy * 100:.2f}%")

for metric in ["weightedPrecision", "weightedRecall", "f1"]:
    value = MulticlassClassificationEvaluator(
        labelCol="outbreak_level",
        predictionCol="prediction",
        metricName=metric
    ).evaluate(predictions)
    print(f"{metric}: {value:.3f}")

# ----------------------------
# 9️⃣ Visualization (Local)
# ----------------------------
pred_pd = predictions.select("state", "outbreak_level", "prediction").toPandas()
pred_pd["correct"] = (pred_pd["prediction"] == pred_pd["outbreak_level"]).astype(int)
accuracy_by_state = pred_pd.groupby("state")["correct"].mean().sort_values(ascending=False)

plt.figure(figsize=(10, 5))
accuracy_by_state.plot(kind="bar", color="skyblue")
plt.title("Model Accuracy by State")
plt.ylabel("Accuracy")
plt.xlabel("State")
plt.tight_layout()
plt.savefig("accuracy_by_state.png")
print("📊 Visualization saved as accuracy_by_state.png")

# ----------------------------
# 🔚 Stop Spark
# ----------------------------
spark.stop()
print("🚀 Done!")
