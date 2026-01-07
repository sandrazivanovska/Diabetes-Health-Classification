from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, struct, to_json
from pyspark.sql.types import StructType, StructField, DoubleType
from pyspark.ml import PipelineModel
from pyspark.ml.classification import (
    LogisticRegressionModel,
    RandomForestClassificationModel,
    GBTClassificationModel
)
import os


KAFKA_BOOTSTRAP_SERVERS = "localhost:9092"
INPUT_TOPIC = "health_data"
OUTPUT_TOPIC = "health_data_predicted"


def create_spark_session(app_name: str = "DiabetesOnlineStreaming") -> SparkSession:
    return SparkSession.builder \
        .appName(app_name) \
        .master("local[*]") \
        .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.0") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()


def get_feature_columns() -> list:
    return [
        "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
        "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
        "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"
    ]


def create_schema() -> StructType:
    feature_columns = get_feature_columns()
    fields = [StructField(col, DoubleType(), True) for col in feature_columns]
    return StructType(fields)


def load_model(models_dir: str):

    model_path = os.path.join(models_dir, "best_model")

    model_loaders = [
        ("LogisticRegression", LogisticRegressionModel.load),
        ("RandomForest", RandomForestClassificationModel.load),
        ("GBTClassifier", GBTClassificationModel.load)
    ]

    for model_name, loader in model_loaders:
        try:
            model = loader(model_path)
            print(f"Loaded model as {model_name}")
            return model
        except Exception:
            continue

    raise Exception(f"Could not load model from {model_path}")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(script_dir, "../models")

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    pipeline_path = os.path.join(models_dir, "preprocessing_pipeline")
    preprocessing_pipeline = PipelineModel.load(pipeline_path)

    model = load_model(models_dir)

    schema = create_schema()

    kafka_df = spark.readStream \
        .format("kafka") \
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS) \
        .option("subscribe", INPUT_TOPIC) \
        .option("startingOffsets", "latest") \
        .load()

    parsed_df = kafka_df \
        .select(from_json(col("value").cast("string"), schema).alias("data")) \
        .select("data.*")

    feature_columns = get_feature_columns()

    def process_batch(batch_df, batch_id):
        if batch_df.count() == 0:
            return

        transformed_df = preprocessing_pipeline.transform(batch_df)

        predictions_df = model.transform(transformed_df)

        output_columns = feature_columns + ["prediction"]
        result_df = predictions_df.select(output_columns)

        result_df.select(to_json(struct(*output_columns)).alias("value")) \
            .write \
            .format("kafka") \
            .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS) \
            .option("topic", OUTPUT_TOPIC) \
            .save()

        result_df.select(feature_columns[:5] + ["prediction"]).show(5, truncate=False)

    print(f"\nStarting streaming query...")
    print(f"Reading from: {INPUT_TOPIC}")
    print(f"Writing to: {OUTPUT_TOPIC}")
    print("-" * 60)

    query = parsed_df.writeStream \
        .foreachBatch(process_batch) \
        .outputMode("update") \
        .option("checkpointLocation", "/tmp/spark_checkpoint_diabetes") \
        .start()

    try:
        query.awaitTermination()
    except KeyboardInterrupt:
        print("\nStopping streaming")
        query.stop()
        spark.stop()
        print("Streaming stopped.")


if __name__ == "__main__":
    main()
