from pyspark.sql import SparkSession, DataFrame
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import (
    LogisticRegression,
    RandomForestClassifier,
    GBTClassifier
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from pyspark.ml import Pipeline, PipelineModel
import os


def create_spark_session(app_name: str = "DiabetesOfflineTraining") -> SparkSession:
    return SparkSession.builder \
        .appName(app_name) \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "4g") \
        .getOrCreate()


def get_feature_columns() -> list:
    return [
        "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
        "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
        "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"
    ]


def create_preprocessing_pipeline(feature_columns: list) -> Pipeline:

    assembler = VectorAssembler(
        inputCols=feature_columns,
        outputCol="features_raw"
    )

    scaler = StandardScaler(
        inputCol="features_raw",
        outputCol="features",
        withStd=True,
        withMean=True
    )

    return Pipeline(stages=[assembler, scaler])


def transform_data(df: DataFrame, feature_columns: list, fit_pipeline: bool = True,
                   fitted_pipeline: PipelineModel = None) -> tuple:

    if fit_pipeline:
        pipeline = create_preprocessing_pipeline(feature_columns)
        pipeline_model = pipeline.fit(df)
    else:
        pipeline_model = fitted_pipeline

    transformed_df = pipeline_model.transform(df)
    return transformed_df, pipeline_model


def train_logistic_regression_models(train_data: DataFrame, evaluator: MulticlassClassificationEvaluator) -> tuple:
    
    lr = LogisticRegression(
        featuresCol="features",
        labelCol="Diabetes_binary",
        predictionCol="prediction"
    )

    paramGrid = ParamGridBuilder() \
        .addGrid(lr.regParam, [0.01, 0.1, 0.5]) \
        .addGrid(lr.elasticNetParam, [0.0, 0.5, 1.0]) \
        .addGrid(lr.maxIter, [50, 100]) \
        .build()

    cv = CrossValidator(
        estimator=lr,
        estimatorParamMaps=paramGrid,
        evaluator=evaluator,
        numFolds=3,
        parallelism=2
    )

    cv_model = cv.fit(train_data)
    best_score = max(cv_model.avgMetrics)
    print(f"Logistic Regression - Best F1 Score: {best_score:.4f}")

    return cv_model.bestModel, best_score, "LogisticRegression"


def train_random_forest_models(train_data: DataFrame, evaluator: MulticlassClassificationEvaluator) -> tuple:

    rf = RandomForestClassifier(
        featuresCol="features",
        labelCol="Diabetes_binary",
        predictionCol="prediction"
    )

    paramGrid = ParamGridBuilder() \
        .addGrid(rf.numTrees, [10, 20, 50]) \
        .addGrid(rf.maxDepth, [5, 8, 10]) \
        .build()

    cv = CrossValidator(
        estimator=rf,
        estimatorParamMaps=paramGrid,
        evaluator=evaluator,
        numFolds=3,
        parallelism=2
    )

    cv_model = cv.fit(train_data)
    best_score = max(cv_model.avgMetrics)
    print(f"Random Forest - Best F1 Score: {best_score:.4f}")

    return cv_model.bestModel, best_score, "RandomForest"


def train_gbt_models(train_data: DataFrame, evaluator: MulticlassClassificationEvaluator) -> tuple:

    gbt = GBTClassifier(
        featuresCol="features",
        labelCol="Diabetes_binary",
        predictionCol="prediction"
    )

    paramGrid = ParamGridBuilder() \
        .addGrid(gbt.maxIter, [10, 20, 50]) \
        .addGrid(gbt.maxDepth, [3, 5]) \
        .addGrid(gbt.stepSize, [0.1, 0.2]) \
        .build()

    cv = CrossValidator(
        estimator=gbt,
        estimatorParamMaps=paramGrid,
        evaluator=evaluator,
        numFolds=3,
        parallelism=2
    )

    cv_model = cv.fit(train_data)
    best_score = max(cv_model.avgMetrics)
    print(f"Gradient Boosted Trees - Best F1 Score: {best_score:.4f}")

    return cv_model.bestModel, best_score, "GBTClassifier"


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "../data")
    models_dir = os.path.join(script_dir, "../models")

    os.makedirs(models_dir, exist_ok=True)

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")



    offline_path = os.path.join(data_dir, "offline.csv")
    df = spark.read.csv(offline_path, header=True, inferSchema=True)

    df.printSchema()

    feature_columns = get_feature_columns()

    transformed_df, preprocessing_pipeline = transform_data(df, feature_columns, fit_pipeline=True)

    pipeline_path = os.path.join(models_dir, "preprocessing_pipeline")
    preprocessing_pipeline.write().overwrite().save(pipeline_path)
    print(f"Saved preprocessing pipeline to: {pipeline_path}")

    evaluator = MulticlassClassificationEvaluator(
        labelCol="Diabetes_binary",
        predictionCol="prediction",
        metricName="f1"
    )

    results = []

    print("\n1. Training Logistic Regression models...")
    lr_model, lr_score, lr_name = train_logistic_regression_models(transformed_df, evaluator)
    results.append((lr_model, lr_score, lr_name))

    print("\n2. Training Random Forest models...")
    rf_model, rf_score, rf_name = train_random_forest_models(transformed_df, evaluator)
    results.append((rf_model, rf_score, rf_name))

    print("\n3. Training Gradient Boosted Trees models...")
    gbt_model, gbt_score, gbt_name = train_gbt_models(transformed_df, evaluator)
    results.append((gbt_model, gbt_score, gbt_name))

    print("MODEL COMPARISON")

    for model, score, name in results:
        print(f"{name}: F1 Score = {score:.4f}")

    best_model, best_score, best_name = max(results, key=lambda x: x[1])
    print(f"\nBest Model: {best_name} with F1 Score = {best_score:.4f}")

    best_model_path = os.path.join(models_dir, "best_model")
    best_model.write().overwrite().save(best_model_path)

    metadata_path = os.path.join(models_dir, "model_metadata.txt")
    with open(metadata_path, "w") as f:
        f.write(f"Best Model: {best_name}\n")
        f.write(f"F1 Score: {best_score:.4f}\n")
        f.write(f"Feature Columns: {feature_columns}\n")

    predictions = best_model.transform(transformed_df)
    final_f1 = evaluator.evaluate(predictions)
    print(f"Final F1 Score on training data: {final_f1:.4f}")

    predictions.select("Diabetes_binary", "prediction", "probability").show(10)

    spark.stop()


if __name__ == "__main__":
    main()
