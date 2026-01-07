# RNMP Homework 2 - Diabetes Classification with Spark ML and Kafka Streaming

## Overview

This project implements a machine learning pipeline for diabetes prediction using:
- **Apache Spark MLlib** for model training
- **Apache Kafka** for real-time data streaming
- **Spark Structured Streaming** for online predictions

## Project Structure

```
RNMP_homework2/
├── data/
│   ├── diabetes_binary_health_indicators_BRFSS2015.csv  # Original dataset (download separately)
│   ├── offline.csv                                       # 80% for training
│   └── online.csv                                        # 20% for streaming
├── models/
│   ├── preprocessing_pipeline/                           # Saved preprocessing pipeline
│   ├── best_model/                                       # Best trained model
│   └── model_metadata.txt                                # Model info
├── src/
│   ├── split_data.py                                     # Data splitting script
│   ├── offline_training.py                               # Spark ML training application
│   ├── kafka_producer.py                                 # Kafka producer for streaming
│   └── online_streaming.py                               # Spark Structured Streaming application
├── requirements.txt
└── README.md
```

## Prerequisites

1. **Python 3.8+**
2. **Java 8 or 11** (required for Spark)
3. **Docker and Docker Compose** (for Kafka and Zookeeper)

## Setup

### 1. Install Dependencies

```bash
cd RNMP_homework2
pip install -r requirements.txt
```

### 2. Download Dataset

Download the **Diabetes Health Indicators Dataset** from Kaggle:
- URL: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
- Download `diabetes_binary_health_indicators_BRFSS2015.csv`
- Place it in the `data/` directory

### 3. Start Kafka and Zookeeper

Use the docker-compose from RNMP_homework1:

```bash
cd ../RNMP_homework1
docker-compose up -d
```

Verify services are running:
```bash
docker-compose ps
```

### 4. Create Kafka Topics

```bash
# Create input topic
docker exec -it rnmp_homework1-kafka-1 kafka-topics --create --topic health_data --bootstrap-server localhost:9092 --partitions 1 --replication-factor 1

# Create output topic
docker exec -it rnmp_homework1-kafka-1 kafka-topics --create --topic health_data_predicted --bootstrap-server localhost:9092 --partitions 1 --replication-factor 1
```

## Usage

### Step 1: Split the Dataset

```bash
cd src
python split_data.py
```

This creates:
- `data/offline.csv` (80% of data) - for training
- `data/online.csv` (20% of data) - for streaming

### Step 2: Train Models (Offline Phase)

```bash
python offline_training.py
```

This script:
1. Loads `offline.csv` into a Spark DataFrame
2. Applies transformations (VectorAssembler + StandardScaler)
3. Trains 3 classification models with different hyperparameters:
   - **Logistic Regression** (regParam, elasticNetParam, maxIter)
   - **Random Forest** (numTrees, maxDepth, minInstancesPerNode)
   - **Gradient Boosted Trees** (maxIter, maxDepth, stepSize)
4. Uses **5-fold cross-validation** for model selection
5. Selects the best model based on **F1 score**
6. Saves the preprocessing pipeline and best model

### Step 3: Start the Streaming Application (Online Phase)

In a new terminal:

```bash
python online_streaming.py
```

This script:
1. Loads the saved preprocessing pipeline and model
2. Reads streaming data from Kafka topic `health_data`
3. Applies the same transformations as in offline phase
4. Makes predictions using the loaded model
5. Sends enriched records to `health_data_predicted` topic

### Step 4: Start the Producer

In another terminal:

```bash
python kafka_producer.py
```

This script:
1. Reads records from `online.csv`
2. Sends each record (without the target column!) to `health_data` topic
3. Records are sent in JSON format

### Step 5: Verify Predictions

You can consume from the output topic to see predictions:

```bash
docker exec -it rnmp_homework1-kafka-1 kafka-console-consumer --topic health_data_predicted --from-beginning --bootstrap-server localhost:9092
```

## Data Transformations

The same transformations are applied in both offline and online phases:

1. **VectorAssembler**: Combines all 21 feature columns into a single feature vector
2. **StandardScaler**: Normalizes features (zero mean, unit variance)

### Feature Columns

| Column | Description |
|--------|-------------|
| HighBP | High Blood Pressure |
| HighChol | High Cholesterol |
| CholCheck | Cholesterol Check |
| BMI | Body Mass Index |
| Smoker | Smoker status |
| Stroke | Had stroke |
| HeartDiseaseorAttack | Heart disease or attack |
| PhysActivity | Physical activity |
| Fruits | Fruit consumption |
| Veggies | Vegetable consumption |
| HvyAlcoholConsump | Heavy alcohol consumption |
| AnyHealthcare | Has healthcare |
| NoDocbcCost | Couldn't see doctor due to cost |
| GenHlth | General health (1-5) |
| MentHlth | Mental health days |
| PhysHlth | Physical health days |
| DiffWalk | Difficulty walking |
| Sex | Gender |
| Age | Age category |
| Education | Education level |
| Income | Income level |

## Model Selection Strategy

- **Cross-Validation**: 5-fold cross-validation
- **Metric**: F1 Score (weighted)
- **Hyperparameter Tuning**: Grid search over multiple parameter combinations

## Stopping Services

```bash
# Stop Kafka and Zookeeper
cd ../RNMP_homework1
docker-compose down
```

## Troubleshooting

### Kafka Connection Issues
- Ensure Kafka is running: `docker-compose ps`
- Check Kafka logs: `docker-compose logs kafka`

### Spark Memory Issues
- Increase driver memory: Add `--driver-memory 4g` when running scripts
- Or set in code: `.config("spark.driver.memory", "4g")`

### Model Loading Errors
- Ensure offline training completed successfully
- Check that `models/best_model` directory exists
