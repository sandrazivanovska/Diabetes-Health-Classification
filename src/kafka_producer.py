import json
import time
import pandas as pd
from kafka import KafkaProducer
import os

KAFKA_BOOTSTRAP_SERVERS = ['localhost:9092']
KAFKA_TOPIC = 'health_data'

DATA_FILE = "../data/online.csv"

MESSAGE_DELAY = 0.1


def create_kafka_producer() -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode('utf-8'),
        key_serializer=lambda k: k.encode('utf-8') if k else None
    )


def get_feature_columns() -> list:
    return [
        "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
        "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
        "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"
    ]


def send_records_to_kafka(producer: KafkaProducer, df: pd.DataFrame, topic: str):

    feature_columns = get_feature_columns()
    total_records = len(df)

    for idx, row in df.iterrows():
        record = {col: float(row[col]) for col in feature_columns}

        producer.send(topic, key=str(idx), value=record)

        time.sleep(MESSAGE_DELAY)

    producer.flush()

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_file = os.path.join(script_dir, DATA_FILE)

    df = pd.read_csv(data_file)

    feature_columns = get_feature_columns()
    sample_record = {col: float(df.iloc[0][col]) for col in feature_columns}

    try:
        producer = create_kafka_producer()
    except Exception as e:
        print(f"Failed to connect to Kafka: {e}")
        return

    print(f"\nSending records to topic '{KAFKA_TOPIC}'...")
    try:
        send_records_to_kafka(producer, df, KAFKA_TOPIC)
    except KeyboardInterrupt:
        print("\nProducer stopped")
    finally:
        producer.close()

if __name__ == "__main__":
    main()
