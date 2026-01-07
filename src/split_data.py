import pandas as pd
from sklearn.model_selection import train_test_split
import os

INPUT_FILE = "../data/diabetes_binary_health_indicators_BRFSS2015.csv"
OUTPUT_DIR = "../data"

def split_dataset(input_file: str, output_dir: str, test_size: float = 0.2, random_state: int = 42):
 
    df = pd.read_csv(input_file)

    offline_df, online_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df['Diabetes_binary']
    )


    offline_path = os.path.join(output_dir, "offline.csv")
    online_path = os.path.join(output_dir, "online.csv")

    offline_df.to_csv(offline_path, index=False)
    online_df.to_csv(online_path, index=False)

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))

    input_file = os.path.join(script_dir, INPUT_FILE)
    output_dir = os.path.join(script_dir, OUTPUT_DIR)

    os.makedirs(output_dir, exist_ok=True)

    split_dataset(input_file, output_dir)
