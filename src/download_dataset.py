import kagglehub
import shutil
import os


def download_dataset():
    path = kagglehub.dataset_download("alexteboul/diabetes-health-indicators-dataset")
    print(f"Downloaded to: {path}")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "../data")
    os.makedirs(data_dir, exist_ok=True)

    source_file = os.path.join(path, "diabetes_binary_health_indicators_BRFSS2015.csv")
    dest_file = os.path.join(data_dir, "diabetes_binary_health_indicators_BRFSS2015.csv")

    if os.path.exists(source_file):
        shutil.copy(source_file, dest_file)
        print(f"Copied to: {dest_file}")
    else:
        for f in os.listdir(path):
            if f.endswith(".csv"):
                shutil.copy(os.path.join(path, f), os.path.join(data_dir, f))
                
if __name__ == "__main__":
    download_dataset()
