import kagglehub
import os
import pandas as pd

path = kagglehub.dataset_download("shrutibhargava94/india-air-quality-data")

print("Path to dataset files:", path)

print("Files in dataset folder:")
for f in os.listdir(path):
    print(f)


csv_path = os.path.join(path, "data.csv")  
print("Path to CSV file:", csv_path)
df = pd.read_csv(csv_path, encoding="ISO-8859-1")   # or encoding="latin1"

print(df.head())
print(df.columns)