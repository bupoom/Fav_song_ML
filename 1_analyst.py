import os
import pandas as pd
import torchaudio
import librosa
import matplotlib.pyplot as plt
import math

# Path
DATA_PATH = r"D:\main\Train_submission"
META_PATH = r"D:\main\metadata\Metadata_Train.csv"

metadata = pd.read_csv(META_PATH)
valid_files = []
total = len(metadata)

count_valid_path = 0
max_duration = 0
min_duration = 999999

all_sample_rate = set()
all_duration = []

for i, row in metadata.iterrows():
    file_path = os.path.join(DATA_PATH, row["FileName"])

    if os.path.exists(file_path):
        duration = librosa.get_duration(path=file_path)
        origin_SR = librosa.get_samplerate(path=file_path)

        all_sample_rate.add(origin_SR)
        all_duration.append(duration)

        if (duration > max_duration):
            max_duration = duration
        if (duration < min_duration):
            min_duration = duration
        all_duration.append(duration)
    else:
        print(file_path, ": NOT EXITS")
print("max , min : ", max_duration, min_duration)
print("Sample Rate : ", sorted(all_sample_rate))

plt.figure(figsize=(10, 6))

plt.hist(
    all_duration,
    bins=50, 
    density=True, 
    alpha=0.8, 
    color='skyblue', 
    label='Frequency Count',
    rwidth=0.8
)


plt.title("Histogram แสดงความถี่ของ Min Duration", fontsize=16)
plt.xlabel("ค่าข้อมูล (Min Duration)", fontsize=12)
plt.ylabel("ความถี่ (Frequency Count)", fontsize=12)
plt.legend()
plt.grid(axis='y', alpha=0.5, linestyle='--')

plt.show()