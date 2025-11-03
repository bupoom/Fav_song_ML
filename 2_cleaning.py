import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import os

TARGET_SR = 24000
FIXED_DURATION = 20
TARGET_SAMPLES = int(TARGET_SR * FIXED_DURATION)

def process_audio_file(input_path, output_path, target_sr, target_samples):
    try:
        y, sr = librosa.load(input_path, sr=target_sr, mono=True)
        current_samples = len(y)
        
        if current_samples > target_samples:
            start_index = (current_samples - target_samples) // 2
            y_processed = y[start_index : start_index + target_samples]
            
        elif current_samples < target_samples:
            padding_needed = target_samples - current_samples
            pad_left = padding_needed // 2
            pad_right = padding_needed - pad_left

            y_processed = np.pad(y, (pad_left, pad_right), mode='constant', constant_values=0)
            
        else:
            y_processed = y
            
        sf.write(output_path, y_processed, target_sr, format='WAV', subtype='PCM_16')
        print(f"Processed: {input_path} -> Saved to {output_path} with SR={target_sr} and Length={FIXED_DURATION}s")

    except Exception as e:
        print(f"Error processing {input_path}: {e}")

# output_dir = r'D:\main\cleaned_data'

# META_PATH = r"D:\main\metadata\Metadata_Train.csv"
# DATA_PATH = r"D:\main\Train_submission"

output_dir = r'D:\main\cleaned_test_set'

META_PATH = r"D:\main\metadata\Metadata_Test.csv"
DATA_PATH = r"D:\main\Test_submission"

if os.path.exists(output_dir):
    print("Valid Folder .")

    metadata = pd.read_csv(META_PATH)
    for i , row in metadata.iterrows():
        file_path = os.path.join(DATA_PATH, row["FileName"])
        output_path = os.path.join(output_dir ,f"{(row["FileName"]).split('.')[0]}_proc.wav")
        process_audio_file(file_path , output_path , TARGET_SR ,TARGET_SAMPLES) 
else:
    raise ValueError("There's no output_dir name", output_dir)