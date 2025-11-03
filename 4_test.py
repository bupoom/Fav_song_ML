import torch
import torch.nn as nn
import numpy as np
import librosa
import pandas as pd
import os

# --- CNN model class ต้องเหมือน train.py ---
class CNN(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.AdaptiveAvgPool2d((10,10))
        self.fc1 = nn.Linear(64*10*10, 128)
        self.fc2 = nn.Linear(128, n_classes)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# --- Load trained model ---
checkpoint = torch.load(r"D:\main\instrument_cnn.pth", map_location='cpu')
label_map = checkpoint['label_map']
model = CNN(n_classes=len(label_map))
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# --- MFCC extractor ---
def extract_mfcc(file_path, n_mfcc=40, duration=20):
    y, _ = librosa.load(file_path, sr=24000, duration=duration)
    mfcc = librosa.feature.mfcc(y=y, sr=24000, n_mfcc=n_mfcc).T
    mfcc = np.expand_dims(mfcc, axis=0)  # channel dim
    return torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0)  # batch dim

# --- Load cleaned test metadata ---
test_metadata = pd.read_csv(r"D:\main\metadata\Metadata_Test.csv")
wav_folder = r"D:\main\cleaned_test_set"

# --- Test loop & Accuracy ---
correct = 0
total = 0
idx_to_label = {v:k for k,v in label_map.items()}

for idx, row in test_metadata.iterrows():
    filename = row['FileName'].split('.')[0] + "_proc.wav"
    file_path = os.path.join(wav_folder, filename)
    if not os.path.exists(file_path):
        print(f"Warning: {file_path} not found")
        continue
    
    mfcc_tensor = extract_mfcc(file_path)
    with torch.no_grad():
        output = model(mfcc_tensor)
        predicted_idx = torch.argmax(output, dim=1).item()
        true_idx = label_map[row['Class']]
        total += 1
        if predicted_idx == true_idx:
            correct += 1

accuracy = correct / total if total > 0 else 0
print(f"Test Accuracy: {accuracy:.4f}")
