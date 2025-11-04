import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import os
import librosa
from pathlib import Path

def JOIN(base , name ):
    return os.path.join(base , f"{name}.wav")

WAV_FOLDER = r"D:\main\Fav_song_ML\audio_data"
METADATA_PATH = os.path.join(WAV_FOLDER , 'dataset.csv') 

SR = 24000
DURATION = 20.0 
N_MFCC = 40

def validate_dataset(metadata, wav_folder):
    print("--- start validation ---")
    valid_data = []
    
    for i, row in metadata.iterrows():
        filename = row["FileName"]
        file_path = JOIN(WAV_FOLDER , filename) 
        
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}. skip this file")
            continue
        
        try:
            file_sr = librosa.get_samplerate(path=str(file_path))
            file_duration = librosa.get_duration(path=str(file_path))
            
            if file_sr != SR or file_duration < (DURATION - 1.0): 
                 print(f"err file type")
            else:
                valid_data.append(row)
        except Exception as e:
            print(f"error : {e}")
    
    print(f"validated:  found {len(valid_data)} can use:  {len(metadata)}")
    return pd.DataFrame(valid_data)


# --- Dataset MFCC  ---
class fav_song_dataset(torch.utils.data.Dataset):
    def __init__(self, metadata, wav_folder, label_map, n_mfcc=N_MFCC):
        self.metadata = metadata
        self.wav_folder = wav_folder
        self.label_map = label_map
        self.n_mfcc = n_mfcc  
        self.sr = SR
        self.duration = DURATION

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        filename = row['FileName'] 
        file_path = JOIN(self.wav_folder, filename) 
        y, _ = librosa.load(file_path, sr=self.sr, duration=self.duration)
        
        mfcc = librosa.feature.mfcc(y=y, sr=self.sr, n_mfcc=self.n_mfcc).T
        mfcc = np.expand_dims(mfcc, axis=0) 
        
        label = self.label_map[row['Class']]
        return torch.tensor(mfcc, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

# --- Model  ---
class CNN(nn.Module):
    def __init__(self, n_classes): 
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

# --- Load metadata และเตรียม Dataset ---
try:
    metadata_raw = pd.read_csv(METADATA_PATH)
except FileNotFoundError:
    print(f"{METADATA_PATH}.")
    exit()

metadata = validate_dataset(metadata_raw, WAV_FOLDER) 
if metadata.empty:
    exit()

label_list = metadata['Class'].unique()
label_map = {label: i for i,label in enumerate(label_list)}


dataset = fav_song_dataset(metadata, WAV_FOLDER, label_map)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using Device : " ,device)
model = CNN(n_classes=len(label_map)).to(device) 
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# --- Train ---
N_EPOCHS = 15

print(f"\n--- start ({N_EPOCHS} Epochs) ---")
for epoch in range(N_EPOCHS):
    model.train()
    running_loss = 0
    for X, y in dataloader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch {epoch+1}/{N_EPOCHS}, Loss: {running_loss/len(dataloader):.4f}")



SAVE_PATH = Path('fav_song_cnn.pth')
torch.save({
    'model_state_dict': model.state_dict(),
    'label_map': label_map
}, SAVE_PATH)
print(f"\nsaved models at: {SAVE_PATH.resolve()}")