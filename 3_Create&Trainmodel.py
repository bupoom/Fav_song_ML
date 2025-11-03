import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import os
import librosa

def validate_file():
    for i, row in metadata.iterrows():
        file_path = os.path.join(
            r"D:\main\cleaned_data", f"{(row["FileName"]).split('.')[0]}_proc.wav")
        if os.path.exists(file_path):
            try:
                SR = librosa.get_samplerate(path=file_path)
                duration = librosa.get_duration(path=file_path)
                if SR != 24000 or duration != 20.0:
                    raise ValueError(
                        f"File {i}: Doesn't have right SR and Duration")
            except:
                raise MemoryError("Can't Load to Librosa")
# validate_file()


def extract_mfcc(file_path, n_mfcc=40, duration=20):
    y, _ = librosa.load(file_path, sr=24000, duration=duration)
    mfcc = librosa.feature.mfcc(y=y, sr=24000, n_mfcc=n_mfcc)
    
    return mfcc.T


# --- Dataset + MFCC ---
class InstrumentDataset(torch.utils.data.Dataset):
    def __init__(self, metadata, wav_folder, label_map, n_mfcc=40):
        self.metadata = metadata
        self.wav_folder = wav_folder
        self.label_map = label_map
        self.n_mfcc = n_mfcc

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        filename = row['FileName'].split('.')[0] + "_proc.wav"
        file_path = os.path.join(self.wav_folder, filename)
        y, _ = librosa.load(file_path, sr=24000, duration=20)
        mfcc = librosa.feature.mfcc(y=y, sr=24000, n_mfcc=self.n_mfcc).T
        mfcc = np.expand_dims(mfcc, axis=0)
        label = self.label_map[row['Class']]
        return torch.tensor(mfcc, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

# --- Model ---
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

# --- Load metadata ---
metadata = pd.read_csv(r"D:\main\metadata\Metadata_Train.csv")
label_list = metadata['Class'].unique()
label_map = {label: i for i,label in enumerate(label_list)}
wav_folder = r"D:\main\cleaned_data"

dataset = InstrumentDataset(metadata, wav_folder, label_map)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using Device : " ,device)
model = CNN(n_classes=len(label_map)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# --- Train ---
for epoch in range(10):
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
    print(f"Epoch {epoch+1}, Loss: {running_loss/len(dataloader):.4f}")

# --- Save model ---
torch.save({
    'model_state_dict': model.state_dict(),
    'label_map': label_map
}, r"D:\main\instrument_cnn.pth")
