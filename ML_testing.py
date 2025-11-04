import torch
import torch.nn as nn
import numpy as np
import librosa
import pandas as pd
import os
from pathlib import Path

MODEL_PATH = r"D:\main\Fav_song_ML\fav_song_cnn.pth"
TEST_WAV_FOLDER = r"D:\main\Fav_song_ML\audio_test_data"
TEST_METADATA_PATH = os.path.join(TEST_WAV_FOLDER, 'dataset.csv')

N_MFCC = 40
SR = 24000
DURATION = 20.0 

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

# --- 3. Load trained model ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using Device for Inference: {device}")

try:
    checkpoint = torch.load(MODEL_PATH, map_location=device)
except FileNotFoundError:
    print(f"❌ ERROR: ไม่พบไฟล์โมเดลที่: {MODEL_PATH}. กรุณาตรวจสอบพาธให้ถูกต้อง")
    exit()

label_map = checkpoint['label_map']
model = CNN(n_classes=len(label_map)).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"✅ โหลดโมเดลสำเร็จ. คลาส: {label_map}")

# --- 4. MFCC extractor ---
def extract_mfcc(file_path):
    """สกัด MFCC และเตรียม Tensor สำหรับโมเดล"""
    try:
        y, _ = librosa.load(file_path, sr=SR, duration=DURATION)
        mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC).T
        mfcc = np.expand_dims(mfcc, axis=0)  # [1, Time steps, n_mfcc]
        # ต้องเพิ่มมิติ Batch: [1, 1, Time steps, n_mfcc]
        mfcc_tensor = torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0).to(device) 
        return mfcc_tensor
    except Exception as e:
        print(f"❌ Error extracting MFCC from {Path(file_path).name}: {e}")
        return None

# --- 5. Load test metadata ---
try:
    test_metadata = pd.read_csv(TEST_METADATA_PATH)
except FileNotFoundError:
    print(f"❌ ERROR: ไม่พบไฟล์ Metadata Test ที่: {TEST_METADATA_PATH}. กรุณาตรวจสอบพาธ")
    exit()
print(f"✅ โหลด Metadata Test สำเร็จ. จำนวนไฟล์: {len(test_metadata)}")

# --- 6. Test loop & Accuracy ---
correct = 0
total = 0
idx_to_label = {v:k for k,v in label_map.items()}
results = [] # สำหรับเก็บผลลัพธ์โดยละเอียด

print("\n--- เริ่มต้นการทดสอบ ---")
for idx, row in test_metadata.iterrows():
    # แก้ไขชื่อไฟล์: ใช้ FileName ตรงๆ เพราะไฟล์ WAV ถูกบันทึกเป็น disliked_XX.wav แล้ว
    filename = row['FileName']
    if not filename.lower().endswith('.wav'):
        filename += '.wav'
    file_path = os.path.join(TEST_WAV_FOLDER, filename)
    true_label = row['Class']
    
    if not os.path.exists(file_path):
        results.append({'FileName': filename, 'TrueClass': true_label, 'PredictedClass': 'N/A', 'Result': 'File Not Found'})
        continue
    
    mfcc_tensor = extract_mfcc(file_path)
    
    if mfcc_tensor is None:
        results.append({'FileName': filename, 'TrueClass': true_label, 'PredictedClass': 'N/A', 'Result': 'MFCC Error'})
        continue

    with torch.no_grad():
        output = model(mfcc_tensor)
        predicted_idx = torch.argmax(output, dim=1).item()
        predicted_label = idx_to_label[predicted_idx]
        
        true_idx = label_map.get(true_label)
        
        # ตรวจสอบว่าคลาสจริงอยู่ใน label_map หรือไม่
        if true_idx is None:
             results.append({'FileName': filename, 'TrueClass': true_label, 'PredictedClass': predicted_label, 'Result': 'Unknown True Class'})
             continue


        total += 1
        is_correct = (predicted_idx == true_idx)
        
        if is_correct:
            correct += 1
        
        results.append({
            'FileName': filename, 
            'TrueClass': true_label, 
            'PredictedClass': predicted_label, 
            'Result': 'Correct' if is_correct else 'Incorrect'
        })
        
        # แสดงผลลัพธ์บางส่วนเพื่อติดตาม
        if total % 10 == 0:
            print(f"Processed {total} files...")


# --- 7. แสดงผลลัพธ์สุดท้าย ---
accuracy = correct / total if total > 0 else 0
print("\n" + "=" * 40)
print("=== สรุปผลการทดสอบ ===")
print(f"ไฟล์ที่ประมวลผลสำเร็จ: {total}")
print(f"ทำนายถูกต้อง: {correct}")
print(f"Test Accuracy: **{accuracy:.4f}**")
print("=" * 40)

# สร้าง DataFrame เพื่อแสดงผลลัพธ์โดยละเอียด
results_df = pd.DataFrame(results)
print("\n--- รายงานผลลัพธ์โดยละเอียด (5 ตัวอย่างแรก) ---")
print(results_df)