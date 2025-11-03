import torch
import librosa
import numpy as np


def predict_file(file_path, model, label_map, n_mfcc=40):
    y, _ = librosa.load(file_path, sr=24000, duration=20)
    mfcc = librosa.feature.mfcc(y=y, sr=24000, n_mfcc=n_mfcc).T
    mfcc = np.expand_dims(mfcc, axis=0)  # channel dim
    mfcc_tensor = torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0)  # batch dim

    model.eval()
    with torch.no_grad():
        output = model(mfcc_tensor)
        pred_idx = torch.argmax(output, dim=1).item()
        idx_to_label = {v:k for k,v in label_map.items()}
        return idx_to_label[pred_idx]

# ตัวอย่าง
file_path = "D:\main\Test_submission\whatever-you-say-piano-27291.wav"
pred_class = predict_file(file_path, model, label_map)
print("Predicted Class:", pred_class)
