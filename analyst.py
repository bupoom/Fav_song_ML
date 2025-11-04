import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay

def EXAMPLE_MFCC():
    file_path = r"D:\main\Fav_song_ML\audio_data\like_26.wav"
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mfcc, x_axis='time', sr=sr)
    plt.colorbar(label='MFCC Coefficients')
    plt.title('MFCC of like_26.wav')
    plt.tight_layout()
    plt.show()

def plot_training_progress():
    epochs = np.arange(1, 16)
    losses = [0.7622, 1.0739, 0.7861, 0.7552, 0.6300,
              0.5295, 0.4964, 0.4875, 0.4194, 0.3633,
              0.3984, 0.4329, 0.2453, 0.2095, 0.2153]

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, losses, marker='o', color='blue', label='Training Loss')
    plt.title("Training Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

def evaluate_metrics():

    true_classes = ['like','like','dislike','dislike','dislike','dislike',
                    'like','like','dislike','like','dislike','dislike','like','dislike']
    predicted_classes = ['dislike','like','dislike','dislike','dislike','like',
                         'like','like','like','dislike','dislike','like','dislike','dislike']

    mapping = {'like': 0, 'dislike': 1}
    y_true = [mapping[c] for c in true_classes]
    y_pred = [mapping[c] for c in predicted_classes]

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)

    print("=== ผลการประเมิน ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['like', 'dislike'])
    disp.plot(cmap='Blues')
    plt.title("Confusion Matrix")
    plt.show()

if __name__ == "__main__":
    print("แสดง MFCC ของตัวอย่างไฟล์:")
    EXAMPLE_MFCC()

    print("\nแสดงกราฟ Loss จากการเทรน:")
    plot_training_progress()

    print("\nคำนวณ Metric หลังการทดสอบ:")
    evaluate_metrics()
