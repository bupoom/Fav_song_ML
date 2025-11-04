import librosa
import librosa.display
import matplotlib.pyplot as plt

def EXAMPLE_MFCC():
    file_path = r"D:\main\Fav_song_ML\audio_data\like_26.wav"
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mfcc, x_axis='time', sr=sr)
    plt.colorbar(label='MFCC Coefficients')
    plt.title('MFCC of dislike_46.wav')
    plt.tight_layout()
    plt.show()

EXAMPLE_MFCC()