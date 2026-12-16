# Fav_song_ML

A small deep learning project that tries to guess **whether I will like a song**, just by listening to it.

I always want new music but rarely have time to go through YouTube Music or Spotify. So I trained a model on songs I like and songs I do not, and asked it to sort new songs for me.

> **Status: a learning project.** The model is right a little more than half the time (see [Results](#results)), so it is not good enough to trust yet.

## How it works

```
YouTube link  ->  20-second WAV clip  ->  MFCC "picture" of the sound  ->  small CNN  ->  like / dislike
```

1. **Download and clean.** Each song link is downloaded with yt-dlp and cut to a 20-second clip at a 24 kHz sample rate. Shorter clips keep training fast and skip long intros.
2. **MFCC.** Each clip becomes an MFCC (Mel-frequency cepstral coefficients), which turns sound into a time-by-frequency picture. It uses the Mel scale, which is closer to how humans hear and is common in speech recognition. This project uses 40 coefficients.
3. **CNN.** A convolutional neural network looks at that picture and outputs the chance of "like" and "dislike".

### Model

| Step | Details |
|---|---|
| 3 convolution blocks | 16, 32 and 64 filters (3x3), each followed by Batch Normalization and ReLU |
| Pooling | Adaptive average pooling to 10x10 |
| Classifier | Linear layer (128 units), then a final layer with 2 outputs and softmax |
| Loss / optimizer | CrossEntropyLoss, Adam, learning rate 0.001 |
| Training | Batch size 16, 15 epochs |

## Dataset

I made the dataset myself:

- **40** songs I like
- **100** random songs I did not pick as favorites
- **15** songs kept aside for testing

The song list is a CSV with two columns, `URL` and `Class` (`like` or `dislike`). The CSV files and audio are **not in this repo**, because I am not sure about copyright.

## Results

Measured on the test songs:

| Metric | Score |
|---|---|
| Accuracy | 0.5714 |
| Precision | 0.6250 |
| Recall | 0.6250 |

The training loss mostly goes down over 15 epochs, with small bumps caused by random batches.

Accuracy is low. Likely reasons are a small dataset and a simple model. Things to try next: more songs, tuning hyperparameters and a deeper network.

## Files

| File | What it does |
|---|---|
| `ML_DownloadAndCleaning.py` | Downloads songs from a CSV of links and saves 20-second WAV clips plus a `dataset.csv` |
| `ML_Modelingandtraining.py` | Builds the dataset, defines the CNN, trains it and saves `fav_song_cnn.pth` |
| `ML_testing.py` | Loads the saved model, predicts on test clips and prints the results |
| `analyst.py` | Draws the MFCC picture and training loss graph, and computes accuracy, precision and recall |
| `fav_song_cnn.pth` | The trained model weights |

## Try it yourself

```bash
pip install yt-dlp librosa soundfile numpy pandas torch scikit-learn matplotlib
```

yt-dlp also needs [ffmpeg](https://ffmpeg.org/download.html) installed to extract audio.

1. Make a CSV of song links with the columns `URL` and `Class` (`like` / `dislike`).
2. Run `ML_DownloadAndCleaning.py` to create the WAV clips and `dataset.csv`.
3. Run `ML_Modelingandtraining.py` to train and save the model.
4. Run `ML_testing.py` on a separate set of test clips.

The scripts currently use Windows paths such as `D:\main\Fav_song_ML\audio_data`. Change `WAV_FOLDER`, `MODEL_PATH` and `TEST_WAV_FOLDER` at the top of the files to match your machine. In `ML_DownloadAndCleaning.py`, switch between the training set and test set by changing `OUTPUT_DIR` and `INPUT_CSV_FILE`.

## Reference

Logan, B. (2000). *Mel Frequency Cepstral Coefficients for music modeling.* Proceedings of the International Symposium on Music Information Retrieval (ISMIR), 1-11.

Further reading: [librosa MFCC](https://librosa.org/doc/latest/generated/librosa.feature.mfcc.html), [PyTorch tutorials](https://pytorch.org/tutorials/)
