import yt_dlp
import os

SAVE_DIR = "songs"
os.makedirs(SAVE_DIR, exist_ok=True)

def download_youtube_audio(url, filename):
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': os.path.join(SAVE_DIR, filename + '.%(ext)s'),
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
            'preferredquality': '192',
        }],
        'quiet': True
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])w

# ตัวอย่างเพลง (จะใช้ลิงก์ playlist ก็ได้)
urls = [
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "https://www.youtube.com/watch?v=3JZ_D3ELwOQ",
]

for i, url in enumerate(urls):
    download_youtube_audio(url, f"song_{i}")
