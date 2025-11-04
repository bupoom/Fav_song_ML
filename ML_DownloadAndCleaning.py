import yt_dlp
import librosa
import soundfile as sf
import csv
from pathlib import Path
import glob
import numpy as np 

SAMPLE_RATE = 24000 
DURATION = 20

# OUTPUT_DIR = Path('audio_data') 
# OUTPUT_DIR.mkdir(exist_ok=True)
# INPUT_CSV_FILE = 'urls_input.csv'

OUTPUT_DIR = Path('audio_test_data') 
OUTPUT_DIR.mkdir(exist_ok=True)
INPUT_CSV_FILE = 'testset_url.csv'

def download_and_process_audio(url, base_filename, label):
    temp_prefix = f'{base_filename}_temp'
    
    try:
        ydl_opts = {
            'format': 'bestaudio/best',
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'wav',
                'preferredquality': '192',
            }],
            'outtmpl': str(OUTPUT_DIR / temp_prefix), 
            'quiet': True,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        
        temp_file_pattern_full = str(OUTPUT_DIR / f'{temp_prefix}.*')
        temp_files_found = glob.glob(temp_file_pattern_full)
        temp_files = [Path(f) for f in temp_files_found if not Path(f).suffix == '.ytdl']
            
        if not temp_files:
            raise FileNotFoundError(f"there's no file for {url}")
            
        temp_file = temp_files[0]
        audio_full, sr_original = librosa.load(temp_file, sr=None)
        full_duration = librosa.get_duration(y=audio_full, sr=sr_original)
        
        if full_duration < DURATION:
            start_time = 0 
        else:
            start_time = (full_duration - DURATION) / 2

        audio_center, sr_final = librosa.load(
            temp_file, 
            sr=SAMPLE_RATE, 
            offset=start_time, 
            duration=DURATION
        )
        
        if len(audio_center) == 0:
            raise Exception("invalid file type")
            
        output_filename = f'{base_filename}.wav'
        output_file = OUTPUT_DIR / output_filename
        sf.write(output_file, audio_center, SAMPLE_RATE)
        
        if temp_file.exists():
            print(f"  * delete: {temp_file.name}")
            temp_file.unlink()
        
        print(f"validate success: {output_file} (Sample Rate: {SAMPLE_RATE} Hz)")
        return base_filename, label
        
    except Exception as e:
        print(f"Error:{base_filename} ({url}): {e}")
        for temp_path in glob.glob(str(OUTPUT_DIR / f'{temp_prefix}.*')):
            Path(temp_path).unlink(missing_ok=True)
        return None, None

def main():
    input_data = []
    
    try:
        with open(INPUT_CSV_FILE, 'r', newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)
            print(f"read {INPUT_CSV_FILE} successfully (Header: {header})")
            for i, row in enumerate(reader):
                if len(row) >= 2:
                    url = row[0].strip()
                    label = row[1].strip().lower()
                    input_data.append((url, label))
                else:
                    print(f"ข้อมูลไม่ครบ แถวที่ {i+2}: {row}")

    except FileNotFoundError:
        print(f"not found {INPUT_CSV_FILE}")
        return
    except Exception as e:
        print(f"error reading CSV {e}")
        return

    dataset = []
    
    print(f"--- Start Process CSV ---")
    
    for i, (url, label) in enumerate(input_data):
        base_filename = f'{label}_{i:02d}' 
        
        result_filename_base, result_label = download_and_process_audio(url, base_filename, label)
        
        if result_filename_base:
            dataset.append((result_filename_base, result_label))
    
    csv_path = OUTPUT_DIR / 'dataset.csv'
    if dataset:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['FileName', 'Class'])
            writer.writerows(dataset)
        
        print("--- conclusion ---")
        print(f"len: **{len(dataset)}**")
        print(f"csv pathname: **{csv_path}**")
        print(f"dir pathname: **{OUTPUT_DIR.resolve()}**")
    else:
        print("\nไม่มีการดาวน์โหลด")

if __name__ == "__main__":
    main()