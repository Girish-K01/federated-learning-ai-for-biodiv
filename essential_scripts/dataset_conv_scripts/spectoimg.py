import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def create_spectrogram(wav_path, jpg_path):
    y, sr = librosa.load(wav_path, sr=16000)  # Load with a fixed sample rate (adjust if needed)
    
    # # Compute spectrogram
    # S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    # S_db = librosa.power_to_db(S, ref=np.max)
    
    # Pad or truncate to 5 seconds
    target_length = int(5 * sr)
    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)))
    else:
        y = y[:target_length]
    
    # Compute the spectrogram
    S = librosa.stft(y, n_fft=800)
    S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)

    # Plot and save spectrogram
    plt.figure(figsize=(4, 4))  # Adjust size for better aspect ratio
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='mel')
    plt.axis('off')  # Remove axes for cleaner images
    plt.savefig(jpg_path, bbox_inches='tight', pad_inches=0, dpi=300)
    plt.close()

def process_dataset(audio_root, image_root):
    for root, _, files in os.walk(audio_root):
        for file in files:
            if file.endswith('.wav'):
                wav_path = os.path.join(root, file)
                rel_path = os.path.relpath(root, audio_root)  # Preserve class structure
                img_dir = os.path.join(image_root, rel_path)
                os.makedirs(img_dir, exist_ok=True)
                
                jpg_path = os.path.join(img_dir, file.replace('.wav', '.jpg'))
                create_spectrogram(wav_path, jpg_path)
                print(f"Converted: {wav_path} -> {jpg_path}")

if __name__ == "__main__":
    audio_dataset = "./audio_dataset_download"  # Change this if your dataset is stored elsewhere
    image_dataset = "./specto_dataset_large"  # New dataset name
    process_dataset(audio_dataset, image_dataset)
