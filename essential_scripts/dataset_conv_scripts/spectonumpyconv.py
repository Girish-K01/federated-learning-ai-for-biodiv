# import os
# import librosa
# import numpy as np

# def create_spectrogram(wav_path, npy_path):
#     y, sr = librosa.load(wav_path, sr=16000)  # Load with fixed sample rate
    
#     # Compute spectrogram
#     S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
#     S_db = librosa.power_to_db(S, ref=np.max)  # Keep floating-point precision
    
#     # Save as .npy
#     np.save(npy_path, S_db)
#     print(f"Saved: {npy_path}")

# def process_dataset(audio_root, spectrogram_root):
#     for root, _, files in os.walk(audio_root):
#         for file in files:
#             if file.endswith('.wav'):
#                 wav_path = os.path.join(root, file)
#                 rel_path = os.path.relpath(root, audio_root)  # Preserve class structure
#                 spec_dir = os.path.join(spectrogram_root, rel_path)
#                 os.makedirs(spec_dir, exist_ok=True)
                
#                 npy_path = os.path.join(spec_dir, file.replace('.wav', '.npy'))
#                 create_spectrogram(wav_path, npy_path)

# if __name__ == "__main__":
#     audio_dataset = "./audio_dataset"
#     spectrogram_dataset = "./spectrogram_npy"
#     process_dataset(audio_dataset, spectrogram_dataset)
import os
import librosa
import numpy as np
from pathlib import Path

def create_spectrogram_numpy(wav_path, npy_path):
    # Load audio with a fixed sample rate
    y, sr = librosa.load(wav_path, sr=16000)
    
    # Compute spectrogram
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    
    # Convert to decibel scale if needed
    S_db = librosa.power_to_db(S, ref=np.max)
    
    # Save as NumPy array
    np.save(npy_path, S_db)
    print(f"Saved spectrogram: {wav_path} -> {npy_path}")

def process_dataset(audio_root, numpy_root):
    for root, dirs, files in os.walk(audio_root):
        for file in files:
            if file.endswith('.wav'):
                wav_path = os.path.join(root, file)
                rel_path = os.path.relpath(root, audio_root)
                
                # Preserve class structure
                npy_dir = os.path.join(numpy_root, rel_path)
                os.makedirs(npy_dir, exist_ok=True)
                
                npy_path = os.path.join(npy_dir, file.replace('.wav', '.npy'))
                create_spectrogram_numpy(wav_path, npy_path)

if __name__ == "__main__":
    audio_dataset = "./audio_dataset"
    numpy_dataset = "./spectrogram_dataset"
    process_dataset(audio_dataset, numpy_dataset)
