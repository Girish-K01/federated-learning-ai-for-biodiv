import os
import librosa
import numpy as np
import multiprocessing
from pathlib import Path
import soundfile as sf
import concurrent.futures
import logging
from tqdm import tqdm

class AudioSpectrogramConverter:
    def __init__(self, 
                 sr=16000, 
                 n_mels=128, 
                 n_fft=2048, 
                 hop_length=512, 
                 fmax=8000,
                 power=2.0):
        """
        Initialize spectrogram conversion parameters
        
        Args:
            sr (int): Target sample rate
            n_mels (int): Number of mel bands
            n_fft (int): FFT window size
            hop_length (int): Number of samples between successive frames
            fmax (int): Maximum frequency
            power (float): Exponent for the magnitude spectrogram
        """
        self.sr = sr
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.fmax = fmax
        self.power = power
        
        # Configure logging
        logging.basicConfig(
            level=logging.INFO, 
            format='%(asctime)s - %(levelname)s: %(message)s'
        )
        self.logger = logging.getLogger(__name__)

    def load_audio(self, wav_path):
        """
        Load audio file with robust error handling
        
        Args:
            wav_path (str): Path to the wav file
        
        Returns:
            tuple: Loaded audio time series and sample rate
        """
        try:
            # Use soundfile for more robust audio loading
            y, orig_sr = sf.read(wav_path)
            
            # Resample if necessary
            if orig_sr != self.sr:
                y = librosa.resample(y, orig_sr=orig_sr, target_sr=self.sr)
            
            # Handle stereo to mono conversion
            if y.ndim > 1:
                y = librosa.to_mono(y)
            
            return y
        except Exception as e:
            self.logger.error(f"Error loading {wav_path}: {e}")
            return None

    def create_mel_spectrogram(self, y):
        """
        Create mel spectrogram with multiple preprocessing steps
        
        Args:
            y (np.ndarray): Audio time series
        
        Returns:
            np.ndarray: Processed mel spectrogram
        """
        if y is None:
            return None
        
        # Compute mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=y, 
            sr=self.sr, 
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            fmax=self.fmax,
            power=self.power
        )
        
        # Convert to log scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Optional: Normalize spectrogram
        mel_spec_db = (mel_spec_db - mel_spec_db.mean()) / mel_spec_db.std()
        
        return mel_spec_db

    def process_file(self, wav_path, npy_path):
        """
        Process a single audio file
        
        Args:
            wav_path (str): Input wav file path
            npy_path (str): Output numpy file path
        
        Returns:
            bool: Processing success status
        """
        try:
            # Load audio
            y = self.load_audio(wav_path)
            
            # Generate spectrogram
            spec = self.create_mel_spectrogram(y)
            
            if spec is not None:
                # Save spectrogram
                np.save(npy_path, spec)
                return True
            return False
        except Exception as e:
            self.logger.error(f"Error processing {wav_path}: {e}")
            return False

    def process_dataset(self, audio_root, numpy_root, max_workers=None):
        """
        Process entire dataset with parallel processing
        
        Args:
            audio_root (str): Root directory of audio files
            numpy_root (str): Root directory for numpy spectrograms
            max_workers (int, optional): Number of parallel workers
        """
        # Determine max workers based on CPU cores if not specified
        if max_workers is None:
            max_workers = max(1, multiprocessing.cpu_count() - 1)
        
        # Collect all wav files
        wav_files = list(Path(audio_root).rglob('*.wav'))
        
        self.logger.info(f"Found {len(wav_files)} wav files. Processing...")
        
        # Use ThreadPoolExecutor for I/O-bound tasks
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Prepare futures
            futures = []
            for wav_path in wav_files:
                # Preserve directory structure
                rel_path = wav_path.relative_to(audio_root)
                npy_dir = Path(numpy_root) / rel_path.parent
                npy_dir.mkdir(parents=True, exist_ok=True)
                
                npy_path = npy_dir / (wav_path.stem + '.npy')
                
                # Submit task
                future = executor.submit(
                    self.process_file, 
                    str(wav_path), 
                    str(npy_path)
                )
                futures.append(future)
            
            # Track progress
            successful = 0
            with tqdm(total=len(futures), desc="Processing") as pbar:
                for future in concurrent.futures.as_completed(futures):
                    if future.result():
                        successful += 1
                    pbar.update(1)
        
        self.logger.info(f"Processed {successful}/{len(wav_files)} files successfully")

def main():
    audio_dataset = "./audio_dataset"
    numpy_dataset = "./spectrogram_dataset"
    
    # Create converter instance with custom parameters
    converter = AudioSpectrogramConverter(
        sr=16000,           # Sample rate
        n_mels=128,         # Number of mel bands
        n_fft=2048,         # FFT window size
        hop_length=512,     # Hop length
        fmax=8000,          # Max frequency
        power=2.0           # Spectrogram power
    )
    
    # Process dataset
    converter.process_dataset(audio_dataset, numpy_dataset)

if __name__ == "__main__":
    main()