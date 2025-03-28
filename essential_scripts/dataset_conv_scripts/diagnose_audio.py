import os
import logging
import numpy as np
import tensorflow as tf
from datasets import Dataset, Features, Array2D, Value

def load_numpy_spectrogram(file_path):
    """
    Load a NumPy spectrogram and return it with its label.
    
    Args:
        file_path (str): Path to the .npy file
    
    Returns:
        tuple: (spectrogram, label)
    """
    # Load the spectrogram
    spectrogram = np.load(file_path)
    
    # Extract label from directory structure
    # Assumes dataset is structured like: ./spectrogram_dataset/class_name/file.npy
    label = os.path.basename(os.path.dirname(file_path))
    
    return spectrogram, label

def create_huggingface_dataset(spectrogram_dir):
    """
    Create a HuggingFace dataset from NumPy spectrograms.
    
    Args:
        spectrogram_dir (str): Root directory of spectrograms
    
    Returns:
        datasets.Dataset: A HuggingFace dataset
    """
    # Collect all .npy files
    spectrogram_files = []
    labels = []
    spectrograms = []
    
    # Collect unique labels to create label mapping
    unique_labels = set()
    
    for root, dirs, files in os.walk(spectrogram_dir):
        for file in files:
            if file.endswith('.npy'):
                file_path = os.path.join(root, file)
                spectrogram = np.load(file_path)
                label = os.path.basename(os.path.dirname(file_path))
                
                spectrogram_files.append(file_path)
                labels.append(label)
                spectrograms.append(spectrogram)
                unique_labels.add(label)
    
    # Create label mapping
    label_map = {label: idx for idx, label in enumerate(sorted(unique_labels))}
    numeric_labels = [label_map[label] for label in labels]
    
    # Define features with explicit shape
    max_height = max(spec.shape[0] for spec in spectrograms)
    max_width = max(spec.shape[1] for spec in spectrograms)
    
    # Pad spectrograms to consistent size
    padded_spectrograms = [
        np.pad(spec, ((0, max_height - spec.shape[0]), (0, max_width - spec.shape[1])), mode='constant')
        for spec in spectrograms
    ]
    
    # Create dataset
    dataset = {
        'spectrogram': padded_spectrograms,
        'label': numeric_labels
    }
    
    features = Features({
        'spectrogram': Array2D(dtype='float32', shape=(max_height, max_width)),
        'label': Value(dtype='int32')
    })
    
    return Dataset.from_dict(dataset, features=features)

def diagnose_spectrogram_dataset(spectrogram_dir):
    """
    Diagnose the spectrogram dataset.
    
    Args:
        spectrogram_dir (str): Root directory of spectrograms
    """
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    try:
        # Create dataset
        dataset = create_huggingface_dataset(spectrogram_dir)
        
        logger.info(f"Total spectrograms: {len(dataset)}")
        
        # List unique labels
        unique_labels = set(dataset['label'])
        logger.info(f"Number of unique labels: {len(unique_labels)}")
        logger.info(f"Spectrogram shape: {dataset[0]['spectrogram'].shape}")
        
        # Sample a few spectrograms
        for i in range(min(5, len(dataset))):
            logger.info(f"Sample {i}:")
            logger.info(f"  Label: {dataset[i]['label']}")
            logger.info(f"  Spectrogram shape: {dataset[i]['spectrogram'].shape}")
    
    except Exception as e:
        logger.error(f"Error diagnosing dataset: {e}")
        import traceback
        traceback.print_exc()

# Example usage
if __name__ == "__main__":
    spectrogram_dir = "./spectrogram_dataset"
    diagnose_spectrogram_dataset(spectrogram_dir)