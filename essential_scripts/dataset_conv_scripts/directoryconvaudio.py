import os
import shutil
import random

# Set paths
SOURCE_DIR = "./audio_dataset_large"  # Your original dataset
TARGET_DIR = "./specto_dataset_large"  # The new Flower-formatted dataset

# Get all class names and assign numeric labels
class_names = sorted(os.listdir(SOURCE_DIR))  # Sorted for consistency
class_mapping = {name: i for i, name in enumerate(class_names)}  # Map to 0-26

# Create target directories
for split in ["train", "test"]:
    for class_id in range(len(class_names)):  # Based on unique classes
        os.makedirs(os.path.join(TARGET_DIR, split, str(class_id)), exist_ok=True)

# Collect all audio files with their mapped class labels
all_data = []
for class_name in class_names:
    class_path = os.path.join(SOURCE_DIR, class_name)
    if os.path.isdir(class_path):
        class_id = class_mapping[class_name]  # Convert to numeric label
        for file in os.listdir(class_path):
            if file.endswith(".jpg"):
                all_data.append((os.path.join(class_path, file), class_id, file))

# Shuffle for randomness before splitting
random.shuffle(all_data)

# Define split ratio
split_index = int(0.8 * len(all_data))  # 80% train, 20% test
train_data, test_data = all_data[:split_index], all_data[split_index:]

# Function to copy files to the new structure
def copy_files(data_list, split):
    for src_path, class_id, filename in data_list:
        dest_path = os.path.join(TARGET_DIR, split, str(class_id), filename)
        shutil.copy(src_path, dest_path)

# Copy files
copy_files(train_data, "train")
copy_files(test_data, "test")

# Save class mapping for reference
with open(os.path.join(TARGET_DIR, "class_mapping.txt"), "w") as f:
    for name, idx in class_mapping.items():
        f.write(f"{idx}: {name}\n")

print("Dataset conversion complete!")
