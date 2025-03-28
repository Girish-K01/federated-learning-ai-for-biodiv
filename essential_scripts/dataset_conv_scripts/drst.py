import os
import shutil
import pandas as pd

# Load labels from Excel
excel_file = "./final_data.xlsx"
data_df = pd.read_excel(excel_file)[['file_name', 'category_id']]

# Normalize category_id to avoid hidden duplicates
data_df['category_id'] = data_df['category_id'].astype(str).str.strip()

# Define original dataset path
image_dir = "/workspace/axolotl/flowerproject/animals_balanced_bb"

# Define new dataset directory (Flower format)
new_dataset_dir = "/workspace/axolotl/flowerproject/vision_dataset"

# Check unique categories BEFORE encoding
labels = list(data_df['category_id'])
print("Unique categories before encoding:", len(set(labels)))

# Encode labels correctly
label_encoder = {label: idx for idx, label in enumerate(sorted(set(labels)))}
encoded_labels = [label_encoder[label] for label in labels]
print("Unique encoded categories:", len(set(encoded_labels)))

# Define dataset splits
train_ratio = 0.8
split_map = {}
data_df = data_df.sample(frac=1, random_state=42).reset_index(drop=True)
split_point = int(len(data_df) * train_ratio)

for i, row in data_df.iterrows():
    split_map[row["file_name"]] = "train" if i < split_point else "test"

# Create necessary directories and copy images
for index, row in data_df.iterrows():
    file_name = row["file_name"]
    category = row["category_id"]
    split = split_map[file_name]

    # Ensure category is mapped correctly
    encoded_category = str(label_encoder[category])

    # Define source and destination paths
    src_path = os.path.join(image_dir, file_name + ".jpg.jpg")
    dest_dir = os.path.join(new_dataset_dir, split, encoded_category)

    # Ensure category directories exist
    os.makedirs(dest_dir, exist_ok=True)

    # Copy image to new directory
    dest_path = os.path.join(dest_dir, file_name + ".jpg")
    if os.path.exists(src_path):
        shutil.copy(src_path, dest_path)

print("Dataset restructuring complete!")
