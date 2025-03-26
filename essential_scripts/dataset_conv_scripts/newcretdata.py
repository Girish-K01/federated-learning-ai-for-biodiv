import os
import shutil
import pandas as pd
import random
import glob
import hashlib

# Set random seed for reproducibility
random.seed(42)

# Load labels from Excel
excel_file = "./data.xlsx"
print(f"Loading data from {excel_file}...")
if not os.path.exists(excel_file):
    print(f"ERROR: Excel file not found at {excel_file}")
    exit(1)

data_df = pd.read_excel(excel_file)
print(f"Excel file loaded. Shape: {data_df.shape}")
print(f"Columns in Excel: {data_df.columns.tolist()}")

# Check if required columns exist
if 'file_name' not in data_df.columns or 'category_id' not in data_df.columns:
    print(f"ERROR: Required columns 'file_name' and/or 'category_id' not found in Excel file.")
    print(f"Available columns: {data_df.columns.tolist()}")
    exit(1)

# Check for duplicate filenames in Excel
duplicate_files = data_df[data_df.duplicated('file_name')]['file_name'].tolist()
if duplicate_files:
    print(f"WARNING: Found {len(duplicate_files)} duplicate filenames in Excel.")
    print(f"First 5 duplicates: {duplicate_files[:5]}")
    # Keep only the first occurrence of each filename
    data_df = data_df.drop_duplicates('file_name', keep='first')
    print(f"After removing duplicates, Excel shape: {data_df.shape}")

# Define original dataset path
image_dir = "/workspace/axolotl/flowerproject/vision_dataset_download/animals_bb"
print(f"Checking image directory: {image_dir}")
if not os.path.exists(image_dir):
    print(f"ERROR: Image directory not found at {image_dir}")
    exit(1)

# Define new dataset directory (Hugging Face format)
new_dataset_dir = "/workspace/axolotl/flowerproject/dataset_flower"
# Remove existing dataset directory if it exists
if os.path.exists(new_dataset_dir):
    print(f"Removing existing dataset directory: {new_dataset_dir}")
    shutil.rmtree(new_dataset_dir)
os.makedirs(new_dataset_dir, exist_ok=True)

# Match files with .jpg.jpg extension as indicated in the previous output
valid_data = []
processed_files = set()  # To track files we've already processed
file_hash_map = {}  # To track file content hashes to detect duplicates

for index, row in data_df.iterrows():
    file_name = row['file_name']
    category = row['category_id']
    
    # Skip this file if we've already processed it
    if file_name in processed_files:
        print(f"Skipping duplicate filename: {file_name}")
        continue
    
    # Check if the image exists with .jpg.jpg extension
    full_path = os.path.join(image_dir, file_name + ".jpg.jpg")
    if os.path.exists(full_path):
        # Calculate file hash to detect duplicate content
        with open(full_path, 'rb') as f:
            file_hash = hashlib.md5(f.read()).hexdigest()
        
        if file_hash in file_hash_map:
            print(f"Skipping duplicate content: {file_name} (same as {file_hash_map[file_hash]})")
            continue
        
        file_hash_map[file_hash] = file_name
        valid_data.append((file_name, category, full_path))
        processed_files.add(file_name)

print(f"Total valid unique images found: {len(valid_data)}")
print(f"Total unique filenames processed: {len(processed_files)}")

if len(valid_data) == 0:
    print("ERROR: No valid images found.")
    exit(1)

# Get unique categories and create encoder
category_counts = {}
for _, category, _ in valid_data:
    category_counts[category] = category_counts.get(category, 0) + 1

categories = sorted(category_counts.keys())
label_encoder = {category: idx for idx, category in enumerate(categories)}

print(f"Total unique categories: {len(categories)}")
print(f"Category encoding range: 0 to {len(categories)-1}")
print(f"Top 5 categories by count:")
for category, count in sorted(category_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
    print(f"  - Category {category}: {count} images (encoded as {label_encoder[category]})")

# Split data into train and test sets
train_ratio = 0.8
random.shuffle(valid_data)
split_idx = int(len(valid_data) * train_ratio)
train_data = valid_data[:split_idx]
test_data = valid_data[split_idx:]

print(f"Train set size: {len(train_data)}")
print(f"Test set size: {len(test_data)}")

# Create directories and copy files
for split_name, split_data in [("train", train_data), ("test", test_data)]:
    split_dir = os.path.join(new_dataset_dir, split_name)
    os.makedirs(split_dir, exist_ok=True)
    
    # Process each image in the split
    copied_count = 0
    category_in_split = set()
    
    for file_name, category, src_path in split_data:
        # Get encoded category label
        encoded_category = label_encoder[category]
        category_in_split.add(encoded_category)
        
        # Create category directory if it doesn't exist
        category_dir = os.path.join(split_dir, str(encoded_category))
        os.makedirs(category_dir, exist_ok=True)
        
        # Define destination path
        dest_path = os.path.join(category_dir, file_name + ".jpg")
        
        # Copy the image
        try:
            shutil.copy(src_path, dest_path)
            copied_count += 1
        except Exception as e:
            print(f"Error copying {src_path} to {dest_path}: {e}")
    
    print(f"Copied {copied_count} images to {split_name} set")
    print(f"Number of categories in {split_name} set: {len(category_in_split)}")

# Ensure all categories are in both train and test sets
train_categories = set(os.listdir(os.path.join(new_dataset_dir, "train")))
test_categories = set(os.listdir(os.path.join(new_dataset_dir, "test")))

missing_in_test = train_categories - test_categories
if missing_in_test:
    print(f"WARNING: {len(missing_in_test)} categories are in train but missing in test")
    # Create empty directories for these categories in test
    for category in missing_in_test:
        os.makedirs(os.path.join(new_dataset_dir, "test", category), exist_ok=True)

missing_in_train = test_categories - train_categories
if missing_in_train:
    print(f"WARNING: {len(missing_in_train)} categories are in test but missing in train")
    # Create empty directories for these categories in train
    for category in missing_in_train:
        os.makedirs(os.path.join(new_dataset_dir, "train", category), exist_ok=True)

# Verify the number of images and categories in the new dataset
train_images = sum([len(os.listdir(os.path.join(new_dataset_dir, "train", d))) 
                  for d in os.listdir(os.path.join(new_dataset_dir, "train"))])
test_images = sum([len(os.listdir(os.path.join(new_dataset_dir, "test", d))) 
                  for d in os.listdir(os.path.join(new_dataset_dir, "test"))])
total_categories = len(os.listdir(os.path.join(new_dataset_dir, "train")))

print("\nDataset Structure Verification:")
print(f"Total images in train set: {train_images}")
print(f"Total images in test set: {test_images}")
print(f"Total categories: {total_categories}")
print(f"Total images: {train_images + test_images}")

print("\nDataset conversion complete!")