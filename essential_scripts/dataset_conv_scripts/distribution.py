import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# Define dataset paths
original_dataset_path = "/workspace/axolotl/flowerproject/specto_dataset_large"
# new_dataset_path = "./dataset_flower_final"

# # Create output directory if it doesn't exist
# if os.path.exists(new_dataset_path):
#     print(f"Removing existing output directory: {new_dataset_path}")
#     shutil.rmtree(new_dataset_path)
# os.makedirs(new_dataset_path, exist_ok=True)

# Function to count images per class
def count_images(dataset_path):
    class_counts = defaultdict(lambda: {'train': 0, 'test': 0, 'total': 0})
    total_images = {'train': 0, 'test': 0, 'total': 0}
    
    for split in ['train', 'test']:
        split_path = os.path.join(dataset_path, split)
        if not os.path.exists(split_path):
            print(f"Warning: {split_path} does not exist!")
            continue
            
        for class_label in os.listdir(split_path):
            class_path = os.path.join(split_path, class_label)
            if os.path.isdir(class_path):
                num_images = len(os.listdir(class_path))
                class_counts[class_label][split] = num_images
                class_counts[class_label]['total'] += num_images
                total_images[split] += num_images
                total_images['total'] += num_images
    
    return class_counts, total_images

# Count samples in train and test
class_counts, total_images = count_images(original_dataset_path)

# Calculate statistics
train_counts = [counts['train'] for counts in class_counts.values()]
test_counts = [counts['test'] for counts in class_counts.values()]
total_counts = [counts['total'] for counts in class_counts.values()]

# Compute thresholds
mean_samples = np.mean(total_counts)
median_samples = np.median(total_counts)
percentile_5 = np.percentile(total_counts, 5)  # Bottom 5% threshold
percentile_10 = np.percentile(total_counts, 10)  # Bottom 10% threshold

# Choose a final threshold (adaptive based on dataset characteristics)
min_acceptable_samples = 5  # Absolute minimum samples needed for a class
adaptive_threshold = max(min_acceptable_samples, int(percentile_5))

# Identify classes to remove
classes_to_remove = []
classes_to_keep = []
for class_label, counts in class_counts.items():
    # Remove if total samples is below threshold
    if counts['total'] < adaptive_threshold:
        classes_to_remove.append((class_label, counts))
    # Also remove if either train or test has zero samples
    elif counts['train'] == 0 or counts['test'] == 0:
        classes_to_remove.append((class_label, counts))
    else:
        classes_to_keep.append((class_label, counts))

# Sort for better reporting
classes_to_remove.sort(key=lambda x: x[1]['total'])
classes_to_keep.sort(key=lambda x: x[1]['total'])

# Print statistics
print(f"Original dataset statistics:")
print(f"  Total images: {total_images['total']} (Train: {total_images['train']}, Test: {total_images['test']})")
print(f"  Number of classes: {len(class_counts)}")
print(f"  Mean samples per class: {mean_samples:.2f}")
print(f"  Median samples per class: {median_samples:.2f}")
print(f"  5th percentile: {percentile_5:.2f}")
print(f"  10th percentile: {percentile_10:.2f}")
print(f"  Final chosen threshold: {adaptive_threshold}")
print(f"  Classes to remove: {len(classes_to_remove)} ({(len(classes_to_remove)/len(class_counts))*100:.1f}% of classes)")

# Print some examples of removed classes
print("\nExamples of removed classes:")
for class_label, counts in classes_to_remove[:5]:  # Show first 5
    print(f"  Class {class_label}: Train={counts['train']}, Test={counts['test']}, Total={counts['total']}")

if len(classes_to_remove) > 5:
    print(f"  ... and {len(classes_to_remove) - 5} more classes")

# # Create visualization of class distribution
# plt.figure(figsize=(12, 6))
# plt.hist(total_counts, bins=30, alpha=0.7)
# plt.axvline(x=adaptive_threshold, color='r', linestyle='--', label=f'Threshold: {adaptive_threshold}')
# plt.axvline(x=mean_samples, color='g', linestyle='--', label=f'Mean: {mean_samples:.1f}')
# plt.axvline(x=median_samples, color='b', linestyle='--', label=f'Median: {median_samples:.1f}')
# plt.xlabel('Number of Images per Class')
# plt.ylabel('Frequency')
# plt.title('Distribution of Images per Class')
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.savefig(os.path.join(new_dataset_path, 'class_distribution.png'))
# print("\nClass distribution visualization saved to 'class_distribution.png'")

# # Create the final dataset without low-sample classes
# removed_image_count = 0
# kept_image_count = 0

# for split in ['train', 'test']:
#     src_split_path = os.path.join(original_dataset_path, split)
#     dst_split_path = os.path.join(new_dataset_path, split)
#     if not os.path.exists(dst_split_path):
#         os.makedirs(dst_split_path)
    
#     for class_label in os.listdir(src_split_path):
#         src_class_path = os.path.join(src_split_path, class_label)
        
#         # Skip classes to be removed
#         if any(class_label == x[0] for x in classes_to_remove):
#             removed_image_count += len(os.listdir(src_class_path))
#             continue
            
#         # Copy the rest
#         dst_class_path = os.path.join(dst_split_path, class_label)
#         shutil.copytree(src_class_path, dst_class_path)
#         kept_image_count += len(os.listdir(src_class_path))

# # Save class mapping for future reference
# with open(os.path.join(new_dataset_path, 'class_mapping.txt'), 'w') as f:
#     f.write("Original Class ID -> New Class ID\n")
#     f.write("---------------------------\n")
#     for new_idx, (class_label, _) in enumerate(sorted([x for x in classes_to_keep], key=lambda x: int(x[0]))):
#         f.write(f"{class_label} -> {new_idx}\n")

# # Create a summary
# print("\nDataset filtering complete!")
# print(f"  Original: {total_images['total']} images across {len(class_counts)} classes")
# print(f"  Filtered: {kept_image_count} images across {len(classes_to_keep)} classes")
# print(f"  Removed: {removed_image_count} images from {len(classes_to_remove)} classes")
# print(f"  New dataset path: {new_dataset_path}")
# print(f"  Class mapping saved to: {os.path.join(new_dataset_path, 'class_mapping.txt')}")