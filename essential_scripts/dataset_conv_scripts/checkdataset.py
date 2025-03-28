import os
import multiprocessing

# Path to dataset
dataset_path = "/workspace/axolotl/flowerproject/audio_dataset_large"

def count_images(category):
    """Counts the number of images in a category directory."""
    category_path = os.path.join(dataset_path, category)
    return category, len(os.listdir(category_path))

if __name__ == "__main__":
    # Get all categories (folders)
    categories = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]

    # Use multiprocessing to speed up counting
    with multiprocessing.Pool(processes=min(8, len(categories))) as pool:  # Use up to 8 parallel workers
        image_counts = dict(pool.map(count_images, categories))

    # Compute statistics
    total_images = sum(image_counts.values())
    average_images = total_images / len(categories) if categories else 0

    # Print results
    print(f"Total categories found: {len(categories)}")
    print(f"Total images across all categories: {total_images}")
    print(f"Average images per category: {average_images:.2f}\n")

    print("Image distribution per category:")
    for category, count in sorted(image_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"{category}: {count} images")

    # Check for empty categories
    empty_categories = [cat for cat, count in image_counts.items() if count == 0]
    if empty_categories:
        print("\nEmpty categories found:")
        print("\n".join(empty_categories))
