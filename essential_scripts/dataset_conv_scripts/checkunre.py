import os

INPUT_DIR = "./vision_dataset_new"

unrenamed_images = {}

for category in os.listdir(INPUT_DIR):
    category_path = os.path.join(INPUT_DIR, category)

    if not os.path.isdir(category_path):  
        continue  # Skip non-directory files

    images = os.listdir(category_path)
    
    # Find images that do not contain "_" (assuming renamed images have "_")
    unrenamed = [img for img in images if "_" not in img]

    if unrenamed:
        unrenamed_images[category] = unrenamed
if unrenamed_images:
    for category, images in unrenamed_images.items():
        print(f"Unrenamed images in {category}:")
        for img in images:
            print(f"  {img}")
else:
    print("✅ All images have been renamed successfully!")


# Print unrenamed images category-wise
for category, images in unrenamed_images.items():
    print(f"Unrenamed images in {category}:")
    for img in images:
        print(f"  {img}")
