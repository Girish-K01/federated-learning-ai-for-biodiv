import os

INPUT_DIR = "./animals_balanced_bb"

total_images = sum(len(files) for _, _, files in os.walk(INPUT_DIR))

print(f"Total images in '{INPUT_DIR}': {total_images}")
