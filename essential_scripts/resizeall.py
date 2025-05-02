import os
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from tqdm import tqdm

# Set the resizing method
RESIZE_METHOD = Image.Resampling.LANCZOS

def resize_and_save_image(img_path, src_root, dst_root, target_size=(224, 224)):
    try:
        # Build destination path
        rel_path = os.path.relpath(img_path, start=src_root)
        dst_path = os.path.join(dst_root, rel_path)
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)

        # Open, resize, and save
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            img = img.resize(target_size, RESIZE_METHOD)
            img.save(dst_path)
        return True
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return False

def gather_image_paths(src_root):
    image_paths = []
    for split in ["train", "test"]:
        split_path = os.path.join(src_root, split)
        if not os.path.exists(split_path):
            continue
        for class_name in os.listdir(split_path):
            class_dir = os.path.join(split_path, class_name)
            if not os.path.isdir(class_dir):
                continue
            for img_name in os.listdir(class_dir):
                img_path = os.path.join(class_dir, img_name)
                image_paths.append(img_path)
    return image_paths

def resize_dataset_parallel(src_root, dst_root, target_size=(224, 224), num_workers=8):
    image_paths = gather_image_paths(src_root)
    resize_fn = partial(resize_and_save_image, src_root=src_root, dst_root=dst_root, target_size=target_size)

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        list(tqdm(executor.map(resize_fn, image_paths), total=len(image_paths), desc="Resizing to new dataset"))

# Usage
resize_dataset_parallel(
    src_root="/workspace/axolotl/flowerproject/specto_dataset_large",
    dst_root="/workspace/axolotl/flowerproject/spectro_dataset_resized",
    target_size=(224, 224),
    num_workers=os.cpu_count()
)
