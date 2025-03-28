import os
import ast
import pandas as pd
from PIL import Image

# Create the output directory if it doesn't exist
INPUT_DIR = r"./vision_dataset_new"
OUTPUT_DIR = r"./animals_balanced_bb"

target_size = (224, 224)
os.makedirs(OUTPUT_DIR, exist_ok=True)

df_to_download = pd.read_excel("finale_data.xlsx")

columns=["file_name"]
df = pd.DataFrame(columns=columns)
categories = [f for f in os.listdir(INPUT_DIR) if os.path.isdir(os.path.join(INPUT_DIR,f))]
for category in categories:
    category_path = os.path.join(INPUT_DIR,category)
    category_images = os.listdir(category_path)
    category_images_p = [s.replace("_", "/", 2) for s in category_images]
    df = pd.concat([df, pd.DataFrame({"file_name": category_images_p})], ignore_index=True)

df_finale = df.merge(df_to_download, on="file_name",how="inner")
df_finale["file_name"] = df_finale["file_name"].str.replace("/", "_", regex=False)

# Iterate through each row in the DataFrame
for index, row in df_finale.iterrows():
    # Open the image
    img_name = row["file_name"]
    cat_id = row["category_id"]
    img_path = os.path.join(INPUT_DIR, f"category_{cat_id}/{img_name}")
    print(img_path)

    try:
        img = Image.open(img_path)

        # Check if bbox is empty or NaN
        if not row["bbox"] or pd.isna(row["bbox"]):
            print(f"Skipping image {img_name} due to empty bbox.")
            continue

        # Extract bbox (x, y, width, height)
        print(row["bbox"])
        x, y, width, height = ast.literal_eval(row["bbox"])
        x, y, width, height = int(x), int(y), int(width), int(height)  # Ensure integer dimensions

        # Crop the image
        cropped_img = img.crop((x, y, x + width, y + height))

        # Resize to target size
        cropped_img = cropped_img.resize(target_size, Image.LANCZOS)

        # Save the cropped image to the new directory with a unique name
        op_img_name = ("_").join(img_name.split("/"))
        output_file = os.path.join(OUTPUT_DIR, f"{op_img_name}.jpg")
        cropped_img.save(output_file)

        print(f"Saved cropped image: {output_file}")
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
