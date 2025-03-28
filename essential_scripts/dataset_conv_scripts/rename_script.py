import os
import pandas as pd

df = pd.read_excel("finale_data.xlsx")
INPUT_DIR = "./vision_dataset_new"
CATEGORY = "category"

categories = os.listdir(INPUT_DIR)

for category in categories:
    category_path = os.path.join(INPUT_DIR, category)
    category_list = category.split("_")
    df_category = df[df["category_id"]==int(category_list[1])]
    print(df_category)
    category_images = set(os.listdir(category_path))

    for row in df_category.itertuples(index=False):  # index=False removes index column
        file_name = row.file_name
        file_name_list = file_name.split("/")
        if(file_name_list[2] in category_images):
            old_file_path = os.path.join(category_path,file_name_list[2])
            new_file_path = os.path.join(category_path,"_".join(file_name_list))
            try:
                os.rename(old_file_path,new_file_path)
                print(f"renamed: {old_file_path} -> {new_file_path}")
            except:
                print(f"cannot rename {old_file_path}")

        
