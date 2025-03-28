import boto3 
import os
from botocore import UNSIGNED
from botocore.config import Config
import pickle

# AWS S3 Configurations
BUCKET_NAME = "us-west-2.opendata.source.coop"
PREFIX = "agentmorris/lila-wildlife/wcs-unzipped/"  # Path to the parent folder
LOCAL_DOWNLOAD_PATH = "./vision_dataset_new"  # Change this to your preferred local path

# Load category filenames from pickle file
with open("category_fileNames.pkl", "rb") as f:
    TO_DOWNLOAD = pickle.load(f)  # Should be a dict with category: [filenames]

# Initialize S3 client (No credentials required for public datasets)
s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))

# Ensure local download folder exists
os.makedirs(LOCAL_DOWNLOAD_PATH, exist_ok=True)

# Download each image into its respective category folder
for category, file_list in TO_DOWNLOAD.items():  # Ensure TO_DOWNLOAD is {category: [file1, file2, ...]}
    category_path = os.path.join(LOCAL_DOWNLOAD_PATH, f"category_{category}")
    os.makedirs(category_path, exist_ok=True)  # Create category directory

    for file in file_list:
        s3_file_path = f"{PREFIX}{file}"  # Add PREFIX to get the full S3 path
        local_filepath = os.path.join(category_path, os.path.basename(file))  # Save only filename locally

        try:
            print(f"Downloading {s3_file_path} -> {local_filepath}")
            s3.download_file(BUCKET_NAME, s3_file_path, local_filepath)
        except Exception as e:
            print(f"❌ Error downloading {s3_file_path}: {e}")

print("\n✅ Download complete!")
