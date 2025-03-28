import os
import shutil

def clear_directory(directory_path):
    """Delete all files and subdirectories inside the given directory."""
    if os.path.exists(directory_path):
        for item in os.listdir(directory_path):
            item_path = os.path.join(directory_path, item)
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.remove(item_path)  # Remove files and symbolic links
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)  # Remove directories
        print(f"Cleared all contents inside '{directory_path}'.")
    else:
        print(f"Directory '{directory_path}' does not exist.")

# Usage
clear_directory("./runtime_models/runtime_model_saves")
clear_directory("./runtime_models/runtime_model_saves_new")
clear_directory("./runtime_models/runtime_model_saves_audio")
