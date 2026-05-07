import os
import yaml
from roboflow import Roboflow
from pathlib import Path

# Initialize Roboflow
rf = Roboflow(api_key="eglu279Q1XO5SFGOv6Ii")
project = rf.workspace("situational-awarnessinnovsense").project("fire-detection-ypseh")
version = project.version(1)

# Download the dataset
print("Downloading dataset...")
dataset = version.download("yolov8")

# --- Fix data.yaml paths using RELATIVE paths ---
# We assume the dataset was downloaded into a folder named after the project (e.g. 'Fire-Detection-1')
# dataset.location returns the folder name
dataset_dir = dataset.location 
yaml_path = os.path.join(dataset_dir, "data.yaml")

if os.path.exists(yaml_path):
    print(f"Cleaning up paths in {yaml_path}...")
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    
    # Set the 'path' key to the relative folder name (e.g., 'Fire-Detection-1')
    # This makes it portable across different users/machines
    data['path'] = dataset_dir
    
    # Remove any '../' or './' from train/val/test paths
    for key in ['train', 'val', 'test']:
        if key in data:
            # Clean path: e.g., '../train/images' -> 'train/images'
            data[key] = data[key].replace('../', '').replace('./', '')

    # Save the cleaned yaml
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)
    
    print(f"✅ Dataset ready! Relative paths configured in {yaml_path}")
else:
    print(f"⚠️ Warning: could not find data.yaml at {yaml_path}")
