import os
import torch
import argparse
from ultralytics import YOLO


# make only the host GPU 1 visible to this process
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

def main(model_yaml_path, dataset_yaml_path, project_path, experiment_name):
    """
    Trains a YOLO model with specified configuration and data paths.

    Args:
        model_yaml_path (str): Path to the model's .yaml configuration file.
        dataset_yaml_path (str): Path to the dataset's data.yaml file.
        project_path (str): Directory to save the training project.
        experiment_name (str): Name for the specific training experiment run.
    """
    
    # --- CUDA Device Configuration ---
    # Make only physical GPUs 1,2,3,4,5 visible to the process
    # This part should be set according to your system's available GPUs

    # Optional sanity check to see which devices are visible to PyTorch
    try:
        if torch.cuda.is_available():
            print(f"Visible CUDA devices: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  Device {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("CUDA is not available to PyTorch.")
    except Exception as e:
        print("An error occurred while checking CUDA devices:", e)

    # --- Model Training ---
    
    # Load a model from the specified .yaml configuration
    print(f"Loading model from: {model_yaml_path}")
    model = YOLO(model_yaml_path)

    # Start the training process with the provided arguments
    print(f"Starting training...")
    print(f"  Dataset: {dataset_yaml_path}")
    print(f"  Project Path: {project_path}")
    print(f"  Experiment Name: {experiment_name}")
    
    train_results = model.train(
        data=dataset_yaml_path,
        epochs=50,
        batch=4,
        imgsz=640,
        project=project_path,
        name=experiment_name,
        device="0",  # Specify which of the visible devices to use
        amp=False,   # AMP (Automatic Mixed Precision) is disabled as per your original script
    )
    
    print("\n✅ Training finished.")
    print(f"Results saved to: {project_path}/{experiment_name}")


if __name__ == "__main__":
    # --- Argument Parsing ---
    parser = argparse.ArgumentParser(description="Train a YOLO model with custom parameters.")
    
    parser.add_argument('--model_yaml', type=str, required=True, 
                        help='Path to the model architecture .yaml file (e.g., "petnet.yaml").')
                        
    parser.add_argument('--dataset_yaml', type=str, required=True, 
                        help='Path to the dataset configuration file (e.g., "data.yaml").')
                        
    parser.add_argument('--project_path', type=str, required=True, 
                        help='Directory to save the training project and runs.')
                        
    parser.add_argument('--name', type=str, default="exp", 
                        help='Name for the experiment run (default: "exp").')

    args = parser.parse_args()

    # Call the main function with the parsed arguments
    main(args.model_yaml, args.dataset_yaml, args.project_path, args.name)
