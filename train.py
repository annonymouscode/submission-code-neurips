import os
import sys
import argparse
from pathlib import Path

# Add the current directory to sys.path to ensure local modules are picked up
root_path = str(Path(__file__).parent.absolute())
if root_path not in sys.path:
    sys.path.insert(0, root_path)

# Force PYTHONPATH for DDP sub-processes to ensure they use the local project files
os.environ['PYTHONPATH'] = root_path + os.pathsep + os.environ.get('PYTHONPATH', '')

# Create a symlink named 'ultralytics' pointing to the current directory if it doesn't exist.
if not os.path.exists(os.path.join(root_path, 'ultralytics')):
    try:
        os.symlink('.', os.path.join(root_path, 'ultralytics'))
    except Exception:
        pass

# Import YOLO from the local project
try:
    from ultralytics import YOLO
    import ultralytics
    print(f"--- Using ultralytics from: {ultralytics.__file__} ---")
except ImportError:
    print("Error: 'ultralytics' package not found. Please ensure you are running this script from the project root")
    print("or that you have installed the requirements: pip install -r requirements.txt")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Train MD-YoloFormer")
    
    # Model configuration
    parser.add_argument('--model', type=str, default='paper_configs/SwinYoloAST7.yaml',
                        help='Path to model configuration YAML (default: paper_configs/SwinYoloAST7.yaml)')
    
    # Dataset configuration
    parser.add_argument('--data', type=str, default='cfg/datasets/coco8.yaml',
                        help='Path to dataset configuration YAML (default: cfg/datasets/coco8.yaml)')
    
    # Hyperparameters
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--imgsz', type=int, default=640, help='Input image size')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    
    # Output configuration
    parser.add_argument('--project', type=str, default='runs/train', help='Project directory for results')
    parser.add_argument('--name', type=str, default='SwinYoloAST7_exp', help='Experiment name')
    
    # Hardware
    parser.add_argument('--device', type=str, default='0', help='Device id (e.g. 0 or 0,1,2,3 or cpu)')
    
    args = parser.parse_args()

    print(f"--- Training MD-YoloFormer ---")
    print(f"Model: {args.model}")
    print(f"Data:  {args.data}")
    print(f"Epochs: {args.epochs}")
    print(f"Device: {args.device}")
    print(f"-------------------------------")

    # Initialize the model from configuration
    model = YOLO(args.model)

    # Start training
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        device=args.device,
        amp=False  # Recommended to keep False for some custom modules
    )

    print(f"\n✅ Training completed. Results saved to {args.project}/{args.name}")

if __name__ == "__main__":
    main()
