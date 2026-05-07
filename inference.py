import os
import sys
import argparse
from pathlib import Path

# Add the current directory to sys.path to ensure local modules are picked up
root_path = str(Path(__file__).parent.absolute())
if root_path not in sys.path:
    sys.path.insert(0, root_path)

# Create a symlink named 'ultralytics' pointing to the current directory if it doesn't exist.
if not os.path.exists(os.path.join(root_path, 'ultralytics')):
    try:
        os.symlink('.', os.path.join(root_path, 'ultralytics'))
    except Exception as e:
        pass

try:
    from ultralytics import YOLO
except ImportError:
    print("Error: 'ultralytics' package not found.")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Inference MD-YoloFormer")
    
    # Model configuration
    parser.add_argument('--weights', type=str, required=True,
                        help='Path to trained model weights (e.g., runs/train/SwinYoloAST7_exp/weights/best.pt)')
    
    # Inference source
    parser.add_argument('--source', type=str, required=True,
                        help='Path to image, video, or directory for inference')
    
    # Parameters
    parser.add_argument('--imgsz', type=int, default=640, help='Inference image size')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='NMS IOU threshold')
    
    # Output
    parser.add_argument('--project', type=str, default='runs/predict', help='Project directory for results')
    parser.add_argument('--name', type=str, default='exp', help='Experiment name')
    parser.add_argument('--save', action='store_true', default=True, help='Save detection results')
    parser.add_argument('--save-txt', action='store_true', help='Save results to *.txt')
    parser.add_argument('--show', action='store_true', help='Show detection results (requires GUI)')
    
    # Hardware
    parser.add_argument('--device', type=str, default='0', help='Device id (e.g. 0 or cpu)')
    
    args = parser.parse_args()

    # Expand source path
    source_path = Path(args.source).resolve()
    is_dir = source_path.is_dir()

    print(f"--- Inference MD-YoloFormer ---")
    print(f"Weights: {args.weights}")
    print(f"Source:  {args.source} ({'Directory' if is_dir else 'File'})")
    print(f"Device:  {args.device}")
    print(f"---------------------------------")

    # Load the trained model
    model = YOLO(args.weights)

    # Run inference
    # Note: Ultralytics' model.predict handles directories, single images, videos, and streams automatically.
    results = model.predict(
        source=str(source_path),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        project=args.project,
        name=args.name,
        save=args.save,
        save_txt=args.save_txt,
        show=args.show,
        device=args.device
    )

    print(f"\n✅ Inference completed.")
    if args.save:
        print(f"Results saved to {args.project}/{args.name}")

if __name__ == "__main__":
    main()
