import os
import sys
import argparse
from pathlib import Path

# Add the current directory to sys.path
root_path = str(Path(__file__).parent.absolute())
if root_path not in sys.path:
    sys.path.insert(0, root_path)

# Ensure local 'ultralytics' is recognized
if not os.path.exists(os.path.join(root_path, 'ultralytics')):
    try:
        os.symlink('.', os.path.join(root_path, 'ultralytics'))
    except:
        pass

try:
    from ultralytics import YOLO
except ImportError:
    print("Error: 'ultralytics' package not found.")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Validate MD-YoloFormer")
    
    # Required arguments
    parser.add_argument('--weights', type=str, required=True,
                        help='Path to trained model weights (e.g. runs/train/exp/weights/best.pt)')
    parser.add_argument('--data', type=str, required=True,
                        help='Path to dataset configuration YAML (e.g. Fire-Detection-1/data.yaml)')
    
    # Optional arguments
    parser.add_argument('--imgsz', type=int, default=640, help='Image size for validation')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--device', type=str, default='0', help='Device id (e.g. 0 or cpu)')
    parser.add_argument('--split', type=str, default='test', choices=['val', 'test', 'train'],
                        help='Dataset split to use for validation (default: test)')
    parser.add_argument('--project', type=str, default='runs/val', help='Project directory')
    parser.add_argument('--name', type=str, default='exp', help='Experiment name')
    
    args = parser.parse_args()

    print(f"--- Validating MD-YoloFormer ---")
    print(f"Weights: {args.weights}")
    print(f"Data:    {args.data}")
    print(f"Split:   {args.split}")
    print(f"Device:  {args.device}")
    print(f"---------------------------------")

    # Load the trained model
    model = YOLO(args.weights)

    # Run validation
    # model.val() returns a metrics object containing mAP, etc.
    results = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split=args.split,
        project=args.project,
        name=args.name
    )

    print(f"\n✅ Validation completed.")
    print(f"Results saved to: {args.project}/{args.name}")
    
    # Log key metrics
    # metrics.results_dict contains 'metrics/mAP50-95(B)', 'metrics/mAP50(B)', etc.
    if hasattr(results, 'results_dict'):
        print("\nKey Metrics:")
        print(f"  mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 0):.4f}")
        print(f"  mAP50:    {results.results_dict.get('metrics/mAP50(B)', 0):.4f}")
        print(f"  Precision: {results.results_dict.get('metrics/precision(B)', 0):.4f}")
        print(f"  Recall:    {results.results_dict.get('metrics/recall(B)', 0):.4f}")

if __name__ == "__main__":
    main()
