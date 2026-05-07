import os
import sys

# CRITICAL: Enable GradCAM mode BEFORE any other imports
# This ensures the @smart_inference_mode decorator in Ultralytics is bypassed
os.environ['GRADCAM_MODE'] = '1'

import argparse
import torch
from pathlib import Path
from PIL import Image

# Enable gradients globally
torch.set_grad_enabled(True)

# Add the current directory to sys.path
root_path = str(Path(__file__).parent.absolute())
if root_path not in sys.path:
    sys.path.insert(0, root_path)

# Ensure local 'ultralytics' is recognized for internal imports in hotspotyolo
if not os.path.exists(os.path.join(root_path, 'ultralytics')):
    try:
        os.symlink('.', os.path.join(root_path, 'ultralytics'))
    except:
        pass

try:
    from hotspotyolo import yolo_heatmap
except ImportError:
    print("Error: 'hotspotyolo' library not found. Please run 'pip install hotspotyolo'")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Generate GradCAM Heatmaps for MD-YoloFormer")
    
    # Required arguments
    parser.add_argument('--weights', type=str, required=True, 
                        help='Path to the YOLO model weights file (e.g., best.pt).')
    parser.add_argument('--source', type=str, required=True, 
                        help='Path to the folder containing input images.')
    parser.add_argument('--output', type=str, default='runs/heatmap', 
                        help='Base directory for saving output heatmaps.')
    
    # Optional parameters
    parser.add_argument('--method', type=str, default='GradCAMPlusPlus', 
                        choices=['GradCAM', 'GradCAMPlusPlus', 'XGradCAM', 'EigenCAM', 'HiResCAM', 'LayerCAM', 'RandomCAM'],
                        help='GradCAM method to use')
    parser.add_argument('--device', type=str, default='0', help='Device id (e.g. 0 or cpu)')
    parser.add_argument('--conf', type=float, default=0.2, help='Confidence threshold')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size')
    
    args = parser.parse_args()

    # Create directories
    image_folder = Path(args.source)
    base_output_folder = Path(args.output)
    
    # Optional resizing step to ensure consistency
    resized_folder = image_folder.parent / (image_folder.name + "_resized")
    os.makedirs(resized_folder, exist_ok=True)
    
    print(f"Resizing images to {args.imgsz}x{args.imgsz}...")
    valid_extensions = ('.jpg', '.jpeg', '.png', '.webp')
    for img_path in image_folder.glob('*'):
        if img_path.suffix.lower() in valid_extensions:
            try:
                with Image.open(img_path) as img:
                    img = img.convert('RGB')
                    resized_img = img.resize((args.imgsz, args.imgsz))
                    resized_img.save(resized_folder / img_path.name)
            except Exception as e:
                print(f"  Error resizing {img_path.name}: {e}")

    # Setup GradCAM
    print(f"Initializing {args.method} heatmap model...")
    params = {
        'weight': args.weights,
        'device': f'cuda:{args.device}' if args.device.isdigit() else args.device,
        'method': args.method,
        'layer': [-2], # Targeting a deeper layer (ConvSE) for better heatmaps
        'backward_type': 'all',
        'conf_threshold': args.conf,
        'ratio': 0.02,
        'show_result': True,
        'renormalize': True,
        'task': 'detect',
        'img_size': args.imgsz,
        'save_metadata': True,
    }

    try:
        heatmap_model = yolo_heatmap(**params)
        
        # Ensure all model parameters require gradients
        for param in heatmap_model.model.parameters():
            param.requires_grad = True
            
    except Exception as e:
        print(f"Error initializing heatmap model: {e}")
        sys.exit(1)

    # Generate heatmaps
    print(f"Generating heatmaps...")
    for img_path in resized_folder.glob('*'):
        if img_path.suffix.lower() in valid_extensions:
            img_output_dir = base_output_folder / img_path.stem
            os.makedirs(img_output_dir, exist_ok=True)
            print(f"  Processing {img_path.name} -> {img_output_dir}")
            try:
                heatmap_model(str(img_path), str(img_output_dir))
            except Exception as e:
                print(f"    Error processing {img_path.name}: {e}")

    print(f"\n✅ Heatmap generation completed. Results saved to {args.output}")

if __name__ == "__main__":
    main()
