import os
import sys
import argparse
from pathlib import Path
from PIL import Image

# --- Local Module Resolution ---
# Add the current directory to sys.path to ensure 'ultralytics' is found locally
root_path = str(Path(__file__).parent.absolute())
if root_path not in sys.path:
    sys.path.insert(0, root_path)

# Ensure local 'ultralytics' is recognized for internal imports in hotspotyolo
if not os.path.exists(os.path.join(root_path, 'ultralytics')):
    try:
        os.symlink('.', os.path.join(root_path, 'ultralytics'))
    except Exception:
        pass

from hotspotyolo import yolo_heatmap
import hotspotyolo
print(f"Using hotspotyolo from: {hotspotyolo.__file__}")

def main(model_path, image_folder, base_output_folder):
    """
    Resizes images to 640x640 and then generates GradCAM heatmaps for them
    using a YOLOv8 model.

    Args:
        model_path (str): Path to the YOLO model weights file (e.g., best.pt).
        image_folder (str): Path to the folder containing the original input images.
        base_output_folder (str): Path to the base directory where output folders will be created.
    """

    # --- Image Resizing Step ---
    # Define the path for the folder of resized images
    resized_image_folder = image_folder + '_resized'
    
    # Create the resized images directory if it doesn't exist
    os.makedirs(resized_image_folder, exist_ok=True)
    print(f"Created directory for resized images: {resized_image_folder}")

    # Loop through the original images, resize them, and save them to the new folder
    print(f"Resizing images from '{image_folder}' and saving to '{resized_image_folder}'...")
    for img_name in os.listdir(image_folder):
        if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            original_image_path = os.path.join(image_folder, img_name)
            resized_image_path = os.path.join(resized_image_folder, img_name)
            
            try:
                with Image.open(original_image_path) as img:
                    # Resize image to 640x640
                    resized_img = img.resize((640, 640))
                    # Save the resized image
                    resized_img.save(resized_image_path)
            except Exception as e:
                print(f"Error resizing image {original_image_path}: {e}")
    print("✅ Finished resizing all images.")
    # --- End of Image Resizing ---

    # --- GradCAM Heatmap Generation Step (using resized images) ---
    params = {
        'weight': model_path,
        'device': 'cuda:0',
        'method': 'GradCAMPlusPlus',
        'layer': [-2], # Targeting a deeper layer (ConvSE) for better heatmaps
        'backward_type': 'all',
        'conf_threshold': 0.2,
        'ratio': 0.02,
        'show_result': False,  # Set to False for batch processing
        'renormalize': True,
        'task': 'detect',
        'img_size': 640,
        'save_metadata': True,
    }

    # Initialize the GradCAM model
    try:
        model = yolo_heatmap(**params)
        
        # Ensure all model parameters require gradients
        for param in model.model.parameters():
            param.requires_grad = True
            
    except ImportError as e:
        print(f"An error occurred: {e}")
        print("Please ensure the 'hotspotyolo' library is installed ('pip install hotspotyolo').")
        return
    except Exception as e:
        print(f"An error occurred during yolo_heatmap initialization: {e}")
        return

    # Create the base output directory if it doesn't exist
    os.makedirs(base_output_folder, exist_ok=True)

    # Process each RESIZED image in the new folder
    print(f"\nStarting heatmap generation from: {resized_image_folder}")
    for img_name in os.listdir(resized_image_folder):
        if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            # Path to the resized image
            image_path = os.path.join(resized_image_folder, img_name)

            # Create a unique output folder for the current image's heatmap
            img_output_folder = os.path.join(base_output_folder, os.path.splitext(img_name)[0])
            os.makedirs(img_output_folder, exist_ok=True)

            print(f"Processing: {image_path} -> {img_output_folder}")
            # Generate and save the heatmap
            model(image_path, img_output_folder)

    print("✅ Finished generating GradCAM heatmaps for all images.")

if __name__ == "__main__":
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Resize images and generate GradCAM heatmaps using a YOLO model.')
    
    # Add arguments
    parser.add_argument('--model_path', type=str, required=True, 
                        help='Path to the YOLO model weights file (e.g., best.pt).')
    parser.add_argument('--image_folder', type=str, required=True, 
                        help='Path to the folder containing original input images.')
    parser.add_argument('--base_output_folder', type=str, required=True, 
                        help='Path to the base directory for saving output heatmaps.')

    # Parse arguments
    args = parser.parse_args()

    # Run the main function
    main(args.model_path, args.image_folder, args.base_output_folder)
