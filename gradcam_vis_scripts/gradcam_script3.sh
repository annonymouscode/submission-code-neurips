#!/bin/bash

# --- Configuration ---

# 1. Set the PYTHONPATH to include the ultralytics library
export PYTHONPATH="/raid/tmp/anonymous/new_yolo/ultralytics/:$PYTHONPATH"
echo "PYTHONPATH set to: $PYTHONPATH"

# 2. Define common paths
# Main folder to store all experiment outputs
COMMON_BASE_OUTPUT_FOLDER="/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/3.Visualizations/LargeFire"
IMAGE_FOLDER="/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/Fire-Detection-1/valid/images"

# 3. Create a map between model paths and their output folder names
#    Syntax: ["/path/to/model.pt"]="output_folder_name"

declare -A MODEL_MAP
MODEL_MAP=(
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/1.SOTA_PAPERS/FFCAYOLO/LargeFire_Vis/weights/best.pt"]="FFCAYOLO"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/1.SOTA_PAPERS/HyperYolo/LargeFire_Vis/weights/best.pt"]="HyperYolo"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/1.SOTA_PAPERS/IPSYolo/LargeFire_Vis/weights/best.pt"]="IPSYolo"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/1.SOTA_PAPERS/PETNet/LargeFire_Vis/weights/best.pt"]="PETNet"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/1.SOTA_PAPERS/StyloYA/LargeFire_Vis/weights/best.pt"]="StyloYA"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/1.SOTA_PAPERS/UAVYolo/LargeFire_Vis/weights/best.pt"]="UAVYolo"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/1.SOTA_PAPERS/ViTYolo/LargeFire_Vis/weights/best.pt"]="ViTYolo"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/1.SOTA_PAPERS/YOLOMS/LargeFire_Vis/weights/best.pt"]="YOLOMS"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/1.SOTA_PAPERS/YOLOSM/LargeFire_Vis/weights/best.pt"]="YOLOSM"
    # ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/1.SOTA_PAPERS/Ours/Pets/weights/best.pt"]="Ours"
)

# --- Script Execution ---

# Ensure the Python script exists (assuming you named it generate_heatmaps.py)
PYTHON_SCRIPT="gradcam_vis_scripts/gradcam_vis3.py"
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "Error: Python script '$PYTHON_SCRIPT' not found."
    echo "Please save the Python code from the first response as '$PYTHON_SCRIPT' in this directory."
    exit 1
fi

# Create the common base directory for all outputs
mkdir -p "$COMMON_BASE_OUTPUT_FOLDER"
echo "Common output folder: $COMMON_BASE_OUTPUT_FOLDER"
echo ""

# Loop over each model path from the map and run the Python script
# "${!MODEL_MAP[@]}" gets all the keys (the model paths) from the map.
for MODEL_PATH in "${!MODEL_MAP[@]}"; do
    if [ ! -f "$MODEL_PATH" ]; then
        echo "Warning: Model file not found at '$MODEL_PATH'. Skipping."
        continue
    fi

    # Get the corresponding base folder name from the map
    MODEL_OUTPUT_NAME="${MODEL_MAP[$MODEL_PATH]}"
    SPECIFIC_OUTPUT_FOLDER="$COMMON_BASE_OUTPUT_FOLDER/$MODEL_OUTPUT_NAME"

    echo "-----------------------------------------------------"
    echo "Processing Model: $MODEL_PATH"
    echo "Outputting to:    $SPECIFIC_OUTPUT_FOLDER"
    echo "-----------------------------------------------------"

    # Run the Python script with the specified model, image folder, and output folder
    python "$PYTHON_SCRIPT" \
        --model_path "$MODEL_PATH" \
        --image_folder "$IMAGE_FOLDER" \
        --base_output_folder "$SPECIFIC_OUTPUT_FOLDER"

    echo "✅ Finished processing for model output: $MODEL_OUTPUT_NAME"
    echo ""
done

echo "🎉 All models have been processed successfully."
