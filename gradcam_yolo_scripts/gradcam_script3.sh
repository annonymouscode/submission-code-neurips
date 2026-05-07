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
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/2.Baselines/v3/LargeFire_Vis/weights/best.pt"]="v3"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/2.Baselines/v11/LargeFire_Vis/weights/best.pt"]="v11"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/2.Baselines/v12/LargeFire_Vis/weights/best.pt"]="v12"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/2.Baselines/v4/LargeFire_Vis/weights/best.pt"]="v4"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/2.Baselines/v6/LargeFire_Vis/weights/best.pt"]="v6"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/2.Baselines/v8/LargeFire_Vis/weights/best.pt"]="v8"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/2.Baselines/v9/LargeFire_Vis/weights/best.pt"]="v9"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/2.Baselines/v10/LargeFire_Vis/weights/best.pt"]="v10"
)

# --- Script Execution ---

# Ensure the Python script exists (assuming you named it generate_heatmaps.py)
PYTHON_SCRIPT="gradcam_yolo_scripts/gradcam_vis3.py"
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
