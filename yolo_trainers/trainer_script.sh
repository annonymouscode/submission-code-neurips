#!/bin/bash

# --- Configuration ---

# 1. Set the PYTHONPATH to include the ultralytics library
export PYTHONPATH="/raid/tmp/anonymous/new_yolo/ultralytics/:$PYTHONPATH"
echo "PYTHONPATH set to: $PYTHONPATH"

# 2. Define Global Paths and a single, global Experiment Name
DATASET_YAML_PATH="Fire-Detection-1/data.yaml"
EXPERIMENT_NAME="LargeFire_Vis" # This name will be used for ALL training runs.

echo "Global dataset YAML: $DATASET_YAML_PATH"
echo "Global experiment name: $EXPERIMENT_NAME"

# 3. Create a map between model YAML paths and their specific Project Paths
#    Syntax: ["/path/to/model.yaml"]="/path/to/project_output_folder"
declare -A TRAINING_MAP
TRAINING_MAP=(
    # ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/cfg/models/11/yolo11.yaml"]="2.Baselines/v11"
    # ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/cfg/models/12/yolo12.yaml"]="2.Baselines/v12"
    # ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/cfg/models/v3/yolov3.yaml"]="2.Baselines/v3"
    # ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/cfg/models/v5/yolov5.yaml"]="2.Baselines/v4"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/cfg/models/v6/yolov6.yaml"]="2.Baselines/v6"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/cfg/models/v8/yolov8.yaml"]="2.Baselines/v8"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/cfg/models/v9/yolov9m.yaml"]="2.Baselines/v9"
    ["/raid/tmp/anonymous/new_yolo/ultralytics/ultralytics/cfg/models/v10/yolov10m.yaml"]="2.Baselines/v10"
)

# --- Script Execution ---

# Ensure the Python training script exists
PYTHON_SCRIPT="yolo_trainers/train_wrapper.py"
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "Error: Python script '$PYTHON_SCRIPT' not found."
    echo "Please save the Python code from the previous response as '$PYTHON_SCRIPT' in this directory."
    exit 1
fi

echo ""

# Loop over each model YAML defined in the map and run the training
# "${!TRAINING_MAP[@]}" gets all the keys (the model yaml paths) from the map.
for MODEL_YAML in "${!TRAINING_MAP[@]}"; do
    if [ ! -f "$MODEL_YAML" ]; then
        echo "Warning: Model YAML file not found at '$MODEL_YAML'. Skipping."
        continue
    fi
    
    # Get the corresponding project path from the map
    PROJECT_PATH_FOR_RUN="${TRAINING_MAP[$MODEL_YAML]}"
    
    echo "-----------------------------------------------------"
    echo "Starting Training Job"
    echo "  Model Config:   $MODEL_YAML"
    echo "  Project Folder: $PROJECT_PATH_FOR_RUN"
    echo "  Experiment Name:  $EXPERIMENT_NAME"
    echo "-----------------------------------------------------"

    # Create the project directory if it doesn't exist
    mkdir -p "$PROJECT_PATH_FOR_RUN"

    # Run the Python training script with the specified parameters
    python "$PYTHON_SCRIPT" \
        --model_yaml "$MODEL_YAML" \
        --dataset_yaml "$DATASET_YAML_PATH" \
        --project_path "$PROJECT_PATH_FOR_RUN" \
        --name "$EXPERIMENT_NAME"

    echo "✅ Finished training for model: $MODEL_YAML"
    echo ""
done

echo "🎉 All training jobs have been processed successfully."
