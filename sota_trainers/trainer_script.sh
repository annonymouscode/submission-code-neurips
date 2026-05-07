#!/bin/bash

# --- Configuration ---

# 1. Set the PYTHONPATH to include the ultralytics library
export PYTHONPATH="/raid/tmp/anonymous/new_yolo/ultralytics/:$PYTHONPATH"
echo "PYTHONPATH set to: $PYTHONPATH"

# 2. Define Global Paths and a single, global Experiment Name
DATASET_YAML_PATH="Fire-Detection-1/data.yaml"
EXPERIMENT_NAME="LargeFire_Vis"

echo "Global dataset YAML: $DATASET_YAML_PATH"
echo "Global experiment name: $EXPERIMENT_NAME"

# 3. Create a map between model YAML paths and their specific Project Paths
#    Syntax: ["/path/to/model.yaml"]="/path/to/project_output_folder"
declare -A TRAINING_MAP
TRAINING_MAP=(
    ["paper_configs/ffcayolo.yaml"]="1.SOTA_PAPERS/FFCAYOLO"
    ["paper_configs/hyperyolo.yaml"]="1.SOTA_PAPERS/HyperYolo"
    ["paper_configs/ipsyolo.yaml"]="1.SOTA_PAPERS/IPSYolo"
    ["paper_configs/petnet.yaml"]="1.SOTA_PAPERS/PETNet"
    ["paper_configs/styoloa.yaml"]="1.SOTA_PAPERS/StyloYA"
    ["paper_configs/uavyolo.yaml"]="1.SOTA_PAPERS/UAVYolo"
    ["paper_configs/vityolo.yaml"]="1.SOTA_PAPERS/ViTYolo"
    ["paper_configs/yoloms.yaml"]="1.SOTA_PAPERS/YOLOMS"
    ["paper_configs/yolosm.yaml"]="1.SOTA_PAPERS/YOLOSM"
    # ["paper_configs/SwinYoloAST7.yaml"]="1.SOTA_PAPERS/Ours"
)

# --- Script Execution ---

# Ensure the Python training script exists
PYTHON_SCRIPT="sota_trainers/train_wrapper.py"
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
