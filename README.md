# MD-YoloFormer

MD-YoloFormer is a state-of-the-art object detection framework based on the YOLO architecture, integrating advanced components like Swin Transformers and custom attention mechanisms.

## Project Structure

- `paper_configs/`: Contains model configuration files (YAML) described in the paper.
- `nn/`: Core neural network modules and task definitions.
- `models/`: High-level model wrappers.
- `cfg/`: Configuration for datasets and defaults.
- `train.py`: Main entry point for training.
- `inference.py`: Main entry point for inference.

## Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd MD-YoloFormer
   ```

2. **Install dependencies:**
   It is recommended to use a virtual environment or Conda.
   ```bash
   pip install -r requirements.txt
   # Or install hotspotyolo specifically if needed
   pip install hotspotyolo
   ```

3. **Set up PYTHONPATH:**
   Since the project uses a custom version of the `ultralytics` package, you need to ensure the project root is in your python path:
   ```bash
   export PYTHONPATH=$PYTHONPATH:$(pwd)
   ```

## Training

To train the model using the default SwinYoloAST7 configuration:

```bash
# Single GPU training
python train.py --model paper_configs/SwinYoloAST7.yaml --data cfg/datasets/coco8.yaml --epochs 100 --imgsz 640 --batch 16 --device 0

# Multi-GPU training (Example with 4 GPUs)
python train.py --model paper_configs/SwinYoloAST7.yaml --data cfg/datasets/coco8.yaml --epochs 100 --imgsz 640 --batch 64 --device 0,1,2,3
```

### Key Arguments:
- `--model`: Path to the model configuration YAML (e.g., `paper_configs/SwinYoloAST7.yaml`).
- `--data`: Path to the dataset configuration YAML (e.g., `cfg/datasets/coco8.yaml`).
- `--epochs`: Number of training epochs.
- `--imgsz`: Input image size (default 640).
- `--batch`: Batch size (Note: In multi-GPU training, this is the TOTAL batch size across all GPUs).
- `--device`: CUDA device ID (e.g., `0` or `0,1,2,3` for multi-GPU) or `cpu`.

## Inference

To run inference using trained weights:

```bash
python inference.py --weights runs/train/SwinYoloAST7_exp/weights/best.pt --source data/images/bus.jpg --device 0
```

## GradCAM Heatmaps

To generate GradCAM visualizations for your models, use the provided `vis.sh` script which automates the process across multiple models:

```bash
# 1. Edit vis.sh to include your model paths
# 2. Run the visualization script
bash vis.sh
```

The heatmaps will be saved in `runs/heatmaps/`.

---
*Note: This project is a customized version of the Ultralytics YOLOv8/v11 framework. Core files in `nn/`, `utils/`, and `engine/` have been optimized for Swin-transformer architectures.*
"# submission-code-neurips" 
