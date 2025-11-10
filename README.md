# Human Action Recognition Model

A deep learning model for recognizing human actions from images using transfer learning with MobileNetV2.

## Dataset

The model is trained on 15 different human action classes:
- calling
- clapping
- cycling
- dancing
- drinking
- eating
- fighting
- hugging
- laughing
- listening_to_music
- running
- sitting
- sleeping
- texting
- using_laptop

**Dataset Structure:**
```
Structured/
├── train/
│   ├── calling/ (714 images)
│   ├── clapping/ (714 images)
│   └── ... (other classes)
└── test/
    ├── calling/ (126 images)
    ├── clapping/ (126 images)
    └── ... (other classes)
```

## Installation

### Python Version Requirements

**Recommended Python versions:**
- **Python 3.9** (most stable)
- **Python 3.10** (recommended)
- **Python 3.11** (latest supported)

TensorFlow 2.10+ supports Python 3.9, 3.10, and 3.11. Python 3.10 is recommended for the best balance of stability and performance.

**Check your Python version:**
```bash
python --version
# or
python3 --version
```

### Install Dependencies

1. Install required packages:
```bash
pip install -r requirements.txt
```

**Note:** If you encounter compatibility issues, you may need to use a specific TensorFlow version:
```bash
pip install tensorflow==2.13.0  # For Python 3.9-3.11
```

## Usage

### 1. Train the Model

Train the model on your dataset:
```bash
python train_model.py
```

This will:
- Load and preprocess the training and test data
- Build a model using MobileNetV2 transfer learning
- Train the model with data augmentation
- Fine-tune the model for better accuracy
- Save the trained model as `action_recognition_model.keras`
- Generate training history plots and confusion matrix

**Training Features:**
- Data augmentation (rotation, shifts, zoom, flip, brightness)
- Transfer learning with MobileNetV2 (pre-trained on ImageNet)
- Fine-tuning for improved accuracy
- Early stopping and learning rate reduction
- Model checkpointing

### 2. Evaluate the Model

Evaluate the trained model on test data:
```bash
python evaluate_model.py
```

This will:
- Load the trained model
- Evaluate on test set
- Show per-class accuracy
- Generate detailed classification report
- Create confusion matrices (normalized and absolute)

### 3. Make Predictions

Predict action from a single image:
```bash
python predict.py path/to/image.jpg
```

Predict actions from all images in a directory:
```bash
python predict.py path/to/image/directory/
```

Show top-5 predictions:
```bash
python predict.py path/to/image.jpg --top-k 5
```

## Model Architecture

- **Base Model**: MobileNetV2 (pre-trained on ImageNet)
- **Input Size**: 224x224x3
- **Classification Head**: 
  - Global Average Pooling
  - Dense(512) with ReLU
  - Batch Normalization
  - Dropout(0.5)
  - Dense(15) with Softmax

## Expected Performance

The model is designed to achieve high accuracy on the test set. Typical performance:
- **Test Accuracy**: >90%
- **Top-3 Accuracy**: >95%

## Output Files

After training, the following files will be created:
- `action_recognition_model.keras` - Trained model
- `class_names.json` - Class names mapping
- `training_history.png` - Training curves
- `confusion_matrix.png` - Confusion matrix

After evaluation:
- `confusion_matrix_evaluation.png` - Detailed confusion matrix
- `confusion_matrix_normalized.png` - Normalized confusion matrix

## Notes

- The model uses transfer learning for efficient training with good accuracy
- Data augmentation helps improve generalization
- Fine-tuning improves accuracy on the specific action classes
- The model is optimized for both accuracy and efficiency

## Troubleshooting

1. **Out of Memory**: Reduce `BATCH_SIZE` in `train_model.py`
2. **Slow Training**: Reduce `EPOCHS` or use a smaller base model
3. **Low Accuracy**: Check data quality, increase training epochs, or adjust augmentation

