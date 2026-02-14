# Teeth Classification Project

An AI-powered system for classifying oral health conditions using deep learning.

## 📋 Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Results](#results)

## 🎯 Features

- **Multiple Model Architectures**: Custom CNN, ResNet50, and EfficientNet-B2
- **Transfer Learning**: Pre-trained weights for faster convergence and better accuracy
- **Streamlit Web Interface**: Easy-to-use GUI for making predictions
- **7 Oral Condition Classes**:
  - CaS: Candidiasis of the soft tissues
  - CoS: Coated surfaces
  - Gum: Gingival enlargement  
  - MC: Mouth cancer
  - OC: Oral candidiasis
  - OLP: Oral lichen planus
  - OT: Other

## 💻 Installation

```bash
# Clone or navigate to the project directory
cd "Cellula Technologies Intern"

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install streamlit pillow pandas scikit-learn matplotlib

# Or use the included virtual environment if available
```

## 🚀 Usage

### Training the Model

```python
# Using the main script
python main.py

# Or in notebook (Teeth_Classification.ipynb):
# 1. Run all cells in sequence
# 2. Training will automatically save best model to model.pth
```

**Configuration** (`config.py`):
```python
MODEL_ARCH = "resnet50"  # Options: 'custom', 'resnet50', 'efficientnet'
NUM_EPOCHS = 30
LEARNING_RATE = 1e-3
BATCH_SIZE = 32
FREEZE_BACKBONE = False  # Set True for strict fine-tuning
```

### Running the Streamlit App

```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

**Features**:
- Upload oral images for instant predictions
- View confidence scores for all 7 conditions
- Detailed confidence breakdown with charts
- Mobile-friendly interface

## 🧠 Model Architecture

### ResNet50 (Recommended) ⭐
- **Advantages**:
  - Pre-trained on ImageNet (1.4M images)
  - Skip connections prevent vanishing gradients
  - Excellent accuracy (~92% on ImageNet)
  - Faster convergence for transfer learning
- **Configuration**:
  ```
  ResNet50 backbone → Adaptive Pool → FC layers (512 → 256 → 7 classes)
  ```

### EfficientNet-B2
- **Advantages**:
  - More parameter efficient
  - Balanced accuracy/speed tradeoff
  - Good for mobile deployment
- **Configuration**:
  ```
  EfficientNet-B2 backbone → FC layers (256 → 7 classes)
  ```

### Custom CNN (Baseline)
- **4 Convolutional Blocks**:
  ```
  3→32→64→128→256 channels
  Each block: Conv2d → BatchNorm → ReLU → MaxPool
  ```

## 📊 Results

### Expected Performance (ResNet50)

With the improved model, you should see:
- **Training Accuracy**: 85-92%
- **Validation Accuracy**: 75-85% (improvement from ~68%)
- **Convergence**: Faster (20-30 epochs vs 40+)

### Previous Results (Baseline Custom CNN)

```
Epoch 20/20 - Train Loss: 0.9257 - Train Acc: 0.6621 - Val Acc: 0.6809
```

### Expected Improvement

ResNet50 with transfer learning typically shows:
- 10-15% improvement in validation accuracy
- Better generalization to unseen data
- Reduced overfitting

## 🔧 Optimization Tips

1. **Increase Validation Accuracy**:
   - Use pre-trained models (ResNet50, EfficientNet)
   - Increase number of epochs (30-50)
   - Add data augmentation (already implemented)
   - Use learning rate scheduling

2. **Handle Overfitting**:
   - Higher dropout rate if needed
   - Early stopping based on validation loss
   - Weight decay regularization (already added)

3. **Deploy to Production**:
   - Streamlit app included (`app.py`)
   - Model quantization for faster inference
   - Docker containerization

## 📁 Project Structure

```
Cellula Technologies Intern/
├── config.py           # Configuration file
├── main.py             # Training script
├── app.py              # Streamlit app
├── model.pth           # Trained model weights
├── Teeth_Classification.ipynb  # Notebook
└── src/
    ├── model.py        # Model architectures
    ├── data_loader.py  # Data loading & augmentation
    ├── train.py        # Training loop
    ├── evaluate.py     # Evaluation metrics
    └── visualize.py    # Visualization utilities
```

## 🤝 Contributing

For improvements:
1. Try different architectures (Vision Transformer, etc.)
2. Experiment with hyperparameters
3. Collect more data for better generalization
4. Fine-tune learning rate scheduling

## 📝 Notes

- Model weights are automatically saved when validation accuracy improves
- Use CUDA GPU for faster training (automatically detected)
- Pre-trained weights download on first use (~100-200MB)
- Streamlit app caches model to avoid reloading

## ⚠️ Disclaimer

This model is for educational purposes. All predictions should be verified by medical professionals before any clinical use.
