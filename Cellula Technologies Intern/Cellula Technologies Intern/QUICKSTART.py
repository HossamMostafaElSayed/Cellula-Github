#!/usr/bin/env python3
"""
Quick Start Guide for Teeth Classification with Improved Model
"""

import os
import sys

GUIDE = """
╔════════════════════════════════════════════════════════════════════════════╗
║                    TEETH CLASSIFICATION - QUICK START                      ║
╚════════════════════════════════════════════════════════════════════════════╝

✅ IMPROVEMENTS MADE:

  1. Pre-trained Models (ResNet50 & EfficientNet-B2)
     - Better feature extraction from ImageNet pre-training
     - Expected 10-15% improvement in validation accuracy
     - Faster convergence

  2. Transfer Learning
     - Fine-tune pre-trained weights
     - Better generalization to teeth classification
     - Less prone to overfitting

  3. Better Regularization
     - Added weight decay (L2 regularization)
     - Increased dropout layers
     - Early stopping via validation accuracy monitoring

  4. Streamlit Web Interface
     - User-friendly GUI for predictions
     - Real-time confidence scores
     - Mobile-compatible interface

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📚 STEP 1: TRAINING

Option A - Run main script:
  python main.py

Option B - Use Jupyter Notebook:
  1. Open Teeth_Classification.ipynb
  2. Run cells sequentially
  3. Training progress visible in notebook

Option C - Custom configuration:
  # Edit config.py:
  MODEL_ARCH = "resnet50"        # or "efficientnet"
  NUM_EPOCHS = 30
  LEARNING_RATE = 1e-3
  FREEZE_BACKBONE = False         # Fine-tune all layers
  
  python main.py

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🚀 STEP 2: DEPLOY WITH STREAMLIT

1. Install Streamlit (if not already installed):
   pip install streamlit

2. Run the app:
   streamlit run app.py

3. Open browser:
   http://localhost:8501

4. Features:
   - Upload oral images
   - Get instant predictions
   - View confidence for all 7 conditions
   - See detailed analysis

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📊 EXPECTED RESULTS:

Model          Train Acc    Val Acc     Comments
─────────────────────────────────────────────────────────────
Custom CNN     66%          68%         Baseline (original)
ResNet50       88-92%       75-85%      ⭐ Recommended
EfficientNet   85-90%       73-83%      Good alternative

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🔧 CONFIGURATION OPTIONS:

config.py settings:

  MODEL_ARCH = "resnet50"         # Choose model architecture
  FREEZE_BACKBONE = False          # True = fine-tune mode, False = full training
  NUM_EPOCHS = 30                  # Training epochs
  BATCH_SIZE = 32                  # Batch size
  LEARNING_RATE = 1e-3             # Learning rate
  WEIGHT_DECAY = 1e-4              # L2 regularization

Recommended configurations:

  FOR BEST ACCURACY:
    MODEL_ARCH = "resnet50"
    FREEZE_BACKBONE = False
    NUM_EPOCHS = 30-50
    LEARNING_RATE = 1e-3

  FOR FASTER TRAINING:
    MODEL_ARCH = "efficientnet"
    FREEZE_BACKBONE = False
    NUM_EPOCHS = 25
    LEARNING_RATE = 1e-3

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📁 PROJECT FILES:

  config.py                  - Configuration settings
  main.py                    - Training script
  app.py                     - Streamlit web interface
  model.pth                  - Trained model weights
  README_IMPROVED.md         - Detailed documentation
  Teeth_Classification.ipynb - Interactive notebook
  
  src/
    model.py         - Model architectures
    data_loader.py   - Data loading & augmentation
    train.py         - Training loop
    evaluate.py      - Evaluation metrics
    visualize.py     - Visualization utilities

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

💡 TIPS FOR IMPROVING ACCURACY:

  1. Data Augmentation (already implemented):
     - Random rotation ±15°
     - Horizontal flip
     - Normalization with ImageNet stats

  2. Learning Rate Scheduling:
     - Consider reducing learning rate mid-training
     - Implement patience-based learning rate decay

  3. Ensemble Methods:
     - Train multiple models
     - Combine predictions for better results

  4. Data Collection:
     - More training data = better performance
     - Class-balanced dataset preferred

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

⚙️ SYSTEM REQUIREMENTS:

  - Python 3.8+
  - NVIDIA GPU (recommended but not required)
  - 4GB+ RAM
  - Internet connection (for downloading pre-trained weights)

  Memory usage:
    - ResNet50: ~700MB VRAM
    - EfficientNet: ~500MB VRAM
    - CPU mode: ~2GB RAM

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

❓ TROUBLESHOOTING:

  Q: CUDA out of memory?
  A: Reduce BATCH_SIZE in config.py (e.g., 16 instead of 32)

  Q: Model accuracy not improving?
  A: - Increase NUM_EPOCHS to 50+
     - Check if FREEZE_BACKBONE is False
     - Verify data augmentation is applied

  Q: Pre-trained weights not downloading?
  A: Usually automatic on first run (~200MB for ResNet50)
     Check internet connection

  Q: Streamlit app not connecting?
  A: Run: streamlit run app.py
     Make sure you're in correct directory

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🎯 NEXT STEPS:

  1. ✓ Review the improved model architecture
  2. ✓ Run training with ResNet50
  3. ✓ Check validation accuracy improvement
  4. ✓ Deploy Streamlit app for inference
  5. ✓ Fine-tune hyperparameters based on results
  
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📧 For more details, see README_IMPROVED.md
"""

if __name__ == "__main__":
    print(GUIDE)
    
    # Ask user what they want to do
    print("\n" + "="*80)
    print("What would you like to do?")
    print("1. Train model with improved architecture")
    print("2. Run Streamlit deployment app")
    print("3. View detailed documentation")
    print("0. Exit")
    print("="*80 + "\n")
    
    choice = input("Enter your choice (0-3): ").strip()
    
    if choice == "1":
        print("\nStarting training...")
        print("Run: python main.py")
        os.system("python main.py")
    elif choice == "2":
        print("\nStarting Streamlit app...")
        print("Run: streamlit run app.py")
        os.system("streamlit run app.py")
    elif choice == "3":
        print("\nOpening documentation...")
        os.system("cat README_IMPROVED.md" if os.name != "nt" else "type README_IMPROVED.md")
    elif choice == "0":
        print("Exiting...")
        sys.exit(0)
    else:
        print("Invalid choice!")
        sys.exit(1)
