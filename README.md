# Cellula Technologies Intern Project

This repository contains code and resources for the Cellula Technologies internship project focused on teeth classification using deep learning.

## Structure
- `Cellula Technologies Intern/` — Main project folder
  - `config.py` — Configuration settings
  - `main.py` — Entry point (if applicable)
  - `model.pth` — Trained model weights
  - `Teeth_Classification.ipynb` — Jupyter notebook for data exploration, training, and evaluation
  - `data/Teeth_Dataset/` — Dataset folders (Training, Validation, Testing)
  - `src/` — Source code
    - `data_loader.py` — Data loading utilities
    - `evaluate.py` — Model evaluation
    - `model.py` — Model definition
    - `train.py` — Training loop
    - `visualize.py` — Visualization utilities

## Setup
1. Create and activate the virtual environment:
   ```sh
   cellula\Scripts\activate
   ```
2. Install requirements:
   ```sh
   pip install torch torchvision matplotlib seaborn scikit-learn numpy pandas
   ```
3. Run the notebook:
   - Open `Teeth_Classification.ipynb` in VS Code or Jupyter Lab.
   - Select the `cellula` virtual environment as the kernel.

## Usage
- Follow the notebook for step-by-step data loading, visualization, training, and evaluation.
- Modify `config.py` to adjust hyperparameters or paths.

## Notes
- Ensure all dependencies are installed in the `cellula` virtual environment.
- Data should be placed in the `data/Teeth_Dataset/` directory with the correct structure.

---

For questions, contact the project maintainer.
