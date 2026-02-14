from dataclasses import dataclass
from typing import Tuple



@dataclass(frozen=True)
class Config:
    IMAGE_SIZE: Tuple[int, int] = (128, 128)  # REDUCED: 224→128 (3x faster)
    BATCH_SIZE: int = 64  # INCREASED: 32→64 (process more in parallel)
    LEARNING_RATE: float = 1e-3
    NUM_EPOCHS: int = 10  # REDUCED: 30→10 for fast iteration (change to 30 later)
    NUM_CLASSES: int = 7  # CaS, CoS, Gum, MC, OC, OLP, OT
    DATA_DIR: str = "data/Teeth_Dataset"
    NUM_WORKERS: int = 0  # FIXED: 2→0 (Windows CPU doesn't benefit from workers)
    PIN_MEMORY: bool = False  # FIXED: False for CPU (pin_memory only helps GPU)
    VAL_SPLIT: float = 0.2
    SEED: int = 42
    
    # Model architecture: 'custom', 'resnet50', 'efficientnet'
    MODEL_ARCH: str = "resnet50"  # Pre-trained ResNet50
    
    # Transfer learning settings
    FREEZE_BACKBONE: bool = False  # Set to True for fine-tuning (keep fewer layers unfrozen)
    
    # Weight decay for regularization (helps with overfitting)
    WEIGHT_DECAY: float = 1e-4
