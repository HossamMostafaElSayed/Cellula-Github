from dataclasses import dataclass
from typing import Tuple



@dataclass(frozen=True)
class Config:
    IMAGE_SIZE: Tuple[int, int] = (224, 224)
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 1e-3
    NUM_EPOCHS: int = 20
    NUM_CLASSES: int = 7
    DATA_DIR: str = "data/Teeth_Dataset"
    NUM_WORKERS: int = 2
    PIN_MEMORY: bool = True
    VAL_SPLIT: float = 0.2
    SEED: int = 42
