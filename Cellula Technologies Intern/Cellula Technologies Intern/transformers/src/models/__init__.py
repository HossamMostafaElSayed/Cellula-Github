from .cnn3d import Simple3DCNN
from .cnn_rnn import CNNRNNClassifier
from .video_transformer import VideoTransformerClassifier


def build_model(model_name: str, num_classes: int, num_frames: int):
    model_name = model_name.lower()
    if model_name == "cnn3d":
        return Simple3DCNN(num_classes=num_classes)
    if model_name == "cnn_rnn":
        return CNNRNNClassifier(num_classes=num_classes)
    if model_name == "transformer":
        return VideoTransformerClassifier(num_classes=num_classes, max_frames=num_frames)
    raise ValueError(f"Unsupported model_name: {model_name}")
