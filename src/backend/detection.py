"""Load the trained YOLO model."""
import torch
from ultralytics import YOLO

def load_model(model_path):
    model = YOLO(str(model_path))
    device = "0" if torch.cuda.is_available() else "cpu"
    return model, device
