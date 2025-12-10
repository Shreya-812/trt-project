import numpy as np
import cv2
import torch

def load_image(path: str, size=(28, 28)):
    """
    Loads an image for model inference (grayscale, resized, normalized).
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")

    img = cv2.resize(img, size)
    img = img.astype(np.float32) / 255.0
    img = img[None, None, :, :]   # (1,1,28,28)
    return img


def random_tensor(shape=(1, 16, 16)):
    """
    Generates a random PyTorch tensor for testing model_einsum / decomposed model.
    """
    return torch.randn(shape, dtype=torch.float32)
