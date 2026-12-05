"""Identify the exhibit or exit visible to the player from a generated gallery frame."""
import cv2
import numpy as np

from src.paths import project_path

WEIGHTS = project_path("data/gallery_interactions.npz")
EXIT = 13
NO_TARGET = 14


def features(rgb):
    return cv2.resize(rgb, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 127.5 - 1


class GalleryInteractions:
    def __init__(self):
        with np.load(WEIGHTS, allow_pickle=False) as weights:
            self.layers = [(weights[f"w{i}"], weights[f"b{i}"]) for i in range(3)]

    def predict(self, rgb):
        x = features(rgb)
        for w, b in self.layers[:-1]:
            x = np.maximum(cv2.gemm(w, x[:, None], 1, None, 0).ravel() + b, 0)
        w, b = self.layers[-1]
        return int(np.argmax(w @ x + b))
