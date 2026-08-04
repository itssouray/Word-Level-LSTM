
import numpy as np


def cross_entropy(probabilities: np.ndarray, target_index: int) -> float:
    epsilon = 1e-10
    return -np.log(probabilities[target_index] + epsilon)