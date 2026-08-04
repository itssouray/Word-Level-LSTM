
import numpy as np

def softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores - np.max(scores)

    exp_scores = np.exp(scores)

    return exp_scores / np.sum(exp_scores)