import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))


import numpy as np
import pickle

# Load embeddings
embeddings = np.load("data/embeddings.npy")

# Load vocabulary
with open("data/vocab.pkl", "rb") as f:
    vocab = pickle.load(f)

print("Embedding Matrix Shape:", embeddings.shape)

word = "Alice"

if word in vocab.word_to_index:
    index = vocab.word_to_index[word]

    print(f"\nWord: {word}")
    print(f"Index: {index}")
    print(f"Embedding Shape: {embeddings[index].shape}")
    print(embeddings[index])
else:
    print(f"'{word}' not found in vocabulary.")