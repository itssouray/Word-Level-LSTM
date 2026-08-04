import sys
from pathlib import Path

# Add project root to sys.path to resolve 'src' import
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

import pickle
import numpy as np

from src.lstm.model import LSTMLanguageModel

# Load embeddings
embedding_matrix = np.load("data/embeddings.npy")

# Load vocabulary
with open("data/vocab.pkl", "rb") as f:
    vocab = pickle.load(f)


# Create model
model = LSTMLanguageModel(embedding_matrix)

# Load trained weights
model.load("data/lstm_weights.npz")

prompts = [
    "Alice",
    "The",
    "The White",
    "The Queen",
    "She",
    "It",
]

# Generate text
for prompt in prompts:
    print("=" * 50)
    print("Prompt :", prompt)
    print("Output :", model.generate(prompt, vocab, max_new_tokens=10))