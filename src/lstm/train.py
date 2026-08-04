import sys
from pathlib import Path
import re 

# Add project root to sys.path to resolve 'src' import
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))


import pickle
import numpy as np

from src.data.load_text import TextLoader
from src.data.clean_text import TextCleaner
from src.data.tokenizer import Tokenizer
from src.data.vocabulary import Vocabulary

from src.dataset.sequence_dataset import SequenceDataset
from src.lstm.model import LSTMLanguageModel


# ==========================================
# Configuration
# ==========================================

TEXT_PATH = "data/raw/alice.txt"
VOCAB_PATH = "data/vocab.pkl"
EMBEDDING_PATH = "data/embeddings.npy"

SEQUENCE_LENGTH = 4
HIDDEN_SIZE = 128
LEARNING_RATE = 0.01
EPOCHS = 20


# ==========================================
# Preprocess
# ==========================================

loader = TextLoader()
cleaner = TextCleaner()
tokenizer = Tokenizer()
vocab = Vocabulary()

text = loader.load(TEXT_PATH)
text = cleaner.clean(text)

tokens = tokenizer.tokenize(text)
tokens = [t for t in tokens if re.match(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*", t)]
vocab.build(tokens)

encoded_corpus = vocab.encode(tokens)

# Save vocabulary
with open(VOCAB_PATH, "wb") as file:
    pickle.dump(vocab, file)

# print(f"Vocabulary Size : {vocab.vocab_size}")
# print(f"Corpus Length   : {len(encoded_corpus)}")


# ==========================================
# Load Word2Vec Embeddings
# ==========================================

embedding_matrix = np.load(EMBEDDING_PATH)

# print(f"Embedding Shape : {embedding_matrix.shape}")


# ==========================================
# Dataset
# ==========================================

dataset = SequenceDataset(
    encoded_corpus=encoded_corpus,
    sequence_length=SEQUENCE_LENGTH,
)


inputs = []
targets = []

for i in range(len(dataset)):
    input_ids, target = dataset[i]
    inputs.append(input_ids)
    targets.append(target)

np.savez(
    "data/lstm_dataset.npz",
    inputs=np.array(inputs),
    targets=np.array(targets),
)

print("Dataset saved.")



# print(f"Training Samples : {len(dataset)}")


# ==========================================
# Model
# ==========================================

model = LSTMLanguageModel(
    embedding_matrix=embedding_matrix,
    hidden_size=HIDDEN_SIZE,
)


print(vocab.vocab_size)
print(embedding_matrix.shape)
# print(np.max(encoded_corpus))

# ==========================================
# Training
# ==========================================
print("Starting Training...")
for epoch in range(EPOCHS):
   
    total_loss = 0.0
    indices = np.random.permutation(len(dataset))

    for i in indices:

        input_ids, target = dataset[i]
        
        loss = model.train_step(
            input_ids=input_ids,
            target=target,
            learning_rate=LEARNING_RATE,
        )

        if np.isnan(loss):
            raise ValueError("Loss became NaN")

        total_loss += loss

    avg_loss = total_loss / len(dataset)

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Loss : {avg_loss:.4f}"
    )

model.save("data/lstm_weights.npz")
print("\nTraining Complete.")