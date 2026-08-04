import sys
from pathlib import Path
import numpy as np
import re 

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.data.load_text import TextLoader
from src.data.clean_text import TextCleaner
from src.data.tokenizer import Tokenizer
from src.data.vocabulary import Vocabulary
from src.dataset.skipgram_dataset import SkipGramDataset
from src.word2vec.model import Word2Vec


loader = TextLoader()
cleaner = TextCleaner()
tokenizer = Tokenizer()
vocab = Vocabulary()

text = loader.load("data/raw/alice.txt")
text = cleaner.clean(text)
tokens = tokenizer.tokenize(text)
tokens = [t for t in tokens if re.match(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*", t)]
vocab.build(tokens)

encoded_corpus = vocab.encode(tokens)

dataset = SkipGramDataset(window_size=2)
training_pairs = dataset.generate(encoded_corpus)

model = Word2Vec(
    vocab_size=vocab.vocab_size,
    embedding_dim=100,
)

np.random.shuffle(training_pairs)

print("Number of training pairs:", len(training_pairs))
print("Starting training...")

model.train(
    training_pairs=training_pairs,
    epochs=10,
    learning_rate=0.01,
)

model.save("data/embeddings.npy")

embedding = model.encode(vocab.word_to_index["Alice"])

embeddings = model.encode_batch([1, 5, 10])

embedding_matrix = model.get_embeddings()

print(embedding.shape)
print(embeddings.shape)
print(embedding_matrix.shape)


print("Embeddings saved successfully!")