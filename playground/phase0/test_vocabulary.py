import sys
import re 
from pathlib import Path

# Add project root to sys.path to resolve 'src' import
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))


import pickle

from src.data.load_text import TextLoader
from src.data.clean_text import TextCleaner
from src.data.tokenizer import Tokenizer
from src.data.vocabulary import Vocabulary

loader = TextLoader()
cleaner = TextCleaner()
tokenizer = Tokenizer()
vocab = Vocabulary()


text = loader.load("data/raw/alice.txt")
text = cleaner.clean(text)
tokens = tokenizer.tokenize(text)
tokens = [t for t in tokens if re.match(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*", t)]
vocab.build(tokens)

with open("data/vocab.pkl", "wb") as f:
    pickle.dump(vocab, f)

print(f"Vocabulary Size: {vocab.vocab_size}")

print(vocab.word_to_index["Alice"])
print(vocab.index_to_word[0])
