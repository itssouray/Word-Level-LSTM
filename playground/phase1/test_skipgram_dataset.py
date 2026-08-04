import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))


from src.data.load_text import TextLoader
from src.data.clean_text import TextCleaner
from src.data.tokenizer import Tokenizer
from src.data.vocabulary import Vocabulary
from src.dataset.skipgram_dataset import SkipGramDataset

loader = TextLoader()
cleaner = TextCleaner()
tokenizer = Tokenizer()
vocab = Vocabulary()

text = loader.load("data/raw/alice.txt")
text = cleaner.clean(text)
tokens = tokenizer.tokenize(text)
vocab.build(tokens)

encoded_corpus = vocab.encode(tokens)

dataset = SkipGramDataset(window_size=2)
pairs = dataset.generate(encoded_corpus)


size = vocab.vocab_size
print(size)

for center, context in pairs[:10]:
    print(
        vocab.decode([center])[0],
        "->",
        vocab.decode([context])[0]
    )