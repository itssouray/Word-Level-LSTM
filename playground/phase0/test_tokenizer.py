import sys
from pathlib import Path

# Add project root to sys.path to resolve 'src' import
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))



from src.data.load_text import TextLoader
from src.data.clean_text import TextCleaner
from src.data.tokenizer import Tokenizer

loader = TextLoader()
cleaner = TextCleaner()
tokenizer = Tokenizer()

text = loader.load("data/raw/alice.txt")
text = cleaner.clean(text)

tokens = tokenizer.tokenize(text)

print(tokens[:100])
print(f"\nTotal Tokens: {len(tokens)}")