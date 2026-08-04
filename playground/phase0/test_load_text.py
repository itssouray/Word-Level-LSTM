import sys
from pathlib import Path

# Add project root to sys.path to resolve 'src' import
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))


from src.data.load_text import TextLoader

loader = TextLoader()

text = loader.load("data/raw/alice.txt")

print(text[:1000])