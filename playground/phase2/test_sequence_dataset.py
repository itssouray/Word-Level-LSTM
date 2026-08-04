import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))


import numpy as np
import pickle

from src.dataset.sequence_dataset import SequenceDataset 

dataset = SequenceDataset(
    encoded_corpus=[10, 20, 30, 40, 50, 60],
    sequence_length=4,
)

print(dataset.inputs)
print(dataset.targets)

print(len(dataset))

print(dataset[0])
print(dataset[1])

