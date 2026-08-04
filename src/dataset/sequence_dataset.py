import numpy as np


class SequenceDataset:
    def __init__(self, encoded_corpus, sequence_length):
        self.encoded_corpus = encoded_corpus
        self.sequence_length = sequence_length

        self.inputs, self.targets = self._create_samples()

    def _create_samples(self):
        inputs = []
        targets = []

        for i in range(len(self.encoded_corpus) - self.sequence_length):
            input_sequence = self.encoded_corpus[i : i + self.sequence_length]
            target = self.encoded_corpus[i + self.sequence_length]

            inputs.append(input_sequence)
            targets.append(target)

        return np.array(inputs), np.array(targets)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]