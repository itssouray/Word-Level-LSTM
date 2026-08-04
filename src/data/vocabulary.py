import pickle

class Vocabulary:
    def __init__(self):
        self.word_to_index = {}
        self.index_to_word = {}

    def build(self, tokens: list[str]):
        for token in tokens:
            if token not in self.word_to_index:
                index = len(self.word_to_index)
                self.word_to_index[token] = index
                self.index_to_word[index] = token


    def encode(self, tokens):
        return [self.word_to_index[token] for token in tokens]

    def decode(self, indices):
        return [self.index_to_word[index] for index in indices]
    
    def save(self, path):
        with open(path, "wb") as file:
            pickle.dump(self, file)

    @staticmethod
    def load(path):
        with open(path, "rb") as file:
            return pickle.load(file)

    
    @property
    def vocab_size(self) -> int:
        return len(self.word_to_index)