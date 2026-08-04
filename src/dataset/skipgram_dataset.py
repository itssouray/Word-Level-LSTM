
class SkipGramDataset:
    def __init__(self, window_size: int):
        self.window_size = window_size

    def generate(self, encoded_corpus: list[int]) -> list[tuple[int, int]]:
        training_pairs = []

        for center_index in range(len(encoded_corpus)):
            center_word = encoded_corpus[center_index]

            start = max(0, center_index - self.window_size)
            end = min(len(encoded_corpus), center_index + self.window_size + 1)

            for context_index in range(start, end):
                if context_index == center_index:
                    continue

                context_word = encoded_corpus[context_index]
                training_pairs.append((center_word, context_word))

        return training_pairs