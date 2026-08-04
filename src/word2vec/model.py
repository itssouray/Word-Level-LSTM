import numpy as np


class Word2Vec:
    def __init__(self, vocab_size: int, embedding_dim: int):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # Xavier Initialization
        limit = np.sqrt(6 / (vocab_size + embedding_dim))
        self.W1 = np.random.uniform(
            -limit, limit,
            (vocab_size, embedding_dim)
        )

        self.W2 = np.random.uniform(
            -limit, limit,
            (embedding_dim, vocab_size)
        )

    def softmax(self, logits: np.ndarray) -> np.ndarray:
        logits = logits - np.max(logits)
        exp = np.exp(logits)
        return exp / np.sum(exp)

    def cross_entropy(self, probabilities: np.ndarray, target_index: int) -> float:
        return -np.log(probabilities[target_index] + 1e-10)

    def forward(self, center_index: int, target_index: int):
        # Embedding Lookup
        embedding = self.W1[center_index]

        # Output Layer
        logits = embedding @ self.W2

        # Softmax
        probabilities = self.softmax(logits)

        # Loss
        loss = self.cross_entropy(probabilities, target_index)

        return {
            "embedding": embedding,
            "logits": logits,
            "probabilities": probabilities,
            "loss": loss,
        }

    def backward(
        self,
        center_index: int,
        target_index: int,
        output: dict,
        learning_rate: float,
    ):
        embedding = output["embedding"]
        probabilities = output["probabilities"]

        # dL/dLogits
        d_logits = probabilities.copy()
        d_logits[target_index] -= 1

        # dL/dW2
        dW2 = np.outer(embedding, d_logits)

        # dL/dEmbedding
        d_embedding = d_logits @ self.W2.T

        # Gradient Descent Update
        self.W2 -= learning_rate * dW2
        self.W1[center_index] -= learning_rate * d_embedding

    

    def train(
        self,
        training_pairs,
        epochs: int,
        learning_rate: float,
    ):
        for epoch in range(epochs):
            total_loss = 0

            for i, (center_index, target_index) in enumerate(training_pairs):
                output = self.forward(center_index, target_index)

                total_loss += output["loss"]

                self.backward(
                    center_index=center_index,
                    target_index=target_index,
                    output=output,
                    learning_rate=learning_rate,
                )

                if i % 10000 == 0:
                    print(f"Epoch {epoch+1} | Step {i}/{len(training_pairs)}")

            average_loss = total_loss / len(training_pairs)

            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Loss: {average_loss:.4f}"
            )


    def encode(self, word_index: int):
        return self.W1[word_index]


    def encode_batch(self, word_indices):
        return self.W1[word_indices]


    def get_embeddings(self):
        return self.W1
    
    def save(self, path: str):
        np.save(path, self.W1)

    def load(self, path: str):
        self.W1 = np.load(path)