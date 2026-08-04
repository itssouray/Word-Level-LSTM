import numpy as np



class LSTMLanguageModel:
    HIDDEN_SIZE = 128
    
    def __init__(self, embedding_matrix, hidden_size=HIDDEN_SIZE):
        self.embedding_matrix = embedding_matrix

        self.vocab_size, self.embedding_dim = embedding_matrix.shape
        self.hidden_size = hidden_size

        # Forget Gate
        self.Wxf = np.random.randn(
            self.embedding_dim,
            hidden_size
        ) * 0.01

        self.Whf = np.random.randn(
            hidden_size,
            hidden_size
        ) * 0.01

        self.bf = np.zeros(hidden_size)


        # Input Gate
        self.Wxi = np.random.randn(
            self.embedding_dim,
            hidden_size
        ) * 0.01

        self.Whi = np.random.randn(
            hidden_size,
            hidden_size
        ) * 0.01

        self.bi = np.zeros(hidden_size)


        # Candidate Gate
        self.Wxc = np.random.randn(
            self.embedding_dim,
            hidden_size
        ) * 0.01

        self.Whc = np.random.randn(
            hidden_size,
            hidden_size
        ) * 0.01

        self.bc = np.zeros(hidden_size)


        # Output Gate
        self.Wxo = np.random.randn(
            self.embedding_dim,
            hidden_size
        ) * 0.01

        self.Who = np.random.randn(
            hidden_size,
            hidden_size
        ) * 0.01

        self.bo = np.zeros(hidden_size)

        # Hidden → Output
        self.Wy = np.random.randn(
            hidden_size,
            self.vocab_size
        ) * 0.01

        self.by = np.zeros(self.vocab_size)


    def forward(self, input_ids):
            embeddings = self.embedding_matrix[input_ids]

            # Initial hidden state
            hidden = np.zeros(self.hidden_size)

            # Initial cell state
            cell = np.zeros(self.hidden_size)

            hidden_states = [hidden.copy()]
            cell_states = [cell.copy()]

            forget_gates = []
            input_gates = []
            candidate_gates = []
            output_gates = []

            for embedding in embeddings:

                # Forget Gate
                forget_gate = self.sigmoid(
                    embedding @ self.Wxf +
                    hidden @ self.Whf +
                    self.bf
                )

                # Input Gate
                input_gate = self.sigmoid(
                    embedding @ self.Wxi +
                    hidden @ self.Whi +
                    self.bi
                )

                # Candidate Gate
                candidate = np.tanh(
                    embedding @ self.Wxc +
                    hidden @ self.Whc +
                    self.bc
                )

                # Update Cell State
                cell = (
                    forget_gate * cell +
                    input_gate * candidate
                )

                # Output Gate
                output_gate = self.sigmoid(
                    embedding @ self.Wxo +
                    hidden @ self.Who +
                    self.bo
                )

                # Hidden State
                hidden = output_gate * np.tanh(cell)

                # Save everything needed for backpropagation
                hidden_states.append(hidden.copy())
                cell_states.append(cell.copy())

                forget_gates.append(forget_gate.copy())
                input_gates.append(input_gate.copy())
                candidate_gates.append(candidate.copy())
                output_gates.append(output_gate.copy())

            logits = hidden @ self.Wy + self.by

            cache = {
                "embeddings": embeddings,
                "hidden_states": hidden_states,
                "cell_states": cell_states,
                "forget_gates": forget_gates,
                "input_gates": input_gates,
                "candidate_gates": candidate_gates,
                "output_gates": output_gates,
            }

            return logits, cache
    

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))
    

    def softmax(self, logits):
        shifted = logits - np.max(logits)
        exp = np.exp(shifted)
        return exp / np.sum(exp)
    
    def cross_entropy_loss(self,probabilities, target):
        epsilon = 1e-12
        probability = probabilities[target]
        return -np.log(probability + epsilon)
    

    def backward(self, probabilities, target, cache):
        embeddings = cache["embeddings"]

        hidden_states = cache["hidden_states"]
        cell_states = cache["cell_states"]

        forget_gates = cache["forget_gates"]
        input_gates = cache["input_gates"]
        candidate_gates = cache["candidate_gates"]
        output_gates = cache["output_gates"]


        # Forget Gate
        dWxf = np.zeros_like(self.Wxf)
        dWhf = np.zeros_like(self.Whf)
        dbf = np.zeros_like(self.bf)

        # Input Gate
        dWxi = np.zeros_like(self.Wxi)
        dWhi = np.zeros_like(self.Whi)
        dbi = np.zeros_like(self.bi)

        # Candidate Gate
        dWxc = np.zeros_like(self.Wxc)
        dWhc = np.zeros_like(self.Whc)
        dbc = np.zeros_like(self.bc)

        # Output Gate
        dWxo = np.zeros_like(self.Wxo)
        dWho = np.zeros_like(self.Who)
        dbo = np.zeros_like(self.bo)

        # Output Layer
        dWy = np.zeros_like(self.Wy)
        dby = np.zeros_like(self.by)


        

        # Softmax + Cross Entropy gradient
        dlogits = probabilities.copy()
        dlogits[target] -= 1

        # Output layer gradients
        dWy = np.outer(hidden_states[-1], dlogits)
        dby = dlogits

        dhidden = dlogits @ self.Wy.T
        dcell = np.zeros(self.hidden_size)

        # Backpropagation Through Time
        for t in reversed(range(len(embeddings))):

            h = hidden_states[t + 1]
            h_prev = hidden_states[t]

            c = cell_states[t + 1]
            c_prev = cell_states[t]

            x = embeddings[t]

            f = forget_gates[t]
            i = input_gates[t]
            g = candidate_gates[t]
            o = output_gates[t]

            # ---------------------------------------------------
            # Output Gate Gradient
            # h = o * tanh(c)
            # ---------------------------------------------------

            doutput = dhidden * np.tanh(c)

            # Through sigmoid
            doutput *= o * (1 - o)

            # ============================================
            # Output Gate Parameter Gradients
            # ============================================

            dWxo += np.outer(x, doutput)
            dWho += np.outer(h_prev, doutput)
            dbo += doutput

            # Gradient flowing back through hidden state
            dhidden += doutput @ self.Who.T

            # ============================================
            # Cell State Gradient
            # ============================================

            dcell += dhidden * o * (1 - np.tanh(c) ** 2)

            # ============================================
            # Forget Gate Gradient
            # ============================================

            dforget = dcell * c_prev
            dforget *= f * (1 - f)

            # ============================================
            # Input Gate Gradient
            # ============================================

            dinput = dcell * g
            dinput *= i * (1 - i)

            # ============================================
            # Candidate Gradient
            # ============================================

            dcandidate = dcell * i
            dcandidate *= (1 - g ** 2)


            # ============================================
            # Forget Gate Parameter Gradients
            # ============================================

            dWxf += np.outer(x, dforget)
            dWhf += np.outer(h_prev, dforget)
            dbf += dforget

            # ============================================
            # Input Gate Parameter Gradients
            # ============================================

            dWxi += np.outer(x, dinput)
            dWhi += np.outer(h_prev, dinput)
            dbi += dinput

            # ============================================
            # Candidate Gate Parameter Gradients
            # ============================================

            dWxc += np.outer(x, dcandidate)
            dWhc += np.outer(h_prev, dcandidate)
            dbc += dcandidate


            # ============================================
            # Gradient to Previous Hidden State
            # ============================================

            dhidden = (
                dforget @ self.Whf.T +
                dinput @ self.Whi.T +
                dcandidate @ self.Whc.T +
                doutput @ self.Who.T
            )

            # ============================================
            # Gradient to Previous Cell State
            # ============================================

            dcell = dcell * f

        

        gradients = {
            # Forget Gate
            "Wxf": dWxf,
            "Whf": dWhf,
            "bf": dbf,

            # Input Gate
            "Wxi": dWxi,
            "Whi": dWhi,
            "bi": dbi,

            # Candidate Gate
            "Wxc": dWxc,
            "Whc": dWhc,
            "bc": dbc,

            # Output Gate
            "Wxo": dWxo,
            "Who": dWho,
            "bo": dbo,

            # Output Layer
            "Wy": dWy,
            "by": dby,
        }

        return gradients
    


    def update(self, gradients, learning_rate):

        # Forget Gate
        self.Wxf -= learning_rate * gradients["Wxf"]
        self.Whf -= learning_rate * gradients["Whf"]
        self.bf  -= learning_rate * gradients["bf"]

        # Input Gate
        self.Wxi -= learning_rate * gradients["Wxi"]
        self.Whi -= learning_rate * gradients["Whi"]
        self.bi  -= learning_rate * gradients["bi"]

        # Candidate Gate
        self.Wxc -= learning_rate * gradients["Wxc"]
        self.Whc -= learning_rate * gradients["Whc"]
        self.bc  -= learning_rate * gradients["bc"]

        # Output Gate
        self.Wxo -= learning_rate * gradients["Wxo"]
        self.Who -= learning_rate * gradients["Who"]
        self.bo  -= learning_rate * gradients["bo"]

        # Output Layer
        self.Wy -= learning_rate * gradients["Wy"]
        self.by -= learning_rate * gradients["by"]
    


    def clip_gradients(self, gradients, clip_value=5):

        for gradient in gradients.values():
            np.clip(gradient, -clip_value, clip_value, out=gradient)

        return gradients



    def train_step(self, input_ids, target, learning_rate):
        
        logits, cache = self.forward(input_ids)

        probabilities = self.softmax(logits)

        loss = self.cross_entropy_loss(probabilities, target)

        gradients = self.backward(probabilities, target, cache)

        gradients = self.clip_gradients(gradients)

        self.update(gradients, learning_rate)

        return loss
    

    
    def save(self, path):
        np.savez(
            path,

            # Forget Gate
            Wxf=self.Wxf,
            Whf=self.Whf,
            bf=self.bf,

            # Input Gate
            Wxi=self.Wxi,
            Whi=self.Whi,
            bi=self.bi,

            # Candidate Gate
            Wxc=self.Wxc,
            Whc=self.Whc,
            bc=self.bc,

            # Output Gate
            Wxo=self.Wxo,
            Who=self.Who,
            bo=self.bo,

            # Output Layer
            Wy=self.Wy,
            by=self.by,
        )


    def load(self, path):
        weights = np.load(path)

        # Forget Gate
        self.Wxf = weights["Wxf"]
        self.Whf = weights["Whf"]
        self.bf = weights["bf"]

        # Input Gate
        self.Wxi = weights["Wxi"]
        self.Whi = weights["Whi"]
        self.bi = weights["bi"]

        # Candidate Gate
        self.Wxc = weights["Wxc"]
        self.Whc = weights["Whc"]
        self.bc = weights["bc"]

        # Output Gate
        self.Wxo = weights["Wxo"]
        self.Who = weights["Who"]
        self.bo = weights["bo"]

        # Output Layer
        self.Wy = weights["Wy"]
        self.by = weights["by"]
    


    def generate(self, prompt, vocab, max_new_tokens=1):
        """
        Generate text using the trained LSTM.

        Args:
            prompt (str): Starting text.
            vocab (Vocabulary): Vocabulary object.
            max_new_tokens (int): Number of words to generate.

        Returns:
            str
        """

        words = prompt.split()

        for _ in range(max_new_tokens):

            # Convert words to ids
            input_ids = vocab.encode(words)

            # Keep only the last sequence_length words
            input_ids = input_ids[-4:]

            # Pad if the prompt is shorter than sequence length
            while len(input_ids) < 4:
                input_ids.insert(0, 0)

            input_ids = np.array(input_ids)

            logits, _ = self.forward(input_ids)
            probabilities = self.softmax(logits)

            next_word_id = np.argmax(probabilities)

            next_word = vocab.decode([next_word_id])[0]

            words.append(next_word)

        return " ".join(words)