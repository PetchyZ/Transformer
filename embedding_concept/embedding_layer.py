import numpy as np

class EmbeddingLayer:
    def __init__(self, vocab_size: int, embedding_dim: int):
        #create a random weight for a starting pharse.
        #np.random.randn, create a random float number, which close to zero in n-input dimensional array (rows, columns, ..) 
        self.weights = np.random.randn(vocab_size, embedding_dim)

    def forward(self, word_index: int) -> np.ndarray:
        #grab any word using word_id
        return self.weights[word_index]
        

