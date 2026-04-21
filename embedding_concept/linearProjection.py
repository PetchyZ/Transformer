import numpy as np

class LinearProjection:
    def __init__(self, embedding_dim: int, head_dim: int):
        self.W_q = np.random.randn(embedding_dim, head_dim)
        self.W_k = np.random.randn(embedding_dim, head_dim)
        self.W_v = np.random.randn(embedding_dim, head_dim)

    def project(self, x: np.ndarray):
        query = x @ self.W_q
        key = x @ self.W_k
        value = x @ self.W_v

        return query, key, value
    