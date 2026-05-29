from positional_concept.positional_encoding import PositionalEncoding
from encoder_concept.encoder_block import EncoderBlock
import torch.nn as nn
import math

class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_len, dropout=0.1):
        super().__init__()
        '''
        Variable
        vocab_size is maximum size of vocab
        d_model is dimension of vectors
        num_layers is number of encoder layers
        d_ff is dimension of feed forward 
        max_len is maximum len of sentences
        dropout is percentage of random number will get replaced by zero (prevent overfitting) 

        ''' 
        
        # First, Create an embedding (Embedding)
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # Secondly, Create positional Encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        
        # Create a list of Encoder block using Module list
        self.layers = nn.ModuleList([
            EncoderBlock(d_model, num_heads, d_ff, dropout) 
            for _ in range(num_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # step 1: convert value into a Vector
        x = self.embedding(x) * math.sqrt(self.d_model)
        
        # step 2: add position from positional encoding
        x = self.pos_encoding(x)
        
        x = self.dropout(x)

        # step 3: run model through Encoder Block for each layers
        for layer in self.layers:
            x = layer(x, mask)
            
        return x