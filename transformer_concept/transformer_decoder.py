from positional_concept.positional_encoding import PositionalEncoding
from decoder_concept.decoder_block import DecoderBlock
import torch.nn as nn
import math

class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_len, dropout):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)
        
        # Create layers of Decoder Block
        self.layers = nn.ModuleList([
            DecoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, enc_output, src_mask, trg_mask):
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)

        # run though each decoders (send enc_output into each decoders too.)
        for layer in self.layers:
            x = layer(x, enc_output, src_mask, trg_mask)
            
        return x
    
    