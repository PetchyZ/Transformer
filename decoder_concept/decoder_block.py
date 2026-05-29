from self_attention_concept.multihead_attention import MultiHeadAttention
from transformer_concept.forward_layer import FeedForward
import torch.nn as nn

class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        # Firstly, create masked multi-head attention
        self.masked_attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout) 

        # Secondly, create normal multi-head attention
        self.cross_attention = MultiHeadAttention(d_model, num_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout) 

        # thirdly, สมองประมวลผล (FFN)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout3 = nn.Dropout(dropout) 

    def forward(self, x, enc_output, src_mask, trg_mask):
        # 1. Self-Attention (use trg_mask to masked the future words)
        # Q, K, V are from x (Decoder input)
        _x, _ = self.masked_attention(x, x, x, trg_mask)
        x = self.norm1(x + self.dropout1(_x))
        
        # 2. Cross-Attention (Encoder-Decoder Attention)
        # Q: from Decoder (x) (Answer for question)
        # K, V: come from Encoder (enc_output)
        _x, _ = self.cross_attention(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout2(_x))
        
        # 3. FFNN
        _x = self.ffn(x)
        x = self.norm3(x + self.dropout3(_x))
        
        return x
    
    