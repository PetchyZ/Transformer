import torch
import torch.nn as nn
from self_attention_concept.multihead_attention import MultiHeadAttention
class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        #Attention layer
        self.attention = MultiHeadAttention(d_model, num_heads)

        #Normalization layer
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        #Feed-Forward Network (FFNN)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),   #Increased vector was created using input vector x random wight vector (in d_ff dimension using Kaiming Initialization (scale will be on -0.01 - 0.01))
            nn.ReLU(),                  #Using ReLu function to get only positive feedback from random weight
            nn.Linear(d_ff, d_model)    #interpret to original size of vector
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Step 1. get 2 result values from attention layer which were result and weight (result และ weights)
        attn_out, _ = self.attention(x, x, x, mask) # ใช้ _ to remove weights if it didn't use

        # 2. Residual + Norm 
        # Get output from atttention layer (attn_out) and random dropout from attn_out. Then added original vectors into dropped attn_out and used a norm layer to normalize a vector.
        x = self.norm1(x + self.dropout(attn_out))  
    
        # 3. Feed Forward (FFNN)
        #input to ffnn
        ffn_out = self.ffn(x)

        # 4. Residual + Norm
        # Normalize a result
        x = self.norm2(x + self.dropout(ffn_out))

        return x

# # --- Testing ---
# # Set-up spec
# d_model = 512
# num_heads = 8
# d_ff = 2048

# # create Object from class
# block = EncoderBlock(d_model, num_heads, d_ff)

# # assume an input (Batch=1, Seq_len=10, d_model=512)
# test_input = torch.randn(1, 10, d_model)

# # run with Forward
# output = block(test_input)

# print("Input Shape:", test_input.shape)
# print("Output Shape:", output.shape)