import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        # First, create a empty zeros matrix in a shape of (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        
        # Second, create the positions of vector (0, 1, 2, ..., max_len-1)
        #torch.arange = sequence of number from 0 to max_len
        #torch.unsqueeze = put torch array to another level of dimension
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1) #sequence of number from 0 to max_len
  
        # Third, Calculate devided variable (Denominator) from formular 10000^(2i/d_model)
        # เราใช้ log space เพื่อความแม่นยำทางคอมพิวเตอร์
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # Input sin function into event column (0, 2, 4, ...)
        pe[:, 0::2] = torch.sin(position * div_term)
        
        # Input cos function into odd column (1, 3, 5, ...)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # -----------------------

        # add Batch dimension to the first dimension (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        
        # register_buffer will save pe as a static variable with model but it will didn't use in Gradient process.
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x is Input Embedding in the size of (batch, seq_len, d_model)
        # add pe value into a vector of x
        x = x + self.pe[:, :x.size(1)]
        return x

# # --- Testing ---
# d_model = 512
# pe_layer = PositionalEncoding(d_model)
# test_emb = torch.randn(1, 10, d_model) # จำลอง embedding 10 คำ
# output = pe_layer(test_emb)

# print("Output shape:", output.shape) # ต้องได้ (1, 10, 512)