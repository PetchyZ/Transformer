import torch
import math
import torch.nn as nn
import torch.nn.functional as F

#nn.linear (y=xA^T + b) x = input vector, A = neural matrix transpose

class MultiHeadAttention(nn.Module): #inheritant module class
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)  
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.fc_out = nn.Linear(d_model, d_model)

    def forward(self, q, k ,v, mask=None):
        batch_size = q.size(0) #1

        #Project Input to Linear Layer
        #Q is word for compare
        #K are words used to compare with Q
        #V is a value of word
        Q = self.w_q(q)
        K = self.w_k(k)
        V = self.w_v(v)

        #Seperate vectors to each num heads
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1,2) #original_size = [1, 10, 8, 64] | size_after_transpose = [1, 8, 10, 64]
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1,2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1,2)

        #Calculate an attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k) #transpose: if we input a negative value, it will work like list indexing. In this case -1 mean last dimension and -2 mean a second last dimension.

        if mask is not None:
            scores = scores.masked_fill(mask==0, -1e9)

        
        attention_weights = F.softmax(scores, dim=-1)

        #dot-product with V to get Attention score
        out = torch.matmul(attention_weights, V)

        #Concatenate output from each of multi-heads
        out = out.transpose(1,2).contiguous().view(batch_size, -1, self.d_model)
        
        return self.fc_out(out), attention_weights

# # --- ส่วนทดสอบ (ถ้าเติมถูก Code ด้านล่างต้องรันผ่าน) ---
# model = MultiHeadAttention(d_model=512, num_heads=8)
# test_input = torch.randn(1, 10, 512) # (batch, seq_len, d_model)
# output = model(test_input, test_input, test_input)
# print("Output Shape:", output.shape) # ต้องได้ torch.Size([1, 10, 512])