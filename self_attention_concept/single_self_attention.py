#implement attention using torch and math library

import torch
import torch.nn as nn
import math

def scaled_dot_product_attention(q, k, v):
    # d_k is a dimensional Key (คอลัมน์สุดท้ายของ k)
    d_k = k.size(-1)
    
    # 1. หา Attention Scores: เอา q ไปคูณกับ k transpose
    # ใบ้: ใช้ torch.matmul() และ k.transpose(-2, -1)
    scores = torch.matmul(q, k.transpose(-2, -1))
    
    # 2. Scale: หารด้วย sqrt(d_k)
    scores = scores / math.sqrt(d_k)
    
    # 3. Softmax: ทำให้คะแนนรวมกันได้ 1 ในแถวสุดท้าย (dim=-1)
    weights = torch.softmax(scores, dim=-1)
    
    # 4. Output: เอา weights ไปคูณกับ v
    output = torch.matmul(weights, v)
    
    return output, weights

# --- ทดลองรัน ---
# สมมติมี 3 คำ, มิติ 4
test_qkv = torch.randn(3, 4) 
out, attn_weights = scaled_dot_product_attention(test_qkv, test_qkv, test_qkv)
print("Output Shape:", out.shape)
print("Attention Weights:\n", attn_weights)