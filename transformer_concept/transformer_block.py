import torch
import torch.nn as nn
from self_attention_concept.multihead_attention import MultiHeadAttention
class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        #Attention layer
        self.attention = MultiHeadAttention(d_model, num_heads)

        #Normalization layer
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        #Feed-Forward Network (FFNN)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),   #Increased vector size was created using input vector x random wight vector (in d_ff dimension using Kaiming Initialization (scale will be on -0.01 - 0.01))
            nn.ReLU(),                  #Using ReLu function to get only positive feedback from random weight
            nn.Linear(d_ff, d_model)    #interpret to original size of vector
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 1. รับค่า 2 ตัวจาก Attention (ผลลัพธ์ และ weights)
        attn_out, _ = self.attention(x, x, x, mask) # ใช้ _ เพื่อทิ้ง weights ไปถ้าไม่ได้ใช้

        # 2. Residual + Norm (ตอนนี้ attn_out เป็น Tensor บริสุทธิ์แล้ว)
        x = self.norm1(x + self.dropout(attn_out))  
    
        # 3. Feed Forward (FFNN)
        ffn_out = self.ffn(x)

        # 4. Residual + Norm
        x = self.norm2(x + self.dropout(ffn_out))

        return x
    
# ตั้งค่าสเปก
d_model = 512
num_heads = 8
d_ff = 2048

# สร้าง Object จากคลาสที่คุณเพิ่งเขียน
block = TransformerBlock(d_model, num_heads, d_ff)

# จำลอง Input (Batch=1, Seq_len=10, d_model=512)
test_input = torch.randn(1, 10, d_model)

# รันผ่าน Forward
output = block(test_input)

print("Input Shape:", test_input.shape)
print("Output Shape:", output.shape)