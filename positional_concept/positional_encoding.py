import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        # 1. สร้าง Matrix เปล่าขนาด (max_len, d_model) เป็นศูนย์ทั้งหมด
        pe = torch.zeros(max_len, d_model)
        
        # 2. สร้าง Vector ของตำแหน่ง (0, 1, 2, ..., max_len-1)
        #torch.arange = sequence of number from 0 to max_len
        #torch.unsqueeze = put torch array to another level of dimension
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1) #sequence of number from 0 to max_len
  
        # 3. คำนวณส่วนหาร (Denominator) ตามสูตร 10000^(2i/d_model)
        # เราใช้ log space เพื่อความแม่นยำทางคอมพิวเตอร์
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # --- ช่วงเติมคำในช่องว่าง ---
        
        # Hint 1: สูตรคือ sin(position * div_term)
        # ใส่ค่า Sin ลงใน column เลขคู่ (0, 2, 4, ...)
        pe[:, 0::2] = torch.sin(position * div_term)
        
        # Hint 2: สูตรคือ cos(position * div_term)
        # ใส่ค่า Cos ลงใน column เลขคี่ (1, 3, 5, ...)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # -----------------------

        # เพิ่มมิติ Batch เข้าไปข้างหน้า (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        
        # register_buffer ช่วยให้ pe ถูก save ไปกับ model แต่ไม่ถูกเอาไปคำนวณ Gradient
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x คือ Input Embedding ขนาด (batch, seq_len, d_model)
        # เราจะ "บวก" ค่า pe เข้าไปตรงๆ แค่เท่ากับความยาวของ x
        x = x + self.pe[:, :x.size(1)]
        return x

# # --- ทดสอบ ---
# d_model = 512
# pe_layer = PositionalEncoding(d_model)
# test_emb = torch.randn(1, 10, d_model) # จำลอง embedding 10 คำ
# output = pe_layer(test_emb)

# print("Output shape:", output.shape) # ต้องได้ (1, 10, 512)