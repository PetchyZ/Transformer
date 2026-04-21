from positional_concept.positional_encoding import PositionalEncoding
from transformer_concept.transformer_block import TransformerBlock
import torch.nn as nn

class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_len, dropout=0.1):
        super().__init__()
        # ต้องมี Embedding เพื่อเปลี่ยนเลข index เป็น vector
        self.embedding = nn.Embedding(vocab_size, d_model) 
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout) # เพิ่ม Dropout เพื่อความเสถียร
        
        # 1. สร้างตัวแปลงคำเป็นตัวเลข (Embedding)
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 2. สร้างเข็มทิศตำแหน่ง
        self.pos_encoding = PositionalEncoding(d_model)
        
        # 3. สร้างกองทัพ Transformer Blocks (ใช้ ModuleList)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout) 
            for _ in range(num_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # จังหวะที่ 1: แปลงคำเป็น Vector
        x = self.embedding(x)
        
        # จังหวะที่ 2: ใส่ตำแหน่ง (ใช้ตัวที่เราเพิ่งเขียนเสร็จ!)
        x = self.pos_encoding(x)
        
        x = self.dropout(x)

        # จังหวะที่ 3: วิ่งผ่าน Block ต่างๆ ทีละชั้น
        for layer in self.layers:
            x = layer(x, mask)
            
        return x