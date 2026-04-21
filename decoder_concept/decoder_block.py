from self_attention_concept.multihead_attention import MultiHeadAttention
from transformer_concept.forward_layer import FeedForward
import torch.nn as nn

class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        # ด่าน 1: คุยกับตัวเอง (ห้ามดูอนาคต)
        self.masked_attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        
        # ด่าน 2: คุยกับ Encoder (Cross-Attention)
        self.cross_attention = MultiHeadAttention(d_model, num_heads)
        self.norm2 = nn.LayerNorm(d_model)
        
        # ด่าน 3: สมองประมวลผล (FFN)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x, enc_output, src_mask, trg_mask):
        # 1. Self-Attention (ใช้ trg_mask เพื่อปิดอนาคต)
        # Q, K, V มาจาก x (Decoder input) ทั้งหมด
        _x, _ = self.masked_attention(x, x, x, trg_mask)
        x = self.norm1(x + _x)
        
        # 2. Cross-Attention (จุดที่รอคอย!)
        # Q: มาจาก Decoder (x) -> "ฉันอยากรู้เรื่องนี้..."
        # K, V: มาจาก Encoder (enc_output) -> "ในต้นฉบับมีข้อมูลแบบนี้..."
        _x, _ = self.cross_attention(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + _x)
        
        # 3. FFN
        _x = self.ffn(x)
        x = self.norm3(x + _x)
        
        return x
    
    