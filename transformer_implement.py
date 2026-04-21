from transformer_concept.transformer_decoder import TransformerDecoder
from transformer_concept.transformer_encoder import TransformerEncoder
import torch.nn as nn
class Transformer(nn.Module):
    def __init__(self, src_vocab_size, trg_vocab_size, d_model, num_layers, num_heads, d_ff, max_len, dropout):
        super().__init__()
        
        # 1. ฝั่ง Encoder (ผู้ฟัง)
        self.encoder = TransformerEncoder(src_vocab_size, d_model, num_layers, num_heads, d_ff, max_len, dropout)
        
        # 2. ฝั่ง Decoder (ผู้พูด)
        self.decoder = TransformerDecoder(trg_vocab_size, d_model, num_layers, num_heads, d_ff, max_len, dropout)
        
        # 3. ชั้นสุดท้าย: แปลงจาก d_model กลับไปเป็นคำใน Vocab (Linear + Softmax)
        # ตัวนี้จะทำหน้าที่พยากรณ์ว่า "คำถัดไปควรเป็นคำว่าอะไร" ในบรรดาคำทั้งหมดที่เรามี
        self.fc_out = nn.Linear(d_model, trg_vocab_size)

    def forward(self, src, trg, src_mask, trg_mask):
        # จังหวะที่ 1: ให้ Encoder อ่านประโยคต้นฉบับให้จบ
        enc_src = self.encoder(src, src_mask)
        
        # จังหวะที่ 2: ให้ Decoder ค่อยๆ เขียนประโยคเป้าหมาย 
        # โดยหันไปดู enc_src (ผลลัพธ์จาก Encoder) ตลอดเวลา
        out = self.decoder(trg, enc_src, src_mask, trg_mask)
        
        # จังหวะที่ 3: แปลงเป็นคะแนนความน่าจะเป็นของแต่ละคำ
        prediction = self.fc_out(out)
        
        return prediction