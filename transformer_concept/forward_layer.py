import torch.nn as nn
import torch.nn.functional as F

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        # ด่าน 1: ขยายมิติ (Linear 1) - "ผู้เชี่ยวชาญ 2,048 คน"
        self.linear1 = nn.Linear(d_model, d_ff)
        
        # ด่าน 2: คัดกรอง (Dropout) - ช่วยป้องกันไม่ให้โมเดลจำคำตอบแบบนกแก้วนกขุนทอง
        self.dropout = nn.Dropout(dropout)
        
        # ด่าน 3: บีบกลับ (Linear 2) - "สรุปเนื้อหาเหลือ 512 มิติ"
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        # 1. ขยายมิติแล้วผ่าน ReLU (ปิดไมค์ค่าลบ)
        x = F.relu(self.linear1(x))
        
        # 2. ใส่ Dropout (สุ่มปิดบางตัวตอนเทรนเพื่อให้โมเดลเก่งขึ้น)
        x = self.dropout(x)
        
        # 3. บีบกลับเป็นขนาดเดิม
        x = self.linear2(x)
        
        return x