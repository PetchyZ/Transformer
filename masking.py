import torch

def make_src_mask(src, pad_idx):
    # ตรวจสอบว่าตรงไหนไม่ใช่ Pad (ค่า 1 คือมองเห็นได้, 0 คือมองไม่ได้)
    return (src != pad_idx).unsqueeze(1).unsqueeze(2)

def make_trg_mask(trg, pad_idx):
    # 1. สร้าง Padding Mask เหมือนฝั่ง Source
    trg_pad_mask = (trg != pad_idx).unsqueeze(1).unsqueeze(2)
    
    # 2. สร้าง Look-Ahead Mask (สามเหลี่ยม)
    trg_len = trg.shape[1]
    trg_sub_mask = torch.tril(torch.ones((trg_len, trg_len))).bool()
    
    # 3. เอาทั้งคู่มารวมกัน (ต้องผ่านทั้งคู่ถึงจะมองเห็นได้)
    trg_mask = trg_pad_mask & trg_sub_mask
    return trg_mask