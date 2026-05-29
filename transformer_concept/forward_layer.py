import torch.nn as nn
import torch.nn.functional as F

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        # ด่าน 1: increase dimension (Linear 1) - "professors 2,048 people"
        self.linear1 = nn.Linear(d_model, d_ff)
        
        # ด่าน 2: random dropout (Dropout) - help model to focus on pattern rather than remember.
        self.dropout = nn.Dropout(dropout)
        
        # ด่าน 3: resize to original (Linear 2) - "resize to original 512 dimensions"
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        # 1. increase a size with ReLU (ปิดไมค์ค่าลบ)
        x = F.relu(self.linear1(x))
        
        # 2. use Dropout (random mute values)
        x = self.dropout(x)
        
        # 3. resize to original shape
        x = self.linear2(x)
        
        return x