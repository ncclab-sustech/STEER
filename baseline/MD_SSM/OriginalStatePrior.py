import torch
import torch.nn as nn
import torch.nn.functional as F

class Decoder(nn.Module):
    """
    p_ϕ_i(y_t | z_t) = N( y_t | Linear(z_t), diag(exp(logvar)) )
    - in_dim=2 对齐附录
    - out_dim=d_y^i
    """
    def __init__(self, z_dim, y_dim,device="cuda:0"):
        super().__init__()

        self.device = torch.device(device)
        self.decoder = nn.Linear(z_dim, y_dim).to(self.device)          # μϕ(z) = Wz + b
        

    def forward(self, z):
        """
        z: [..., in_dim]  支持任意批量/时间前缀
        return: mu [..., out_dim], logvar [out_dim]
        """
        z = z.to(self.device)
        out = self.decoder(z)  # [..., out_dim]
        return out
