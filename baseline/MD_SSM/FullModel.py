from LatentStatePrior import *
from OriginalStatePrior import *
from Posterior import *
# ===== 依赖 =====
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------
# 一个打包的“系统”模型，便于训练
# ---------------------------
class FullModel(nn.Module):
    def __init__(self, d_y, T, d_u=None, d_e=2, d_z=6, rank=4,tf=5,
                 Whh_dim=32, emb_enc_hidden=16, lat_enc_hidden=64,emb_hidden_layer = (64, 64),
                 lat_enc_use_bidirectional=False,win_mode="none",
                  dyn_enc_act="relu",emb_enc_act="relu",dyn_act="tanh",emb_hyp_act="relu",device="cuda:0"):
        super().__init__()

        self.device=device
        # 1) 数据集级 
        self.embed_enc = EmbeddingEncoder(unified_dim=d_y, T=T, hidden=emb_enc_hidden, mlp_hidden = (100,32), activation = emb_enc_act,e_dim=d_e,device=device)
        # 2) 时序 latent 编码（把 y 和 e 拼接后 -> z 序列）
        self.latent_enc = LatentEncoder(unified_dim=d_y, e_dim=d_e, z_dim=d_z,
                                        hidden_dim=lat_enc_hidden, activation=dyn_enc_act,device=device)
        # 3) 超网络（由 e 生成低秩修正向量）
        self.hyper = HyperNetHTheta(e_dim=d_e, hidden_dim=Whh_dim, rank=rank,z_dim=d_z, 
                                    hidden_layers=emb_hidden_layer, win_mode=win_mode,
                                    activation=emb_hyp_act, zero_init_last=True,device=device)
        # 4) 条件动力学（使用超网的低秩修正 + 可选外界刺激 u）
        self.dynamics = MetaDynamics(z_dim=d_z, h_dim=Whh_dim, rank=rank, u_dim=d_u,tf=tf,
                                     activation= dyn_act, lowrank_scale=None,
                                     hyper=self.hyper,device=device)
        # 5) 解码器（z -> y）
        self.decoder = Decoder(z_dim=d_z, y_dim=d_y,device=device)

        self.criterion = nn.MSELoss(reduction='mean')# nn.SmoothL1Loss(beta=0.1,reduction='mean')
        self.to(self.device)

    def forward(self, y, u=None, tf_mode="periodic"):
        """
        y: [S,B,T,C]   （观测）
        u: [S,B,T,U]   （外界输入/刺激）
        return:
            y_hat: [S,B,T,C]
            z_pred: [S,B,T,d_z]
            z_enc: [S,B,T,d_z]
            e_ds: [S,d_e]
        """
        y = y.to(self.device)
        u = u.to(self.device) if u is not None else None
        # 数据集级 embedding e
        e_ds = self.embed_enc(y)                           # [S, d_e]
        # 编码得到 z 序列（推断用）
        z_enc = self.latent_enc(y, e_ds)                   # [S,B,T,d_z]
        # 条件动力学，从 z_enc “引导”出 z 预测（可选择 teacher-forcing）
        z_pred = self.dynamics(z_enc, e_ds, u, tf_mode=tf_mode)  # [S,B,T-1,d_z]
        # 解码成重建的 y
        y_hat = self.decoder(z_pred)                       # [S,B,T-1,C]
        y_decode = self.decoder(z_enc)                     # [S,B,T,C]

        recon_loss = self.criterion(y_hat, y[:,:,1:,:])  # self.criterion(y_decode,y) + self.criterion(y_hat, y[:,:,1:,:]) 

        dyn_loss = self.criterion(z_pred,z_enc[:,:,1:,:])

        loss = recon_loss + dyn_loss

        return y_hat, z_pred, z_enc, e_ds,loss,recon_loss,dyn_loss



