import math
from typing import Literal, Optional, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class HyperNetHTheta(nn.Module):

    def __init__(self,e_dim,hidden_dim= 32,rank = 4,hidden_layers = (16, 16),win_mode = "none",z_dim = None,activation = "relu",zero_init_last = True,device="cuda:0"):
        super().__init__()
        self.e_dim, self.hidden_dim, self.rank = e_dim, hidden_dim, rank
        self.win_mode = win_mode
        self.z_dim= z_dim
        self.device = torch.device(device)

        if win_mode == "with_input":
            assert z_dim is not None and z_dim > 0, "win_mode='with_input' 需要提供 d_z > 0。"

        # 计算输出维度： (d_h+d_h)*r  (+ (d_h+d_z)*r 或 (d_h+1)*r)
        out_dim_hh = (self.hidden_dim + self.hidden_dim) * self.rank
        if win_mode == "with_input":
            out_dim_in = (self.hidden_dim + self.z_dim) * self.rank
        else:
            out_dim_in = 0

        self.out_dim_hh = out_dim_hh
        self.out_dim_in = out_dim_in
        self.out_dim = out_dim_hh + out_dim_in

        act = {
            "relu": nn.ReLU(inplace=True),
            "gelu": nn.GELU(),
            "tanh": nn.Tanh(),
        }.get(activation, nn.ReLU(inplace=True))

        layers = []
        in_dim = self.e_dim
        for h in hidden_layers:
            layers += [nn.Linear(in_dim, h), act]
            in_dim = h
        layers.append(nn.Linear(in_dim, self.out_dim))
        self.net = nn.Sequential(*layers)

            # 让初始 Δ=0，更稳定
        nn.init.zeros_(self.net[-1].bias)
        nn.init.xavier_uniform_(self.net[-1].weight, gain=0.1)  # 可按需改为更小增益/正交初始化

        self.to(self.device)  # <-- 整个模块参数搬到 device
    def forward(self, e):
        e = e.to(self.device)  # <-- 输入搬到 device
        S, B, _ = e.shape
        e_flat = e.reshape(S * B, -1)              # [SB, e_dim]

        vec = self.net(e_flat)  # [SB, out_dim]
        out = {}

        # --- Whh 部分 ---
        split = self.out_dim_hh // 2  # (d_h*r)
        u_hh_vec = vec[:, :split]
        v_hh_vec = vec[:, split:self.out_dim_hh]
        out["u_hh"] = u_hh_vec.view(S,B, self.hidden_dim, self.rank)
        out["v_hh"] = v_hh_vec.view(S,B, self.hidden_dim, self.rank)

        # --- Win / bias 可选部分 ---
        if self.out_dim_in > 0:
            tail = vec[:, self.out_dim_hh:]  # [S, out_dim_in]
            if self.win_mode == "with_input":
                # (d_h + d_z)*r  -> 前半给 u_in，后半给 v_in
                split_in = (self.hidden_dim * self.rank)
                u_in_vec = tail[:, :split_in]
                v_in_vec = tail[:, split_in:]
                out["u_in"] = u_in_vec.view(S,B, self.hidden_dim, self.rank)
                out["v_in"] = v_in_vec.view(S,B, self.z_dim, self.rank)

        return out


# ---------- 低秩更新的便捷函数 ----------

# ---------- 低秩便捷函数（支持 [S,B,·] 批维） ----------
def apply_lowrank_hh(W_hh,u_hh, v_hh, EI_mask, scale= None):
    """
    返回 W_hh_eff = W_hh + scale * (u_hh @ v_hh^T)
    形状: [S,B,d_h,d_h]
    """
    S, B, d_h, r = u_hh.shape
    assert W_hh.shape == (d_h, d_h)
    u_hh = u_hh / (u_hh.norm(dim=-2, keepdim=True) + 1e-6)             # 单位范数
    v_hh = v_hh / (v_hh.norm(dim=-2, keepdim=True) + 1e-6)

    delta = torch.matmul(u_hh, v_hh.transpose(-2, -1))       # [S,B,d_h,d_h]
    if scale is None:
        scale = 1.0 / math.sqrt(d_h)
    return torch.abs(W_hh.view(1, 1, d_h, d_h))*EI_mask + torch.abs(scale * delta)*EI_mask
    # return W_hh.view(1, 1, d_h, d_h) + scale * delta
    # return scale * delta

def apply_lowrank_in(W_in,u_in,  v_in, scale = None):
    """
    返回 W_in_eff = W_in + scale * (u_in @ v_in^T)
    形状: [S,B,d_h,d_z]
    """
    S, B, d_h, r = u_in.shape
    d_z = v_in.shape[-2]
    assert W_in.shape == (d_h, d_z)
    delta = torch.matmul(u_in, v_in.transpose(-2, -1))       # [S,B,d_h,d_z]
    if scale is None:
        scale = 1.0 / math.sqrt(d_h)
    return W_in.view(1, 1, d_h, d_z) + scale * delta


# ---------- 主类 ----------
class MetaDynamics(nn.Module):
    """
    实现式 (12)–(13) 的 dataset-conditioned 动力学：
      f_{θ_i}(z_t) = W_o σ{ (W_hh + u(e_i)v(e_i)^T) · σ( W_in z_t  [+ W_u u_t] ) }

    支持：
      - z: [S,B,T,d_z]               （S: dataset/session，B: trials）
      - e: [S,B,d_e] 或 [S,d_e]      （会广播到 B）
      - u: [S,B,T,u_dim] 或 None     （可选外界刺激；若提供需在 __init__ 设定 u_dim）

    需要外部提供的超网络 hyper（例如 HyperNetHTheta），其 forward(e) 返回字典：
      - 必含: "u_hh","v_hh" 形状 [S,B,d_h,r]
      - 可选: "u_in","v_in" 形状 [S,B,d_h,r]、[S,B,d_z,r]（若提供则对 Win 也做低秩）
    """
    def __init__(self,z_dim,h_dim,rank,tf=5,activation= "tanh",lowrank_scale= None,hyper= None,u_dim = None,device="cuda:0"):
        super().__init__()
        self.z_dim, self.h_dim, self.rank = z_dim, h_dim, rank
        self.device = torch.device(device)
        # 基础权重
        # self.W_in = nn.Parameter(torch.empty((h_dim, z_dim)),requires_grad=True)
        # self.W_hh = nn.Parameter(torch.randn(h_dim, h_dim) * (1.0 / math.sqrt(h_dim)))
        self.W_hh = nn.Parameter(torch.empty((h_dim, h_dim)),requires_grad=True)
        self.b_h = nn.Parameter(torch.empty((1,h_dim)),requires_grad=True)
        nn.init.xavier_normal_(self.b_h, gain=1.0)
        # self.W_o  = nn.Parameter(torch.empty((z_dim, h_dim)),requires_grad=True)

        self.e_size = int(0.5 * h_dim)
        self.i_size = h_dim - self.e_size
        mask = np.tile([1]*self.e_size+[-1]*self.i_size, (h_dim,1))
        np.fill_diagonal(mask, 0)
        self.register_buffer('dale_mask', torch.tensor(mask, dtype=torch.float32))

        # 可选外界刺激
        self.u_dim = u_dim
        if u_dim is not None:
            self.W_u = nn.Parameter(torch.empty((z_dim, u_dim)),requires_grad=True)
        else:
            self.W_u = None
        # 在 DynamicPrior.__init__ 里，定义完参数后立刻加：
        nn.init.xavier_uniform_(self.W_hh, gain=0.1)  # 可按需改为更小增益/正交初始化
        # nn.init.xavier_uniform_(self.W_in, gain=1.0)
        # nn.init.xavier_uniform_(self.W_o,  gain=1.0)
        if self.W_u is not None:
            nn.init.xavier_uniform_(self.W_u, gain=1.0)
                # 激活
        self.act = {"tanh": torch.tanh, "relu": F.relu, "gelu": F.gelu}[activation]

        # 超网络（必须）
        assert hyper is not None, "需要传入 HyperNetHTheta 实例。"
        self.hyper = hyper

        # 低秩缩放
        scale_auto = (h_dim + rank) / (2.0 * math.sqrt(h_dim * rank))   # 让 Var(W_ij) ≈ 1/h_dim
        self.lowrank_scale = scale_auto if lowrank_scale is None else lowrank_scale
        # self.lowrank_scale = 1.0
        self.tf = tf
        self.to(self.device)  # <-- 整个模块（含参数）搬到 device

    # ---------- 工具 ----------
    def _normalize_e(self, e, B):
        """
        e: [S,d_e] 或 [S,B,d_e] -> 返回 [S,B,d_e]
        """
        e = e.to(self.device)  # <-- 输入搬到 device
        if e.dim() == 2:
            S, d_e = e.shape
            return e.unsqueeze(1).expand(S, B, d_e)
        elif e.dim() == 3:
            return e
        else:
            raise ValueError("e 必须是 [S,d_e] 或 [S,B,d_e]")

    # ---------- 单步动力学 ----------
    def step_f(self,z_in,e,u_t = None):
        """
        输入 z_{t-1}，输出 hat z_t
        """
        z_in = z_in.to(self.device)  # <-- 输入搬到 device
        if u_t is not None:
            u_t = u_t.to(self.device)  # <-- 输入搬到 device
        if z_in.dim() == 4:   # [S,B,1,d_z] -> [S,B,d_z]
            z_in = z_in.squeeze(-2)
        S, B, d_z = z_in.shape
        assert d_z == self.z_dim

        # 规范 e
        e_norm = self._normalize_e(e, B)  # [S,B,d_e]

        # 超网 → 低秩
        parts = self.hyper(e_norm)
        W_hh_eff = apply_lowrank_hh(self.W_hh, parts["u_hh"], parts["v_hh"], self.dale_mask,scale=self.lowrank_scale)  # [S,B,d_h,d_h]
        use_win = ("u_in" in parts) and ("v_in" in parts)


        # z 项
        if use_win:
            h = self.act(z_in.unsqueeze(-1))
        else:
            h = self.act(z_in)

        # # 两层激活                                               # [S,B,d_h]
        h2 = self.act(torch.matmul(W_hh_eff, h.unsqueeze(-1)).squeeze(-1)+self.b_h)   # [S,B,d_h]

        # h1 = self.act(z_in) 
        # h2 = torch.matmul(W_hh_eff, h1.unsqueeze(-1)).squeeze(-1)

        

        # u 项
        if u_t is not None:
            if u_t.dim() == 4:  # [S,B,1,u_dim] -> [S,B,u_dim]
                u_t = u_t.squeeze(-2)
            assert self.W_u is not None, "传入了 u，但未在构造函数设置 u_dim。"
            u_term = torch.matmul(u_t, self.W_u.t())                          # [S,B,d_h]
            z_next = 1/500*(h2 + u_term)
        else:
            z_next = h2
        return z_next

    def forward(self,z,e,u = None,tf_mode= "none") :
        """
        生成 hat z_{1:T}，返回:
        z_pred: [S,B,T-1,d_z]
        tf_used: [S,B,T-1]  (对应过渡 t=1..T-1)
        """
        z = z.to(self.device)        # <-- 输入搬到 device
        e = e.to(self.device)        # <-- 输入搬到 device
        u = u.to(self.device) if u is not None else None

        S, B, T, d_z = z.shape

        assert d_z == self.z_dim

        # 构造 teacher-forcing 掩码（针对每个过渡：1..T-1）
        if tf_mode == "none":
            tf_used = torch.zeros((S, B, T-1), dtype=torch.bool, device=self.device)
        elif tf_mode == "periodic":
            trans = torch.arange(1, T, device=self.device)  # 过渡编号 1..T-1
            first = self.tf
            # 在 first, first+k, first+2k, ... 处使用 teacher
            mask1d = (trans >= first) & (((trans - first) % self.tf) == 0)  # [T-1]
            tf_used = mask1d.view(1, 1, T-1).expand(S, B, T-1).clone()
        else:
            raise ValueError("tf_mode 必须是 'none' | 'periodic'")

        # 规范 e（一次性算好，避免循环中重复）
        e_norm = self._normalize_e(e, B)  # [S,B,d_e]

        # 起点（用于产生 \hat z_1 的输入）
        z_prev = z[..., 0, :]   # [S,B,d_z]
        z_preds = []
        for t in range(1,T):
            # 与当前过渡对齐的刺激：这里用 u_{t-1} 影响 z_{t-1}→\hat z_t（如需改为 u_t，把索引改成 t）
            u_t = None
            if u is not None:
                u_t = u[..., t-1, :]

            # 单步：z_prev -> z_hat_t
            z_hat_t = self.step_f(z_prev, e_norm, u_t=u_t)  # [S,B,d_z]
            z_preds.append(z_hat_t.unsqueeze(-2))           # [S,B,1,d_z]

            # 决定下一步输入（用于产生 \hat z_{t+1}）
            use_teacher = tf_used[..., t-1]                 # 对齐到本次过渡编号
            # True: 用真值 z_t False: 用当前预测
            z_prev = torch.where(use_teacher.unsqueeze(-1),z[..., t, :],z_hat_t)

        z_pred = torch.cat(z_preds, dim=-2)  # [S,B,T-1,d_z]

        return z_pred



