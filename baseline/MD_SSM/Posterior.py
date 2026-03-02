# pip install torch
import torch
import torch.nn as nn

from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


# class BiGRUToEmbedding(nn.Module):

#     def __init__(self, unified_dim = 8, hidden = 16, e_dim = 2, device="cuda:0"):
#         super().__init__()
#         self.device = torch.device(device)
#         self.bigru = nn.GRU(
#             input_size=unified_dim,
#             hidden_size=hidden,
#             num_layers=1,
#             batch_first=True,
#             bidirectional=True,   # 按论文，qα用双向RNN
#         ).to(self.device)
#         # 双向 => 输出维度 2*hidden；映射到 2*d_e（μ 和 logσ^2）
#         self.head = nn.Linear(2 * hidden, e_dim).to(self.device)

#     def forward(self, unified_y):
#         unified_y = unified_y.to(self.device)             # 输入搬到 device
#         SB, T, D = unified_y.shape
#         # biGRU 编码每个 trial，取“最后时刻的正向 + 第一时刻的反向”的隐状态等价于 h_n 拼接：
#         _, h_n = self.bigru(unified_y)               # h_n shape [2, SB, hidden]
#         h_fwd = h_n[-2]                          # [SB, hidden]
#         h_bwd = h_n[-1]                          # [SB, hidden]
#         h = torch.cat([h_fwd, h_bwd], dim=-1)    # [SB, 2*hidden]

#         e = self.head(h)                     # [SB, e_dim]
        
#         return e

# ====== 新：MLP 编码器（展平为 [SB, T*C]）======
class MLPToEmbedding(nn.Module):
    """
    输入: unified_y ∈ R^{SB × T × C}
    操作: 展平到 [SB, T*C] -> MLP -> e ∈ R^{SB × e_dim}
    说明: 首次 forward 时根据 T*C 动态构建网络（避免手写 in_dim）
    """
    def __init__(self,unified_dim,T,e_dim = 2,hidden_dims=(32, 32),activation = "relu",dropout = 0.0,device = "cuda:0",):
        super().__init__()
        self.device = torch.device(device)

        # 激活函数选择
        act = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "tanh": nn.Tanh,
            "elu":  nn.ELU,
        }.get(activation.lower(), nn.ReLU)

        self._built = False              # 首次前向时构建
        self.e_dim = e_dim
        self.hidden_dims = tuple(hidden_dims)
        self.dropout_p = float(dropout)
        self.act_ctor = act

        # 先占位，等 forward 知道 in_dim 后再真正 build
        layers = []
        prev = unified_dim*T
        for h in self.hidden_dims:
            layers += [
                nn.Linear(prev, h),
                self.act_ctor(),
            ]
            if self.dropout_p > 0:
                layers.append(nn.Dropout(self.dropout_p))
            prev = h
        self.mlp = nn.Sequential(*layers).to(self.device)
        self.head = nn.Linear(prev, self.e_dim).to(self.device)



    def forward(self, unified_y):
        unified_y = unified_y.to(self.device)      # [SB, T, C]
        SB, T, C = unified_y.shape
        x = unified_y.reshape(SB, T * C)           # -> [SB, T*C]

        h = self.mlp(x)                            # [SB, hidden_last]
        e = self.head(h)                           # [SB, e_dim]
        return e

class EmbeddingEncoder(nn.Module):
    """
    输入: y_i ∈ R^{S × B × T × C}（S datasets, 每个有 B 个 trials）
    输出: e ∈ R^{S × e_dim}（dataset-level embedding，经 B 维 agg=mean）
    """
    def __init__(self, T,unified_dim=8, hidden=16, e_dim=2,mlp_hidden = (32,32), activation = "relu", device="cuda:0"):
        super().__init__()
        # self.e_encoder = BiGRUToEmbedding(unified_dim, hidden, e_dim,device=device)
        self.e_encoder = MLPToEmbedding(
            unified_dim=unified_dim,T=T,
            e_dim=e_dim,hidden_dims=mlp_hidden,
            activation=activation,device=device,
        )
        self.device = torch.device(device)
    def forward(self, y_i):  # y_i: [S, B, T, C]
        y_i = y_i.to(self.device)
        S, B, T, C = y_i.shape
        y_flat = y_i.reshape(S * B, T, C)          # -> [S·B, T, C]
        e_trials = self.e_encoder(y_flat)          # -> [S·B, e_dim]
        e_trials = e_trials.view(S, B, -1)         # -> [S, B, e_dim]
        e_ds = e_trials.mean(dim=1)                # agg over trials B -> [S, e_dim]
        return e_ds


class LatentEncoder(nn.Module):
    """
    MLP 版 latent encoder（替换原 GRU）：
      输入:
        unified_y: [S, B, T, C]
        e:         [S, e_dim]  —— 同一 dataset 的所有 trials 共享
      输出:
        h_states:  [S, B, T, hidden_dim]
    说明：
      - 每个时间步 x_t = concat(y_t, e) -> 共享 MLP -> h_t
      - 参数 z_dim 仅为兼容保留，不在本实现中使用
    """
    def __init__(self,unified_dim,e_dim,z_dim,hidden_dim=32,num_layers=2,
                 activation="relu",dropout=0.0,device="cuda:0"):
        super().__init__()
        self.device = torch.device(device)
        self.hidden_dim = hidden_dim
        self.z_dim = z_dim
        self.in_dim = unified_dim + e_dim
        # self.in_dim = unified_dim
        act = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "tanh": nn.Tanh,
            "elu":  nn.ELU,
        }.get(activation.lower(), nn.ReLU)

        layers = []
        for i in range(num_layers):
            in_d = self.in_dim if i == 0 else hidden_dim
            layers.append(nn.Linear(in_d, hidden_dim))
            layers.append(act())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))

        self.mlp = nn.Sequential(*layers).to(self.device)
        self.head = nn.Linear(hidden_dim, z_dim).to(self.device)

    def forward(self, unified_y, e):
        """
        unified_y: [S, B, T, C]
        e:         [S, e_dim]
        return:    [S, B, T, hidden_dim]
        """
        unified_y = unified_y.to(self.device)
        e         = e.to(self.device)

        S, B, T, C = unified_y.shape

        # e: [S, e_dim] -> [S, B, T, e_dim]
        e_time = e[:, None, None, :].expand(S, B, T, e.size(-1))  # 共享到所有 trial & 时间

        # 逐时刻拼接特征: [S, B, T, C+e_dim]
        x = torch.cat([unified_y, e_time], dim=-1)
        # Time-distributed MLP：合并批次与时间维，映射后再还原
        x_flat = x.reshape(S * B * T, -1)                         # [SB*T, C+e_dim]
        h_flat = self.mlp(x_flat)                                  # [SB*T, hidden_dim]
        z_flat = self.head(h_flat)                                 # [SB*T, z_dim]
        z = z_flat.view(S, B, T, self.z_dim)                  # [S, B, T, H]

        return z



# class LatentEncoder(nn.Module):

#     def __init__(self,unified_dim,e_dim,z_dim,hidden_dim = 64,bidirectional = False,num_layers = 1,dropout = 0.0, device="cuda:0"):
#         super().__init__()
#         self.z_dim = z_dim
#         self.bidirectional = bidirectional
#         self.device = torch.device(device)
#         self.gru = nn.GRU(
#             input_size=unified_dim + e_dim,   # concat(ȳ_t, e)
#             hidden_size=hidden_dim,
#             num_layers=num_layers,
#             batch_first=True,
#             bidirectional=bidirectional,
#             dropout=dropout if num_layers > 1 else 0.0,
#         ).to(self.device)
#         proj_in = hidden_dim * (2 if bidirectional else 1)
#         self.head = nn.Linear(proj_in, z_dim).to(self.device)   


#     def forward(self, unified_y, e):
#         """
#         unified_y: [S, B, T, C]
#         e:         [S, e_dim]
#         return:    [S, B, T, z_dim]
#         """
#         unified_y = unified_y.to(self.device)
#         e = e.to(self.device)

#         S, B, T, C = unified_y.shape

#         # ---- 规范化 e 到 [S, B, e_dim] 并复制到时间维 ----
#         # [S, e_dim] → 每个 dataset 共享，同一 e 给其所有 trials
#         e = e.unsqueeze(1).expand(S, B, -1)   # [S, B, e_dim]

#         # 展平成 [S·B, T, *]
#         y_flat = unified_y.reshape(S * B, T, C)           # [SB, T, C]
#         e_flat = e.reshape(S * B, -1)                     # [SB, e_dim]
#         e_flat_time = e_flat.unsqueeze(1).expand(S * B, T, e_flat.size(-1))  # [SB, T, e_dim]

#         x = torch.cat([y_flat, e_flat_time], dim=-1)      # [SB, T, C+e_dim]

#         # ---- GRU 编码 ----
#         h, _ = self.gru(x)                                # [SB, T, H*dir]
#         out_flat = self.head(h)                           # [SB, T, z_dim]

#         # 还原回 [S, B, T, z_dim]
#         out = out_flat.view(S, B, T, self.z_dim)
#         return out