import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, input_size, len, hidden_size, output_size, activation_func='tanh'):
        super().__init__()
        self.fc1 = nn.Linear(len * input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size) 
        # Replace fc3 with orthonormal linear layer
        # geotorch.orthogonal(self.fc3, "weight")
        if activation_func == 'relu':
            self.activation = torch.relu
        elif activation_func == 'tanh':
            self.activation = torch.tanh
        else:
            self.activation = self.swish
        
    def swish(self, x):
        return x * torch.sigmoid(x)

    def forward(self, x):
        # x shape: (system, batch, dim, time)
        criterion = nn.MSELoss(reduction='sum')
        system, batch, dim, time = x.shape
        x = x.reshape(system, batch, dim * time)
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.fc3(x)
        loss = criterion(x[:,:-1,:], x[:,1:,:])
        return x[:,0,:], loss
    
    
class ParamsInference(nn.Module):
    """实现论文中的 projection 层级方案：
    每个 subject 学一个低维向量 p_s，然后通过共享的投影矩阵映射到 A, W1, W2, h1, h2。
    """
    def __init__(self, cfg):
        super().__init__()
        
        self.infer_subject_params = MLP(cfg.input_size, cfg.time_len, cfg.hidden_size, cfg.num_individual_params,  cfg.activation_func)
        self.dp = cfg.num_individual_params
        self.dz, self.dh = cfg.dz, cfg.dh
        self.device = cfg.device
        # 每个 subject 的 p 向量

        # 共享投影矩阵
        self.p2A = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(self.dp, self.dz, device=self.device), gain=0.1),requires_grad=False)
        self.p2W1 = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(self.dp, self.dz * self.dh, device=self.device), gain=0.1),requires_grad=False)
        self.p2W2 = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(self.dp, self.dz * self.dh, device=self.device), gain=0.1),requires_grad=True)
        self.p2h1 = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(self.dp, self.dz, device=self.device), gain=0.1),requires_grad=False)
        self.p2h2 = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(self.dp, self.dh, device=self.device), gain=0.1),requires_grad=True)

    def forward(self, x):
        """根据 subject 索引生成对应的 A, W1, W2, h1, h2。
        subject: LongTensor, shape (B,)
        返回：
            A  : (B, dz, 1)
            W1 : (B, dz, dh)
            W2 : (B, dh, dz)
            h1 : (B, dz, 1)
            h2 : (B, dh, 1)
        """
        # `p = self.infer_subject_params(x)` is calling the `infer_subject_params` method of the
        # `ParamsInference` class with input `x`.
        p,loss = self.infer_subject_params(x) # batch * dp * 1-> batch*1*dp

        A  = torch.reshape(torch.matmul(p,self.p2A),(x.shape[0],self.dz,1)) # batch*1*dz-> batch*dz*1
        W1 = torch.reshape(torch.matmul(p,self.p2W1),(x.shape[0],self.dz,self.dh)) # batch*1*(dz*dh)-> batch*dz*dh
        W2 = torch.reshape(torch.matmul(p,self.p2W2),(x.shape[0],self.dz,self.dh))
        h1 = torch.reshape(torch.matmul(p,self.p2h1),(x.shape[0],self.dz,1))
        h2 = torch.reshape(torch.matmul(p,self.p2h2),(x.shape[0],self.dz,1))
        return p, A, W1, W2, h1, h2, loss
    # def grouped_parameters(self):
    #     """返回 (shared_params, individual_params)，用于设置不同学习率。"""
    #     shared, individual = super().grouped_parameters()
    #     shared += [
    #         self.model.p2A,
    #         self.model.p2W1,
    #         self.model.p2W2,
    #         self.model.p2h1,
    #         self.model.p2h2,
    #     ]
    #     individual += [self.model.p_vector]
    #     return shared, individual
