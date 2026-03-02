import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
# from ParamsInference import ParamsInference
import torch
from torch import nn
import numpy as np
import geotorch
import math
import math
import random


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
        return x, loss # x: system * batch * hidden
    
    
class ParamsInference(nn.Module):
    """实现论文中的 projection 层级方案：
    每个 subject 学一个低维向量 p_s，然后通过共享的投影矩阵映射到 A, W1, W2, h1, h2。
    """
    def __init__(self, cfg):
        super().__init__()
        
        self.infer_subject_params = MLP(cfg.input_size, cfg.time_len, cfg.hidden_size, cfg.hidden_size,  cfg.activation_func)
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
        self.ei_ratio = 0.8
        # self.ei_constraints=ei_constraints
        self.e_size = int(self.ei_ratio * cfg.hidden_size)
        self.i_size = cfg.hidden_size - self.e_size
        mask = np.tile([1]*self.e_size+[-1]*self.i_size, (cfg.hidden_size,1))
        self.dale_mask = torch.tensor(mask, dtype=torch.float32).to(self.device)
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
        return p, loss
    
    def obtain_params(self,p):
        A  = torch.reshape(torch.matmul(p,self.p2A),(p.shape[0],self.dz,1)) # batch*1*dz-> batch*dz*1
        W1 = torch.reshape(torch.matmul(p,self.p2W1),(p.shape[0],self.dz,self.dh)) # batch*1*(dz*dh)-> batch*dz*dh
        
        W2 = torch.abs(torch.reshape(torch.matmul(p,self.p2W2),(p.shape[0],self.dz,self.dh)))*self.dale_mask
        h1 = torch.reshape(torch.matmul(p,self.p2h1),(p.shape[0],self.dz,1))
        h2 = torch.reshape(torch.matmul(p,self.p2h2),(p.shape[0],self.dh,1))
        return A, W1, W2, h1, h2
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


class MLP_h(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, activation_func='tanh'):
        super(MLP_h, self).__init__()
        
        self.fc1 = nn.Linear(input_size, hidden_size)  
        self.fc2 = nn.Linear(hidden_size, hidden_size)                 
        self.fc3 = nn.Linear(hidden_size, output_size) 

        if activation_func == 'relu':
            self.activation = torch.relu
        elif activation_func == 'tanh':
            self.activation = torch.tanh
        else:
            self.activation = self.swish               
    
    def swish(self, x):
        return x * torch.sigmoid(x) 

    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = torch.tanh(self.fc3(x)) # self.activation(self.fc3(x)) 
        return x # system * batch * time * hidden

class cr_RNN(nn.Module):
    def __init__(self, input_size, hidden_size,output_size,activation_func='tanh' ,cr_TF=5):
        super(cr_RNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.W_rec = nn.Linear(self.hidden_size, self.hidden_size)
        
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        
        self.W_in = nn.Linear(1,self.hidden_size, bias=False)

        self.W_hh = nn.Parameter(torch.empty((self.hidden_size, self.hidden_size)),requires_grad=True)
        nn.init.xavier_normal_(self.W_hh, gain=1.0)
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.W_hh)

        self.b_h = nn.Parameter(torch.empty((self.hidden_size,1)),requires_grad=True)
        nn.init.xavier_normal_(self.b_h, gain=1.0)
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.b_h)


        self.Wout = nn.Linear(self.hidden_size, self.output_size, bias=False)
        geotorch.orthogonal(self.Wout, "weight")
        # nn.init.xavier_normal_(self.Wout, gain=1)

        self.b_o = nn.Parameter(torch.empty((self.output_size,1)),requires_grad=True)
        nn.init.normal_(self.b_o, mean=0.0, std=1e-1)

        self.tau = cr_TF
        if activation_func == 'relu':
            self.activation = torch.relu
        elif activation_func == 'tanh':
            self.activation = torch.tanh
        else:
            self.activation = self.swish  
        
    def swish(self, x):
        return x * torch.sigmoid(x)  # Swish激活函数
    
    def forward(self, x, input ,tau=5):
        # batch * rank * systemS

        output = torch.zeros((x.shape[0],self.output_size,x.shape[2]+1),device=x.device)
        hidden_state = torch.zeros((x.shape[0],x.shape[1],x.shape[2]+1),device=x.device)
        T = x.shape[2]
        h_t = x[:,:,0:1]
        hidden_state[:,:,0:1] = h_t
        # ext_in = input[:,:,0:1]
        output[:,:,0:1] = torch.matmul(self.Wout.weight,h_t)+self.b_o
        direct_output = torch.matmul(self.Wout.weight,x)+self.b_o
        for t in range(T):
            if (t%tau==0) and (t>0):
                h_t = x[:,:,t-1:t]
            #ext_in = input[:,:,t:t+1]
            # print(ext_in.shape,self.W_in.shape,self.W_hh.shape,h_t.shape)
            h_t = torch.matmul(self.W_hh,self.activation(h_t)) + self.b_h #  + torch.matmul(self.W_in,ext_in)
            hidden_state[:,:,t+1:t+2] = h_t
            output[:,:,t+1:t+2] = torch.matmul(self.Wout.weight,h_t)+self.b_o # torch.matmul(self.W_out,h_t)+self.b_out
        return direct_output, output, hidden_state
    
    
class HierarchicalShallowPLRNN(nn.Module):
    def __init__(self, cfg, data,input):
        super().__init__()
        self.cfg = cfg
        self.device = cfg.device

        # 维度
        self.dh = cfg.hidden_size
        self.dx = cfg.dx
        self.dz = cfg.latent_size if cfg.latent_size is not None else self.dx
        # self.df = cfg.forcing_size if cfg.forcing_size is not None else self.dz
        self.data = data
        self.real_data = cfg.real_data
        self.interval = cfg.tf_interval
        self.infer_params = ParamsInference(cfg)
        self.infer_h = MLP_h(cfg.input_size, cfg.hidden_size, cfg.hidden_size, cfg.activation_func)
        self.dataset = cfg.dataset
        self.latent_step = self.vanilla_step
        self.decoder = nn.Linear(cfg.hidden_size,self.cfg.input_size)
        self.stimu = input #torch.zeros((1)).to(self.device)
        self.softplus = nn.Softplus()
        self.model_type='hier_PLRNN'
        self.cr_rnn = cr_RNN(input_size = cfg.hidden_size, 
                             hidden_size= cfg.hidden_size,
                             output_size = cfg.num_individual_params,
                             activation_func=cfg.activation_func,
                             cr_TF=cfg.cr_TF)
        
        self.rmax = 1
        self.r0 = self.rmax / 50.0  # as discussed in SM (rmax/r0 ~ 250-500)
        self.dataset = cfg.dataset
    def psi(self,x):
        return (self.r0 / self.rmax) * torch.log(1+torch.exp(x / self.r0))

    def phi(self,x):
        p = self.psi(x)
        return self.rmax * (p / (1.0 + p))
    
    # ----------------- 单步状态更新 -----------------
    def vanilla_step(self, x, A, W1, W2, h1, h2,u=None):
        """shPLRNN 的单步更新：
        z_{t+1} = A * z_t + W1 * ReLU(W2 * z_t + h2) + h1

        参数：
            x : (sys, B, dz, 1)
            A : (sys, B, dz, 1)
            W1: (sys, B, dz, dz)
            W2: (sys, B, dz, dz)
            h1: (sys, B, dz, 1)
            h2: (sys, B, dz, 1)
        返回：
            z_next: (sys, B, dz, 1)
        """
        batch = x.shape[1]
        system_size = x.shape[0]
        
        # print(x.shape)
        view_A_ = torch.permute(A.expand(batch,-1,-1,-1),(1,0,2,3)).reshape(system_size*batch,A.shape[1],A.shape[2])
        view_W1_ = torch.permute(W1.expand(batch,-1,-1,-1),(1,0,2,3)).reshape(system_size*batch,W1.shape[1],W1.shape[2])
        view_W2_ = torch.permute(W2.expand(batch,-1,-1,-1),(1,0,2,3)).reshape(system_size*batch,W2.shape[1],W2.shape[2])
        view_h1_ = torch.permute(h1.expand(batch,-1,-1,-1),(1,0,2,3)).reshape(system_size*batch,h1.shape[1],h1.shape[2])
        view_h2_ = torch.permute(h2.expand(batch,-1,-1,-1),(1,0,2,3)).reshape(system_size*batch,h2.shape[1],h2.shape[2])
        eye = torch.eye(view_W2_.size(1), device=view_W2_.device)
        view_W2_ = view_W2_*(1-eye)
        if self.dataset == 'continuous_attractor':
            x_ = x.view(system_size*batch,x.shape[2],1)
            if u is not None:
                view_u_ = u.view(system_size*batch,u.shape[2],1)
            forward_pred =self.phi(torch.bmm(view_W2_, x_) + view_u_)
            # print(forward_pred)
            x_ = 0.5*x_ + 0.5*forward_pred
            # x_
        else:
            x_ = x.view(system_size*batch,x.shape[2],1)
            pred_x = torch.bmm(view_W2_,F.relu(x_))+view_h2_
            # hidden = F.relu(pre)
            # nonlin = torch.bmm(view_W1_, hidden) + view_h1_
            #pred_x = torch.multiply(view_A_, x_) + nonlin
            
            x_ = x_ + 1.0/500 * pred_x
        return x_.view(-1,batch,x.shape[2],1)

    # ----------------- 前向传播 -----------------
    def forward(self, x, u=None):
        """前向传播。
        x_gt: (Sub, B, T, dx)，ground truth 观测序列
        subject: (B,) LongTensor，每个样本对应的 subject 索引
        返回：
            x_pred: (B, T, dx)
        """
        criterion = nn.MSELoss(reduction='sum')
        T = x.shape[2]
        # 将观测编码成 latent / forcing 信号
        p_, param_loss = self.infer_params(x) # p_:system*batch*dp
        # p = p_[:,0,:] # system * dp

        p_dynamics = torch.permute(p_,(1,2,0)) # batch * dp * system
        cr, cr_pred, cr_emb_pred = self.cr_rnn(p_dynamics,u,tau=self.cfg.cr_TF)


        p = torch.permute(cr_pred,(2,0,1))[:,0,:] # system * batch * dp
        # print(p.shape)
        A, W1, self.W2, h1, h2 = self.infer_params.obtain_params(p[:-1,:])

        # if self.with_cr_pred:
        param_loss = criterion(cr_pred[:, :, :-1],cr_pred[:, :, 1:])
        param_loss += criterion(cr_pred[:,:,:-1], cr[:,:,:])
        # loss = criterion(A[])
        # print(A.shape)
        z_pred = torch.zeros((x.shape[0],x.shape[1],self.dh,x.shape[2])).to(self.device)
        output = torch.zeros_like(x).to(self.device)
        mlp_reconstruction = torch.zeros_like(x).to(self.device)
        
        batch_size = x.shape[1]
        
        
        # z_h = torch.zeros_like(z_pred).to(self.device)
        
        # for batch in range(batch_size):
        z_h = torch.permute(self.infer_h(x[:,:,:,:]),(0,1,3,2))  # (system, batch, dz, T)
        
        z = z_h[:,:,:,0:1]
        # z_h[:,:,:,:]=h
        
        for t in range(T):
            if (t%self.interval == 0) and (t>0):
                z = z_h[:,:, :, t-1:t]
            z = self.vanilla_step(z, A, W1, self.W2, h1, h2,u)
            z_pred[:,:,:,t:t+1]=z
        
        if self.real_data:
            output = torch.permute(self.softplus(self.decoder(torch.permute(z_pred,(0,1,3,2)))),(0,1,3,2))
            mlp_reconstruction = torch.permute(self.softplus(self.decoder(torch.permute(z_h,(0,1,3,2)))),(0,1,3,2))
        else:
            if self.dataset == 'continuous_attractor':
                output = z_pred
                mlp_reconstruction = torch.permute(x,(0,1,3,2))
            else:
                output = torch.permute(self.decoder(torch.permute(z_pred,(0,1,3,2))),(0,1,3,2))
                mlp_reconstruction = torch.permute(self.decoder(torch.permute(z_h,(0,1,3,2))),(0,1,3,2))
        # print(output.shape,mlp_reconstruction.shape)
        loss = criterion(output[:,:,:,:-1],torch.permute(x,(0,1,3,2))[:,:,:,1:])
        loss+= criterion(mlp_reconstruction[:,:,:,:],torch.permute(x[:,:,:,:],(0,1,3,2)))
        loss+= param_loss
        return loss, param_loss, output, mlp_reconstruction, z_pred,z_h,p,p
    
    # def get_params_emb(self,x):
    #     p, A, W1, W2, h1, h2, param_loss = self.infer_params(x)
    #     return p
    # ----------------- 自由生成轨迹（可选，用于分析 attractor） -----------------
    @torch.no_grad()
    def generate_free_trajectory(self, init_x, T, subject):
        """从给定的初始观测 init_x 生成自由演化轨迹。
        init_x: (B, dx) 或 (dx,)
        T: 生成长度
        subject: (B,) 或 int
        返回：
            x_gen: (B, T, dx)
        """
        if isinstance(subject, int):
            subject = torch.full((init_x.shape[0],), subject, dtype=torch.long, device=self.device)
        else:
            subject = subject.to(self.device)

        if init_x.ndim == 1:
            init_x = init_x.unsqueeze(0)
        init_x = init_x.to(self.device)

        # 编码初始 latent
        z0 = self.encode(init_x.unsqueeze(1))[:, 0, :]  # (B, dz)

        # 获取参数
        A, W1, W2, h1, h2 = self.hierarchisation_scheme.get_parameters(subject)

        B = z0.shape[0]
        Z = torch.empty(T, B, self.dz, device=self.device)
        z = z0
        for t in range(T):
            z = self.latent_step(z, A, W1, W2, h1, h2)
            Z[t] = z
        Z = Z.permute(1, 0, 2)
        x_gen = self.decode(Z)
        return x_gen
