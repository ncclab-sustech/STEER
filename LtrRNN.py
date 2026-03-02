import torch
from torch import nn
import numpy as np
from methods import RationalQuadratic
import math
import geotorch
def trial_wise_matmul(A, B):
    # 使用 einsum 实现 (51, 64, 64) 与 (51, 100, 1, 64) 的矩阵乘法
    return torch.einsum('...ji,...nj->...nj', [A, B])
class LtrRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, rank, sampling_rate, ortho = False, dataset='Lorenz',activation_func='relu', device='cpu'):
        super(LtrRNN, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.rank = rank
        self.device = device
        self.dt = 1./sampling_rate

        self.ortho = ortho
        if activation_func == 'relu':
            self.activation = torch.relu
        elif activation_func == 'tanh':
            self.activation = torch.tanh
        else:
            self.activation = self.swish
        self.softplus = nn.Softplus()

        self.trial_ids = None
        self.kernel = RationalQuadratic(15, 0.1)
        self.covariance_matrix = None
        self.observation_bias = nn.Parameter(torch.ones(rank, device=self.device))

        self.b_h = nn.Parameter(torch.empty((hidden_size,1)),requires_grad=True)
        nn.init.xavier_normal_(self.b_h, gain=1.0)
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.b_h)


        self.row = nn.Linear(rank,hidden_size,bias=False) 
        self.column = nn.Linear(rank,hidden_size, bias=False)
        if self.ortho:
            geotorch.orthogonal(self.row, "weight")
            geotorch.orthogonal(self.column, "weight")

        self.time = None 
        self.u = 4e-4*torch.ones(1,1).to(device)
        self.W_in = nn.Linear(self.hidden_size, 1, bias=False)
        self.r0 = 1.0 / 250.0  # as discussed in SM (rmax/r0 ~ 250-500)
        self.dataset = dataset
        if self.dataset == 'continuous_attractor':
            self.decoder = nn.Identity(self.output_size,self.output_size) 
            self.ei_ratio = 0.8
            # self.ei_constraints=ei_constraints
            self.e_size = int(self.ei_ratio * hidden_size)
            self.i_size = hidden_size - self.e_size
            mask = np.tile([1]*self.e_size+[-1]*self.i_size, (hidden_size,1))
            self.dale_mask = torch.tensor(mask, dtype=torch.float32).to(self.device)
            # print(self.dale_mask)
        else:
            self.decoder = nn.Linear(self.hidden_size,self.output_size) 
        self.rmax = 1
        self.r0 = self.rmax / 50.0  # as discussed in SM (rmax/r0 ~ 250-500)


    def psi(self,x):
        return (self.r0 / self.rmax) * torch.log(1+torch.exp(x / self.r0))

    def phi(self,x):
        p = self.psi(x)
        return self.rmax * (p / (1.0 + p))
    
    def swish(self, x):
        return x * torch.sigmoid(x)

    def compute_W(self):
        if self.dataset == 'continuous_attractor':
            W = torch.abs(torch.einsum('ir,jr,kr->ijk', [
                self.time,
                self.row.weight,
                self.column.weight]))*self.dale_mask
            eye = torch.eye(W.size(1), device=W.device)
            W = W*(1-eye)
            # print('with_ei_mask')
        else:
            W = torch.einsum('ir,jr,kr->ijk', [ self.time,
                                                self.row.weight,
                                                self.column.weight])
        self.W = W.unsqueeze(0)  # 1 * system * hidden * hidden
    
    # def psi(self,x):
    #     x = torch.clamp(x, min=0, max=1)
    #     return (1.0 / 250) * torch.log(torch.exp(250*x)+1)
    # def phi(self,x):
    #     p = self.psi(x)
    #     # print(p)
    #     return 1.0 * (p / (1.0 + p + 1e-3))
    
    

    
    def set_time(self,time):
        self.time = time
        self.trial_ids = torch.tensor(np.arange(self.time.shape[0]),device=self.device)
        self.covariance_matrix = self.kernel(self.trial_ids.unsqueeze(-1) - self.trial_ids.unsqueeze(0)).to(self.device)
        self.compute_W()

    def construct_trial_weight(self):

        temp = self.time

        cov = torch.linalg.cholesky(self.covariance_matrix+10**-6*torch.eye(self.time.shape[0], device=self.device)).to(self.device)

        W_trial_smooth = cov @ (temp * ~torch.zeros(len(self.trial_ids), dtype=torch.bool).to(self.device).unsqueeze(1))

        return W_trial_smooth + self.observation_bias.unsqueeze(0)
    
    def get_components(self, observation=False):
        return [self.construct_trial_weight().T,
                self.row.weight.T,
                self.column.weight.T]

    def forward(self,x,u=None):
        # x shape: system * batch * dim * time_len
        # u shape: system * batch * dim * 1
        batch = x.shape[1]
        system_size = x.shape[0]
        # if u is not None:
        #     print(u.shape)
        view_W_ = torch.permute(self.W.expand(batch,-1,-1,-1),(1,0,2,3)).reshape(system_size*batch,self.hidden_size,self.hidden_size)
        x_ = x.view(system_size*batch,self.hidden_size,1)
        if u is not None:
            view_u_ = u.view(system_size*batch,self.hidden_size,1)
        if self.dataset == 'continuous_attractor':
            # forward_pred = torch.relu(torch.bmm(view_W_, x_) + view_u_)
            forward_pred =self.phi(torch.bmm(view_W_, x_) + view_u_)
            # print(forward_pred)
            x_ = 0.5*x_ + 0.5*forward_pred
            output = x_
        else:
            forward_pred = torch.bmm(view_W_, self.activation(x_)) + self.b_h
            x_ = x_ + self.dt * forward_pred   # (system * batch) * hidden * 1
            output = torch.permute(self.softplus(self.decoder(torch.permute(x_,(0,2,1)))),(0,2,1)) # (system * batch) * output_size * 1

        return output.view(-1,batch,self.output_size,1), x_.view(-1,batch,self.hidden_size,1)
