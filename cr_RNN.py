import torch
from torch import nn
import numpy as np
import geotorch
import math
class cr_RNN(nn.Module):
    def __init__(self, input_size, hidden_size,output_size,activation_func='tanh' ,cr_TF=5):
        super(cr_RNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.W_rec = nn.Linear(self.hidden_size, self.hidden_size)
        
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        
        self.W_in = nn.Parameter(torch.empty((self.hidden_size, self.hidden_size)),requires_grad=True)
        nn.init.xavier_normal_(self.W_in, gain=1.0)
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.W_in)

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
        # print(self.tau)
        # output = torch.zeros((x.shape[0],x.shape[1],x.shape[2]+1),device=x.device)
        # T = x.shape[2]
        # # print('T:',T)
        # h_t = x[:,:,0:1]
        # output[:,:,0]=x[:,:,0]
        # for t in range(T):
        #     if (t%self.tau==0) and (t>0):
        #         h_t = x[:,:,t-1:t]
        #     h_t = torch.matmul(self.W_hh,self.activation(h_t)) + self.b_h   # torch.matmul(self.Wout.weight,)
        #     # print(h_t.shape,self.Wout.weight.shape,self.b_o.shape)
        #     self.Woutput = self.Wout.weight.unsqueeze(0).expand(x.shape[0],-1,-1) # batch * out * hidden
        #     print(self.Woutput.shape,h_t.shape,self.b_o.shape)
        #     output[:,:,t+1:t+2] = torch.bmm(self.Woutput,h_t) # +self.b_o
        #     # output[:,:,t+1:t+2] = torch.matmul(self.Wout,h_t)+self.b_out
        # return output
        # print('input shape:',input.shape)
        output = torch.zeros((x.shape[0],self.output_size,x.shape[2]+1),device=x.device)
        hidden_state = torch.zeros((x.shape[0],x.shape[1],x.shape[2]+1),device=x.device)
        T = x.shape[2]
        h_t = x[:,:,0:1]
        # print(x.shape,h_t.shape)
        hidden_state[:,:,0:1] = h_t
        # ext_in = input[:,:,0:1]
        output[:,:,0:1] = torch.matmul(self.Wout.weight,h_t)+self.b_o
        direct_output = torch.matmul(self.Wout.weight,x)+self.b_o
        for t in range(T):
            if (t%self.tau==0) and (t>0):
                h_t = x[:,:,t-1:t]
            #ext_in = input[:,:,t:t+1]
            # print(ext_in.shape,self.W_in.shape,self.W_hh.shape,h_t.shape)
            if input is not None:
                h_t = torch.matmul(self.W_hh,self.activation(h_t)) + self.b_h  + torch.matmul(self.W_in,input[:,:,t:t+1])
            else:
                h_t = torch.matmul(self.W_hh,self.activation(h_t)) + self.b_h
            hidden_state[:,:,t+1:t+2] = h_t
            output[:,:,t+1:t+2] = torch.matmul(self.Wout.weight,h_t)+self.b_o # torch.matmul(self.W_out,h_t)+self.b_out
        return direct_output, output, hidden_state
