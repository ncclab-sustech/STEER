import torch
from torch import nn


import numpy as np
import scipy.io as sio
from tqdm.auto import tqdm
from methods import trial_wise_matmul
from cr_RNN import cr_RNN
from mlp import MLP, MLP_h
from DynamicalSystem import DynamicalSystem
from pytorch_tool.pytorchtools import EarlyStopping
from DataSample import Input_Data
from torch.utils.data import Dataset, DataLoader
import random
import os

class Longitudinal_Dynamics(nn.Module):
    def __init__(self, data, hidden_size, mlp_c_hidden_size, output_size, rank, sampling_rate,lr=0.005, predict_length=0, TF_interval=10,
                 stimu = None, original_space = False, real_data = False,ortho = False,
                 cr_TF=5,activation_func='tanh', load_parameter=False, checkpoint_path=None, dataset='Lorenz',with_cr_pred=True,with_abs=False,device='cpu'):
        super(Longitudinal_Dynamics, self).__init__()
        
        # self.predict_length = predict_length
        self.device = torch.device(device)
        if stimu is not None:
            self.stimu = stimu.to(self.device)
        else:
            self.stimu=None
        self.real_data = real_data
        self.original_space = original_space
        
        # data shape: system * batch * time_len * dim
        self.data = data
        self.hidden_size = hidden_size
        self.mlp_c_hidden_size = mlp_c_hidden_size
        self.output_size = output_size
        self.rank = rank
        self.sampling_rate = sampling_rate
        self.TF_interval = TF_interval
        self.ortho = ortho
        self.activation_func=activation_func
        self.with_cr_pred = with_cr_pred
        self.with_abs = with_abs

        self.lr = lr
        self.dataset = dataset
        self.model_type = 'STEER'
        self.model = DynamicalSystem(input_size=self.data.size(1), 
                                     hidden_size=self.hidden_size, 
                                     output_size=self.output_size, 
                                     rank=self.rank, 
                                     sampling_rate = self.sampling_rate, 
                                     TF_interval=self.TF_interval, 
                                     ortho=self.ortho, 
                                     original_space=self.original_space,
                                     real_data=self.real_data,
                                     activation_func=self.activation_func, 
                                     dataset=self.dataset,
                                     device=self.device)
        
        self.mlp_c = MLP(input_size=self.data.shape[3], 
                         len=self.data.shape[2], 
                         hidden_size=self.mlp_c_hidden_size, 
                         output_size=self.hidden_size,
                         activation_func=self.activation_func)
        
        self.mlp_h = MLP_h(input_size=self.data.shape[3], 
                           hidden_size=self.hidden_size, 
                           output_size=self.hidden_size,
                           activation_func=self.activation_func)
        
        self.cr_rnn = cr_RNN(input_size = self.hidden_size, 
                             hidden_size= self.hidden_size,
                             output_size = self.rank,
                             activation_func=self.activation_func,
                             cr_TF=cr_TF)


        # self.output_cnn 
        self.load_parameter = load_parameter
        self.checkpoint_path = checkpoint_path

        self.criterion_h = nn.MSELoss(reduction='sum')
        # self.criterion = nn.SmoothL1Loss(reduction='sum',beta=0.05)
        self.criterion = nn.MSELoss(reduction='sum')
        # self.criterion = nn.MSELoss(reduction='mean')
        # # 创建优化器
        # self.optim = torch.optim.Adam(all_parameters, lr=self.lr)
        self.losses = []
        self.loss_predict=None

        self.reconstructed_data = None  # 用于保存重构后的数据
        self.final_prediction = None #最后算出来的prediction
        self.reconstructed_list = []
        self.rnn_mp = None

    def forward(self,segment_data,u=None):

        cr_emb = torch.permute(self.mlp_c(segment_data),(1,2,0)) # system * batch * rank  -> batch * rank * system
        if self.original_space:
            h = torch.permute(segment_data,(0,1,3,2))  # system * batch * hidden * time
        else:
            if self.dataset == 'continuous_attractor':
                h = torch.permute(segment_data,(0,1,3,2))
            else:
                h = torch.permute(self.mlp_h(segment_data),(0,1,3,2))  # system * batch * time * hidden -> system * batch * hidden * time

        if cr_emb.shape[0] > 1:
            if self.with_cr_pred:
                cr_loss = self.criterion(cr_emb[:-1,:,:],cr_emb[1:,:,:]) # try to make all the batch have the same cr
            else:
                cr_loss = 0*self.criterion(cr_emb[:-1,:,:],cr_emb[1:,:,:]) # try to make all the batch have the same cr
        else:
            cr_loss = 0
        # print(u.shape)
        # cr_pred = self.cr_rnn(cr,self.stimu,tau=5)
        if u is not None and (self.dataset=='continuous_attractor'):
            cr, cr_pred, cr_emb_pred = self.cr_rnn(cr_emb,torch.permute(u,(1,3,2,0))[0],tau=100)
        else:
            cr, cr_pred, cr_emb_pred = self.cr_rnn(cr_emb,None,tau=100)

        # print(cr_pred.shape,cr.shape)
        if self.with_cr_pred:
            if self.with_abs:
                cr_loss += self.criterion(torch.abs(cr_pred[:, :, :-1]),torch.abs(cr_pred[:, :, 1:])) # 相邻的cr_pred error
                cr_loss += self.criterion(torch.abs(cr_pred[:,:,:-1]), torch.abs(cr[:,:,:])) # 预测的cr_pred与cr的error
                # cr_loss += self.criterion(torch.abs(cr[:,:,:-1]), torch.abs(cr[:,:,1:])) # 相邻的cr error
            else:
                cr_loss += self.criterion(cr_pred[:, :, :-1],cr_pred[:, :, 1:]) # 相邻的cr_pred error
                cr_loss += self.criterion(cr_pred[:,:,:-1], cr[:,:,:]) # 预测的cr_pred与cr的error
                # cr_loss += self.criterion(cr[:,:,:-1], cr[:,:,1:]) # 相邻的cr error

        # self.model.set_time(cr[0, :, :].T) 
        if self.with_cr_pred:
            self.model.set_time(cr_pred[0, :, :-1].T) 
        else:
            self.model.set_time(cr[0, :, :].T)
        data_estimate,h_,reconstruction = self.model(h,u)
        # print(data_estimate.shape,segment_data.shape,reconstruction.shape,h_.shape,h.shape)
        loss=0
        if self.original_space:
            loss = self.criterion(torch.permute(data_estimate, (0, 1, 3, 2))[:, :, :-1, :],segment_data[:, :, 1:, :])
        else:
            loss = self.criterion(h[:, :, :, 1:], h_[:, :, :, :-1])
            if self.dataset=='continuous_attractor':
                loss += self.criterion(torch.permute(data_estimate, (0, 1, 3, 2))[:, :, :-1, :],segment_data[:, :, 1:, :])
            else:
                loss += self.criterion(torch.permute(reconstruction, (0, 1, 3, 2)), segment_data)
                loss += self.criterion(torch.permute(data_estimate, (0, 1, 3, 2))[:, :, :-1, :],segment_data[:, :, 1:, :])
        
        return loss, cr_loss, data_estimate, reconstruction, h_, h, cr[0, :, :].T, cr_pred[0,:, :].T
    
    def swish(self, x):
        return x * torch.sigmoid(x)