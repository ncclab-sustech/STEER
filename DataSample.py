import os
from tkinter import Y
# from scipy.io import loadmat, savemat
import pandas as pd
import scipy.io as scio
import torch
import numpy as np
from torch.utils.data import Dataset
import random

class Input_Data(Dataset):
    def __init__(self, data,input = None, split_size=5 ,dataset ='Lorenz'):
        super().__init__()
        self.data = data
        self.input = input
        self.num_segments = split_size
        # print(self.data.shape[0]//self.num_segments)
        self.dataset = dataset
    def __len__(self):
        # return self.sample_size
        return self.data.shape[0]//self.num_segments

    def __getitem__(self, idx):
        """
        :X     : Batch x (Length+Tp+AR) x Dim
        :Ext_In: Batch x (Length+Tp) x Ext_Dim
        :return:
        """
        #print(idx)
        # print(self.data.shape)

        if self.dataset == 'continuous_attractor':
            data_list = [i for i in range(self.data.shape[0])]
            random.shuffle(data_list)
            segment_data = self.data[idx*self.num_segments:(idx+1)*self.num_segments, :, :, :]
            return segment_data, self.input[idx*self.num_segments:(idx+1)*self.num_segments].unsqueeze(1).unsqueeze(-1)
        else:
            data_list = [i for i in range(self.data.shape[1])]
            random.shuffle(data_list)
            segment_data = self.data[idx*self.num_segments:(idx+1)*self.num_segments, :, :, :] 
            # print(segment_data.shape)
        # if self.transform:
        #     segment_data = self.transform(segment_data)

            return segment_data, segment_data
# import os
# from tkinter import Y
# # from scipy.io import loadmat, savemat
# import pandas as pd
# import scipy.io as scio
# import torch
# import numpy as np
# from torch.utils.data import Dataset


# class Input_Data(Dataset):
#     def __init__(self, data):
#         super().__init__()
#         self.data = data
#         #print(self.data.shape[1])
#     def __len__(self):
#         # return self.sample_size
#         return self.data.shape[1]

#     def __getitem__(self, idx):
#         """
#         :X     : Batch x (Length+Tp+AR) x Dim
#         :Ext_In: Batch x (Length+Tp) x Ext_Dim
#         :return:
#         """
#         #print(idx)
#         # print(self.data.shape)
#         segment_data = self.data[:, idx, :, :] 

#         # if self.transform:
#         #     segment_data = self.transform(segment_data)

#         return segment_data  