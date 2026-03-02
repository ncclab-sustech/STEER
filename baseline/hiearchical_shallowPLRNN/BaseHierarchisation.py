import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
# import geotorch

    
class BaseHierarchisation:
    def __init__(self, model, cfg, num_subjects):
        self.model = model
        self.num_subjects = num_subjects
        self.dh = model.dh
        self.dx = model.dx
        self.dz = model.dz
        self.df = model.df
        self.obs_model = cfg.obs_model
        self.learn_noise_cov = cfg.learn_noise_cov

    def init_parameters(self):
        # 噪声协方差（log sigma^2），形状 (S, 1, dx)
        self.model.noise_cov = nn.Parameter(
            torch.zeros(self.num_subjects, 1, self.dx, device=self.model.device),
            requires_grad=self.learn_noise_cov,
        )
        # 观测矩阵：z -> x
        if self.obs_model == "identity":
            # (dz, dx)，注意 encode 里会求其伪逆
            self.model.obs_matrix = nn.Parameter(
                torch.eye(self.dz, self.dx, device=self.model.device),
                requires_grad=False,
            )
        else:
            self.model.obs_matrix = nn.Parameter(
                torch.randn(self.dz, self.dx, device=self.model.device) * 0.1
            )

    def grouped_parameters(self):
        # 共享参数 & 个体参数（默认：观测矩阵共享，噪声协方差视为“个体”）
        return [self.model.obs_matrix], [self.model.noise_cov]

    def loss(self):
        # 如果以后要对层级参数加正则，可以在这里实现
        return torch.tensor(0.0, device=self.model.device)