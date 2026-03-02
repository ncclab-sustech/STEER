import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
class MultiSubjectWindowDataset(Dataset):
    def __init__(self, data, seq_len):
        """data: Tensor, shape (S, T, dx)"""
        super().__init__()
        if not torch.is_tensor(data):
            data = torch.tensor(data, dtype=torch.float32)
        self.data = data
        self.seq_len = seq_len
        self.S, self.T, self.dx = data.shape

        # 预先生成所有 (subject, start_idx) 组合的索引
        # 如果数据很长，这里可以再加一个 subsample 步骤
        indices = []
        for s in range(self.S):
            for t0 in range(0, self.T - self.seq_len):
                indices.append((s, t0))
        self.indices = indices
        print(f"Created dataset with {len(self.indices)} windows from {self.S} subjects.")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        s, t0 = self.indices[idx]
        x = self.data[s, t0:t0+self.seq_len, :]  # (seq_len, dx)
        y = x.clone()
        subject = torch.tensor(s, dtype=torch.long)
        return x, y, subject