import torch
from torch import nn
import geotorch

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
        system, batch, dim, time = x.shape
        x = x.reshape(system, batch, dim * time)
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.fc3(x)
        return x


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