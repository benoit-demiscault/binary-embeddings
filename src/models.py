import torch
import torch.nn as nn
from src.quantize import binarize_activations

class BinaryEncoder(nn.Module):
    def __init__(self, e_fp_dim=768, degree_of_freedom=512, z_binary_dim=1024):
        super().__init__()
        self.fc1 = nn.Linear(e_fp_dim, degree_of_freedom)
        self.act1 = nn.GELU()
        self.fc2 = nn.Linear(degree_of_freedom, z_binary_dim)
        self.bn = nn.BatchNorm1d(z_binary_dim)

    def forward(self, x):
        h = self.fc1(x)
        h = self.act1(h)
        h = self.fc2(h)
        h = self.bn(h)
        h = binarize_activations(h)

        return h


