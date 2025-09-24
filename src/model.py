import torch, torch.nn as nn

class TinyAE(nn.Module):
    def __init__(self, d=16, z=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d,8), nn.ReLU(), nn.Linear(8,z))
        self.dec = nn.Sequential(nn.Linear(z,8), nn.ReLU(), nn.Linear(8,d))
    def forward(self, x):
        z = self.enc(x)
        recon = self.dec(z)
        return recon
