"""COLA (Algorithm 1), neural InfoNCE critics, and signed IDI (Eq. 2)."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F


class Network(nn.Module):
    def __init__(self, smoke=False):
        super().__init__()
        if smoke:
            self.blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(3,8,3,padding=1),nn.ReLU()),
                nn.Sequential(nn.Conv2d(8,16,3,stride=2,padding=1),nn.ReLU()),
                nn.Sequential(nn.Conv2d(16,32,3,stride=2,padding=1),nn.ReLU())])
            width=32
        else:
            from torchvision.models import resnet18
            r=resnet18(weights=None)
            r.conv1=nn.Conv2d(3,64,3,stride=1,padding=1,bias=False)
            self.blocks=nn.ModuleList([nn.Sequential(r.conv1,r.bn1,r.relu),r.layer1,r.layer2,r.layer3,r.layer4])
            width=512
        self.width=width
        self.head=nn.Linear(width,10)

    def features(self,x):
        values=[]
        for block in self.blocks: x=block(x); values.append(x)
        return values

    def forward(self,x):
        return self.head(self.features(x)[-1].mean((2,3)))
