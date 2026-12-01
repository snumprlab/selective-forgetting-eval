"""CIFAR-10 single-class COLA unlearning with original/retrain IDI references."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset,TensorDataset
from model import Network,cola,information_curve,idi


def pretrain(model,loader,epochs,device):
    opt=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=5e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    for epoch in range(epochs):
        model.train()
        for x,y in loader:
            loss=F.cross_entropy(model(x.to(device)),y.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        scheduler.step(); print(f'pretrain {epoch+1}/{epochs}')
    return model


@torch.no_grad()
def accuracy(model,loader,device):
    model.eval(); correct=count=0
    for x,y in loader:
        correct+=(model(x.to(device)).argmax(1).cpu()==y).sum().item(); count+=len(y)
    return correct/count if count else None
