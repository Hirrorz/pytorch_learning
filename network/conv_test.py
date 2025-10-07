from torch import nn
from torch.nn import Conv2d
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import torchvision
import torch
dataset = torchvision.datasets.CIFAR10("../dataset",train=False,transform=torchvision.transforms.ToTensor(),
                                       download=True)

dataloader = DataLoader(dataset,batch_size=64)
#https://docs.pytorch.org/docs/stable/nn.html#convolution-layers
class Conv_Module(nn.Module):
    def __init__(self):
        super(Conv_Module,self).__init__()
        self.conv1 = Conv2d(in_channels=3,out_channels=6,kernel_size=3,stride=1,padding=0)
    def forward(self,x):
        x=self.conv1(x)

mod = Conv_Module()

step = 0
writer = SummaryWriter("../data")
for imgs,targets in dataloader:
    output = mod(imgs)
    print(imgs.shape)
    print(output.shape)
    torch.reshape(output,(-1,3,30,30))

    writer.add_image("input",imgs,step)
    step = step + 1
