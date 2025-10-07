import torch
from torch import nn
from torch.nn import MaxPool2d
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision

dataset = torchvision.datasets.CIFAR10("../dataset",train=False,transform=torchvision.transforms.ToTensor(),
                                       download=True)

dataloader = DataLoader(dataset,batch_size=64)




class Max_Module(nn.Module):
    def __init__(self):
        super(Max_Module,self).__init__()
        self.maxpool1 = MaxPool2d(kernel_size=3,ceil_mode=True)
    def forward(self,x):
        x=self.maxpool1(x)
        return x

mod = Max_Module()

writer = SummaryWriter("../logs/max_pool")

step =0
for imgs,lables in dataloader:
    writer.add_image("input",imgs,step)
    output = mod(imgs)
    writer.add_image("output", output, step)
    step = step + 1
writer.close()