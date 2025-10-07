import torchvision
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

train_set = torchvision.datasets.CIFAR10(root="./dataset",train=True,transform=torchvision.transforms.ToTensor(),download=True)
test_set = torchvision.datasets.CIFAR10(root="./dataset",train=False,transform=torchvision.transforms.ToTensor(),download=True)

test_loader = DataLoader(dataset=test_set,batch_size=64,shuffle=True,num_workers=0,drop_last=True)

img,target = test_set[0]
print(img.shape)
print(target)

writer = SummaryWriter("p10")
for epoch in range(2):
    step = 0
    for imgs,targets in test_loader:
        writer.add_image(f"Epoch:{epoch}",imgs,targets)
        step = step + 1

writer.close()