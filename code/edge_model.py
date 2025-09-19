
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Type, Any, Callable, Union, List, Optional
def conv1x7(in_planes, out_planes, stride=1):
    "1x7 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=(1, 7), stride=(1, stride),
                     padding=(0, 3), bias=False)
from torch_geometric.nn import global_mean_pool as gmp






class BasicBlock2(nn.Module):
    def __init__(self, inplanes, planes, stride=1):
        super(BasicBlock2, self).__init__()
        self.conv1 = conv1x7(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv1x7(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        if inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, kernel_size=(1, 7), stride=(1, stride), padding=(0, 3), bias=False),
                nn.BatchNorm2d(planes))
        else:
            self.downsample = self.f
        self.stride = stride

    def f(self,x):
        return x

    def forward(self, x):
        residual = self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        # print('out:', out.shape)

        out = self.conv2(out)
        out = self.bn2(out)
        # print('out:', out.shape)

        # print('res:', residual.shape)

        out += residual
        out = self.relu(out)

        return out


class CNN_GCN_Net2(nn.Module):
    def __init__(
            self,
            block: Type[Union[BasicBlock2]],
            inplane: int = 1,
            num_classes:int = 3,
    ) -> None:
        super(CNN_GCN_Net2, self).__init__()
        self.inplane = inplane
        self.conv1 = nn.Conv2d(1, self.inplane, kernel_size=(2, 7), stride=(2, 2),
                               padding=(0, 3),
                               bias=False)

        self.bn1 = nn.BatchNorm2d(self.inplane)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(block, self.inplane, blocks=3, stride=1)
        self.layer2 = self._make_layer(block, self.inplane * 2, blocks=4, stride=2)
        self.layer3 = self._make_layer(block, self.inplane * 2, blocks=6, stride=2)
        self.layer4 = self._make_layer(block, self.inplane * 2, blocks=3, stride=2)

        self.conv2 = nn.Conv2d(self.inplane, 1, kernel_size=(1, 7), stride=(1, 1),
                               padding=(0, 0),
                               bias=False)


        self.avgpool1 = nn.AdaptiveAvgPool2d((16384, 1))


        self.initialize()
        self.avgpool2 = nn.AdaptiveAvgPool2d((16,32))
        self.bn2 = nn.BatchNorm2d(128)
        self.lin1 = nn.Linear(16384, num_classes)


    def initialize(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride):

        strides = [stride] + [1] * (blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.inplane, planes, stride))
            self.inplane = planes

        return nn.Sequential(*layers)

    def forward(self, x):
        x = x.float()
        # x = torch.unsqueeze(x,dim=1)
        # print(x.shape)
        input1 = x.repeat(1, x.size(2), 1, 1)
        input2 = torch.permute(input1, [0, 2, 1, 3])
        x = torch.stack((input1, input2), dim=3)
        x = torch.transpose(x, 1, 2).reshape(x.size(0), 1,-1, 500)
        x = self.conv1(x)

        x = self.bn1(x)
        # print('1:',x)


        x1 = self.relu(x)

        x2 = self.layer1(x1)
        x2 = self.layer2(x2)
        x2 = self.layer3(x2)
        x2 = self.layer4(x2)
        x2 = self.conv2(x2)
        x2 = self.avgpool1(x2)

        out = F.relu(x2)
        x3 = out.reshape(out.size(0),-1)

        x5 = self.lin1(x3)
        x5 = F.dropout(x5, p=0.2)

        return out, x5

def CNN_GCN2(**kwargs):
    model = CNN_GCN_Net2(BasicBlock2, **kwargs)
    return model






