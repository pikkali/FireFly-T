import torch
import torch.nn as nn
from functools import partial
from timm.models import register_model
from braincog.base.node.node import *
from braincog.base.strategy.surrogate import *
from braincog.base.encoder.encoder import *

@register_model
class CifarNet(nn.Module):
    def __init__(self, step=4, in_channels=3, num_classes=10, node_type=LIFNode, **kwargs):
        super().__init__()
        self.step = step
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.node = node_type
        if issubclass(self.node, BaseNode):
            self.node = partial(self.node, **kwargs, step=step)
    
        from braincog.model_zoo.base_module import BaseConvModule
        self.conv1 = BaseConvModule(in_channels, 32, kernel_size=3, stride=1, padding=1, node=self.node, layer_by_layer=True)
        self.conv1_rate = 0.
        self.conv2 = BaseConvModule(32, 256, kernel_size=3, stride=1, padding=1, node=self.node, layer_by_layer=True)
        self.conv2_rate = 0.
        self.conv3 = BaseConvModule(256, 256, kernel_size=3, stride=1, padding=1, node=self.node, layer_by_layer=True)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3_rate = 0.
        self.conv4 = BaseConvModule(256, 256, kernel_size=3, stride=1, padding=1, node=self.node, layer_by_layer=True)
        self.conv4_rate = 0.
        self.conv5 = BaseConvModule(256, 256, kernel_size=3, stride=1, padding=1, node=self.node, layer_by_layer=True)
        self.conv5_rate = 0.
        self.conv6 = BaseConvModule(256, 256, kernel_size=3, stride=1, padding=1, node=self.node, layer_by_layer=True)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv6_rate = 0.
        self.conv7 = BaseConvModule(256, 512, kernel_size=3, stride=1, padding=1, node=self.node, layer_by_layer=True)
        self.conv7_rate = 0.
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv8 = BaseConvModule(512, 1024, kernel_size=3, stride=1, padding=1, node=self.node, layer_by_layer=True)
        self.conv8_rate = 0.
        self.flatten1 = nn.Flatten()
        self.fc1 = nn.Linear(1024 * 4 * 4, num_classes)

    def reset(self):
        for mod in self.modules():
            if hasattr(mod, 'n_reset'):
                mod.n_reset()

    def forward(self, x):
        self.reset()
        x = (x.unsqueeze(0)).repeat(self.step, 1, 1, 1, 1)
        x = x.reshape(self.step * x.shape[1], x.shape[2], x.shape[3], x.shape[4])
        x = self.conv1(x)
        self.conv1_rate = 0.9 * self.conv1_rate + 0.1 * (x.eq(0.).float().mean())
        x = self.conv2(x)
        self.conv2_rate = 0.9 * self.conv2_rate + 0.1 * (x.eq(0.).float().mean())
        x = self.conv3(x)
        x = self.pool1(x)
        self.conv3_rate = 0.9 * self.conv3_rate + 0.1 * (x.eq(0.).float().mean())
        x = self.conv4(x)
        self.conv4_rate = 0.9 * self.conv4_rate + 0.1 * (x.eq(0.).float().mean())
        x = self.conv5(x)
        self.conv5_rate = 0.9 * self.conv5_rate + 0.1 * (x.eq(0.).float().mean())
        x = self.conv6(x)
        x = self.pool2(x)
        self.conv6_rate = 0.9 * self.conv6_rate + 0.1 * (x.eq(0.).float().mean())
        x = self.conv7(x)
        x = self.pool3(x)
        self.conv7_rate = 0.9 * self.conv7_rate + 0.1 * (x.eq(0.).float().mean())
        x = self.conv8(x)
        self.conv8_rate = 0.9 * self.conv8_rate + 0.1 * (x.eq(0.).float().mean())
        x = self.flatten1(x)
        x = self.fc1(x)
        x = rearrange(x, '(t b) c -> t b c', t=self.step).mean(0)

        return x


@register_model
class QuantCifarNet(nn.Module):
    """Quantized CIFAR-Net matching the 7 on-chip FPGA layers (conv2..conv8) in FireFly-T."""
    def __init__(self, step=4, in_channels=3, num_classes=10, node_type=LIFNode, **kwargs):
        super().__init__()
        from utils.quantizer import QuantBNFusedConv2d
        self.step = step
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.lif1 = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))

        self.conv2 = QuantBNFusedConv2d(32, 256, kernel_size=3, padding=1)
        self.lif2 = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))

        self.conv3 = QuantBNFusedConv2d(256, 256, kernel_size=3, padding=1)
        self.lif3 = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv4 = QuantBNFusedConv2d(256, 256, kernel_size=3, padding=1)
        self.lif4 = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))

        self.conv5 = QuantBNFusedConv2d(256, 256, kernel_size=3, padding=1)
        self.lif5 = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))

        self.conv6 = QuantBNFusedConv2d(256, 256, kernel_size=3, padding=1)
        self.lif6 = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv7 = QuantBNFusedConv2d(256, 512, kernel_size=3, padding=1)
        self.lif7 = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv8 = QuantBNFusedConv2d(512, 1024, kernel_size=3, padding=1)
        self.lif8 = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.flatten1 = nn.Flatten()
        self.fc1 = nn.Linear(1024 * 2 * 2, num_classes)

    def reset(self):
        for mod in self.modules():
            if hasattr(mod, 'n_reset'):
                mod.n_reset()

    def forward(self, x):
        self.reset()
        x = (x.unsqueeze(0)).repeat(self.step, 1, 1, 1, 1)
        x = x.reshape(self.step * x.shape[1], x.shape[2], x.shape[3], x.shape[4])
        x = self.lif1(self.bn1(self.conv1(x)))
        x = self.lif2(self.conv2(x))
        x = self.pool1(self.lif3(self.conv3(x)))
        x = self.lif4(self.conv4(x))
        x = self.lif5(self.conv5(x))
        x = self.pool2(self.lif6(self.conv6(x)))
        x = self.pool3(self.lif7(self.conv7(x)))
        x = self.pool4(self.lif8(self.conv8(x)))
        x = self.fc1(self.flatten1(x))
        x = rearrange(x, '(t b) c -> t b c', t=self.step).mean(0)
        return x


if __name__ == "__main__":
    x = torch.randn(2, 3, 32, 32).cuda()
    model = CifarNet().cuda()

    model.eval()
    x = model(x)
    print(x.shape)
