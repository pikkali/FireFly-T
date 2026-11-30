import torch
import torch.nn as nn
from timm.models import register_model
from braincog.base.node.node import *
from braincog.base.connection.layer import *
from braincog.base.strategy.surrogate import *
from models.op import Add


class Add(nn.Module):
    def __init__(self):
        super(Add, self).__init__()

    def forward(self, x, y):
        return x + y


class MLP(nn.Module):
    def __init__(self, in_features, step=4, hidden_features=None, out_features=None):
        super().__init__()

        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1_lif = LIFNode(step=step, layer_by_layer=True)
        self.fc1_conv = nn.Conv2d(in_features, hidden_features, kernel_size=1, stride=1)
        self.fc1_bn = nn.BatchNorm2d(hidden_features)

        self.fc2_lif = LIFNode(step=step, layer_by_layer=True)
        self.fc2_conv = nn.Conv2d(hidden_features, out_features, kernel_size=1, stride=1)
        self.fc2_bn = nn.BatchNorm2d(out_features)

    def reset(self):
        for mod in self.modules():
            if hasattr(mod, 'n_reset'):
                mod.n_reset()

    def forward(self, x):
        self.reset()
        T, B, C, H, W = x.shape

        x = x.flatten(0, 1)
        x = self.fc1_lif(x)
        x = self.fc1_conv(x)
        x = self.fc1_bn(x)

        x = self.fc2_lif(x)
        x = self.fc2_conv(x)
        x = self.fc2_bn(x)
        x = x.reshape(T, B, C, H, W).contiguous()

        return x


class SSA(nn.Module):
    def __init__(self, dim, step=4, num_heads=8):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        self.scale = 0.125
        self.scaleQK = Parameter(torch.tensor(0.5), requires_grad=True)
        self.scaleQKV = Parameter(torch.tensor(0.5), requires_grad=True)
    
        self.proj_lif = LIFNode(step=step, layer_by_layer=True)

        self.q_conv = nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.q_bn = nn.BatchNorm2d(dim)
        self.q_lif = LIFNode(step=step, layer_by_layer=True)

        self.k_conv = nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.k_bn = nn.BatchNorm2d(dim)
        self.k_lif = LIFNode(step=step, layer_by_layer=True)

        self.v_conv = nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.v_bn = nn.BatchNorm2d(dim)
        self.v_lif = LIFNode(step=step, layer_by_layer=True)
    
        self.qk_lif = LIFNode(step=step, layer_by_layer=True)
        self.qkv_lif = LIFNode(step=step, layer_by_layer=True)
        self.qk_step = QGateGrad(alpha=2.)
        self.qkv_step = QGateGrad(alpha=2.)

        self.proj_conv = nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.proj_bn = nn.BatchNorm2d(dim)
    
    def reset(self):
        for mod in self.modules():
            if hasattr(mod, 'n_reset'):
                mod.n_reset()

    def forward(self, x):
        self.reset()
        T, B, C, H, W = x.shape

        x = x.flatten(0, 1)
        x = self.proj_lif(x)

        # Q -> (T * B, N, H * W, C // N)
        q = self.q_conv(x)  
        q = self.q_bn(q)
        q = self.q_lif(q)
        q = q.reshape(T * B, self.num_heads, C // self.num_heads, H * W).transpose(-2, -1).contiguous()

        # K -> (T * B, N, C // N, H * W)
        k = self.k_conv(x)
        k = self.k_bn(k)
        k= self.k_lif(k)
        k = k.reshape(T * B, self.num_heads, C // self.num_heads, H * W)

        # V -> (T * B, N, H * W. C // N)
        v = self.v_conv(x)
        v = self.v_bn(v)
        v = self.v_lif(v)
        v = v.reshape(T * B, self.num_heads, C // self.num_heads, H * W).transpose(-2, -1).contiguous()

        # SSA -> (T * B, C, H, W)




        x = q @ k
        x = self.qk_step.act_fun(x - self.scaleQK , alpha=self.qk_step.alpha)
        x = x @ v
        x = x * self.scale
        x = self.qkv_step.act_fun(x - self.scaleQKV, alpha=self.qkv_step.alpha)
        x = x.transpose(-2, -1).reshape(T * B, C, H, W).contiguous() 

        x = self.proj_conv(x)
        x = self.proj_bn(x)
        x = x.reshape(T, B, C, H, W)

        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, step=4, mlp_ratio=4.):
        super().__init__()

        self.attn = SSA(dim, step=step, num_heads=num_heads)
        self.add_attn = Add()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, step=step, hidden_features=mlp_hidden_dim)
        self.add_mlp = Add()

    def forward(self, x):
        x = self.add_attn(x, self.attn(x))
        x = self.add_mlp(x, self.mlp(x))

        return x


class SPS(nn.Module):
    def __init__(self, step=4, in_channels=3, embed_dims=512):
        super().__init__()

        self.proj_conv0 = nn.Conv2d(in_channels, embed_dims // 8, kernel_size=3, padding=1, bias=False)
        self.proj_bn0 = nn.BatchNorm2d(embed_dims // 8)
        self.proj_lif0 = LIFNode(step=step, layer_by_layer=True)
        
        self.proj_conv1 = nn.Conv2d(embed_dims // 8, embed_dims // 4, kernel_size=3, padding=1, bias=False) 
        self.proj_bn1 = nn.BatchNorm2d(embed_dims // 4)   
        self.proj_lif1 = LIFNode(step=step, layer_by_layer=True)

        self.proj_conv2 = nn.Conv2d(embed_dims // 4, embed_dims // 2, kernel_size=3, padding=1, bias=False)
        self.proj_bn2 = nn.BatchNorm2d(embed_dims // 2)
        self.proj_lif2 = LIFNode(step=step, layer_by_layer=True)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2)

        self.proj_conv3 = nn.Conv2d(embed_dims // 2, embed_dims, kernel_size=3, padding=1, bias=False)
        self.proj_bn3 = nn.BatchNorm2d(embed_dims)
        self.proj_lif3 = LIFNode(step=step, layer_by_layer=True)
        self.maxpool3 = nn.MaxPool2d(kernel_size=2)

        self.proj_conv4 = nn.Conv2d(embed_dims, embed_dims, kernel_size=3, padding=1, bias=False)
        self.proj_bn4 = nn.BatchNorm2d(embed_dims)

    def reset(self):
        for mod in self.modules():
            if hasattr(mod, 'n_reset'):
                mod.n_reset()

    def forward(self, x):
        self.reset()
        T, B, C, H, W = x.shape

        x = x.flatten(0, 1)
        x = self.proj_conv0(x)
        x = self.proj_bn0(x)
        x = self.proj_lif0(x)

        x = self.proj_conv1(x)
        x = self.proj_bn1(x)
        x = self.proj_lif1(x)
        
        x = self.proj_conv2(x)
        x = self.proj_bn2(x)
        x = self.proj_lif2(x)
        x = self.maxpool2(x)

        x = self.proj_conv3(x)
        x = self.proj_bn3(x)
        x = self.proj_lif3(x)
        x = self.maxpool3(x)

        x = self.proj_conv4(x)
        x = self.proj_bn4(x)
        x = x.reshape(T, B, -1, H // 4, W // 4)
       
        return x

@register_model
class BinarySpikingformerCifar10(nn.Module):
    def __init__(self, step=4, in_channels=3, num_classes=10,
                 embed_dims=256, num_heads=8, mlp_ratios=4, depths=4, **kwargs):
        super().__init__()

        self.step = step
        self.patch_embed = SPS(step=step, in_channels=in_channels, embed_dims=embed_dims)
        self.block = nn.ModuleList([Block(
            step=step, dim=embed_dims, num_heads=num_heads, mlp_ratio=mlp_ratios) for j in range(depths)])
        self.head = nn.Linear(embed_dims, num_classes)

    def forward(self, x):
        x = (x.unsqueeze(0)).repeat(self.step, 1, 1, 1, 1)
        x = self.patch_embed(x)
        for blk in self.block:
            x = blk(x)

        x = x.mean((0, 3, 4))
        x = self.head(x)

        return x


if __name__ == "__main__":
    x = torch.randn(2, 3, 32, 32).cuda()
    model = BinarySpikingformerCifar10().cuda()

    model.eval()
    x = model(x)
    print(x.shape)
