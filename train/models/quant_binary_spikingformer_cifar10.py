import torch
import torch.nn as nn
from timm.models import register_model
from braincog.base.node.node import *
from braincog.base.connection.layer import *
from braincog.base.strategy.surrogate import *
from utils.quantizer import *


class MLP(nn.Module):
    def __init__(self, in_features, step=4, hidden_features=None, out_features=None):
        super().__init__()

        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1_lif = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))
        self.fc1_conv = QuantBNFusedConv2d(in_features, hidden_features, kernel_size=1)
        self.fc1_rate = 0.
        self.fc1_thw_rate = 0.

        self.fc2_lif = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))
        self.fc2_conv = QuantBNFusedConv2d(hidden_features, out_features, kernel_size=1)
        self.fc2_rate = 0.
        self.fc2_thw_rate = 0.

    def reset(self):
        for mod in self.modules():
            if hasattr(mod, 'n_reset'):
                mod.n_reset()

    def forward(self, x):
        self.reset()
        T, B, C, H, W = x.shape

        x = x.flatten(0, 1)
        x = self.fc1_lif(x)
        self.fc1_rate = 0.9 * self.fc1_rate + 0.1 * (x.eq(0.).float().mean())
        self.fc1_thw_rate = 0.9 * self.fc1_thw_rate + 0.1 * (x.reshape(T, B, -1, H * W).eq(0.).float().mean(dim=(1, 2)))
        x = self.fc1_conv(x)

        x = self.fc2_lif(x)
        self.fc2_rate = 0.9 * self.fc2_rate + 0.1 * (x.eq(0.).float().sum() / x.numel())
        self.fc2_thw_rate = 0.9 * self.fc2_thw_rate + 0.1 * (x.reshape(T, B, -1, H * W).eq(0.).float().mean(dim=(1, 2)))
        x = self.fc2_conv(x)
        x = x.reshape(T, B, C, H, W).contiguous()

        return x


class SSA(nn.Module):
    def __init__(self, dim, step=4, num_heads=4):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        self.scaleQK = Parameter(torch.tensor(0.125))
        self.scaleQKV = Parameter(torch.tensor(0.125))
        self.deltaQK = Parameter(torch.tensor(0.5))
        self.deltaQKV = Parameter(torch.tensor(0.5))

        self.proj_lif = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))
        self.proj_rate = 0.
        self.proj_thw_rate = 0.

        self.q_conv = QuantBNFusedConv2d(dim, dim, kernel_size=1)
        self.q_lif = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))
        self.q_rate = 0.
        self.q_thw_rate = 0.

        self.k_conv = QuantBNFusedConv2d(dim, dim, kernel_size=1)
        self.k_lif = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))
        self.k_rate = 0.
        self.k_thw_rate = 0.

        self.v_conv = QuantBNFusedConv2d(dim, dim, kernel_size=1)
        self.v_lif = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))
        self.v_rate = 0.
        self.v_thw_rate = 0.
    
        self.qk_step = SigmoidGrad(alpha=4.)
        self.qk_rate = 0.
        self.qk_thw_rate = 0.
        self.qkv_step = SigmoidGrad(alpha=4.)
        self.qkv_rate = 0.
        self.qkv_thw_rate = 0.

        self.proj_conv = QuantBNFusedConv2d(dim, dim, kernel_size=1)
    
    def reset(self):
        for mod in self.modules():
            if hasattr(mod, 'n_reset'):
                mod.n_reset()

    def forward(self, x):
        self.reset()
        T, B, C, H, W = x.shape

        x = x.flatten(0, 1)
        x = self.proj_lif(x)
        self.proj_rate = 0.9 * self.proj_rate + 0.1 * (x.eq(0.).float().mean())
        self.proj_thw_rate = 0.9 * self.proj_thw_rate + 0.1 * (x.reshape(T, B, C, H * W).eq(0.).float().mean(dim=(1, 2)))

        # Q -> (T * B, N, H * W, C // N)
        q = self.q_conv(x)  
        q = self.q_lif(q)
        self.q_rate = 0.9 * self.q_rate + 0.1 * (q.eq(0.).float().mean())
        self.q_thw_rate = 0.9 * self.q_thw_rate + 0.1 * (q.reshape(T, B, C, H * W).eq(0.).float().mean(dim=(1, 2)))
        q = q.reshape(T * B, self.num_heads, C // self.num_heads, H * W).transpose(-2, -1).contiguous()

        # K -> (T * B, N, C // N, H * W)
        k = self.k_conv(x)
        k= self.k_lif(k)
        self.k_rate = 0.9 * self.k_rate + 0.1 * (k.eq(0.).float().mean())
        self.k_thw_rate = 0.9 * self.k_thw_rate + 0.1 * (k.reshape(T, B, C, H * W).eq(0.).float().mean(dim=(1, 2)))
        k = k.reshape(T * B, self.num_heads, C // self.num_heads, H * W)

        # V -> (T * B, N, H * W. C // N)
        v = self.v_conv(x)
        v = self.v_lif(v)
        self.v_rate = 0.9 * self.v_rate + 0.1 * (v.eq(0.).float().mean())
        self.v_thw_rate = 0.9 * self.v_thw_rate + 0.1 * (v.reshape(T, B, C, H * W).eq(0.).float().mean(dim=(1, 2)))
        v = v.reshape(T * B, self.num_heads, C // self.num_heads, H * W).transpose(-2, -1).contiguous()

        # SSA -> (T * B, C, H, W)
        x = (q @ k) * self.scaleQK
        x = self.qk_step.act_fun(x - self.deltaQK, alpha=4.)
        self.qk_rate = 0.9 * self.qk_rate + 0.1 * (x.eq(0.).float().mean())
        # T * B, N, H * W, H * W
        self.qk_thw_rate = 0.9 * self.qk_thw_rate + 0.1 * (x.reshape(T, -1, H * W, H * W).transpose(-2, -1).eq(0.).float().mean(dim=(1, 2)))

        x = (x @ v) * self.scaleQKV
        x = self.qkv_step.act_fun(x - self.deltaQKV, alpha=4.)
        self.qkv_rate = 0.9 * self.qkv_rate + 0.1 * (x.eq(0.).float().mean())
        self.qkv_thw_rate = 0.9 * self.qkv_thw_rate + 0.1 * (x.transpose(-2, -1).reshape(T, B, C, H * W).eq(0.).float().mean(dim=(1, 2)))
        x = x.transpose(-2, -1).reshape(T * B, C, H, W).contiguous() 

        x = self.proj_conv(x)
        x = x.reshape(T, B, C, H, W)

        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, step=4, mlp_ratio=4.):
        super().__init__()

        self.attn = SSA(dim, step=step, num_heads=num_heads)
        self.add_attn = QuantAdd()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, step=step, hidden_features=mlp_hidden_dim)
        self.add_mlp = QuantAdd()

    def forward(self, x):
        x = self.add_attn(x, self.attn(x))
        x = self.add_mlp(x, self.mlp(x))

        return x


class SPS(nn.Module):
    def __init__(self, step=4, in_channels=3, embed_dims=256, base_channels=None):
        super().__init__()
        c0 = base_channels if base_channels is not None else embed_dims // 8
        c1 = c0 * 2
        c2 = c0 * 4
        c3 = c0 * 8

        self.proj_conv0 = nn.Conv2d(in_channels, c0, kernel_size=3, padding=1, bias=False)
        self.proj_bn0 = nn.BatchNorm2d(c0)
        self.proj_lif0 = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))
        self.proj_rate0 = 0.
        self.proj_thw_rate0 = 0.

        self.proj_conv1 = QuantBNFusedConv2d(c0, c1, kernel_size=3, padding=1)
        self.proj_lif1 = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))
        self.proj_rate1 = 0.
        self.proj_thw_rate1 = 0.

        self.proj_conv2 = QuantBNFusedConv2d(c1, c2, kernel_size=3, padding=1)
        self.proj_lif2 = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))
        self.maxpool2 = nn.MaxPool2d(kernel_size=2)
        self.proj_rate2 = 0.
        self.proj_thw_rate2 = 0.

        self.proj_conv3 = QuantBNFusedConv2d(c2, c3, kernel_size=3, padding=1)
        self.proj_lif3 = LIFNode(step=step, layer_by_layer=True, act_fun=SigmoidGrad(alpha=4.))
        self.maxpool3 = nn.MaxPool2d(kernel_size=2)
        self.proj_rate3 = 0.
        self.proj_thw_rate3 = 0.

        self.proj_conv4 = QuantBNFusedConv2d(c3, embed_dims, kernel_size=3, padding=1)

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
        self.proj_rate0 = 0.9 * self.proj_rate0 + 0.1 * (x.eq(0.).float().mean())
        self.proj_thw_rate0 = 0.9 * self.proj_thw_rate0 + 0.1 * (x.reshape(T, B, -1, H * W).eq(0.).float().mean(dim=(1, 2)))

        x = self.proj_conv1(x)
        x = self.proj_lif1(x)
        self.proj_rate1 = 0.9 * self.proj_rate1 + 0.1 * (x.eq(0.).float().mean())
        self.proj_thw_rate1 = 0.9 * self.proj_thw_rate1 + 0.1 * (x.reshape(T, B, -1, H * W).eq(0.).float().mean(dim=(1, 2)))
        
        x = self.proj_conv2(x)
        x = self.proj_lif2(x)
        x = self.maxpool2(x)
        self.proj_rate2 = 0.9 * self.proj_rate2 + 0.1 * (x.eq(0.).float().mean())
        self.proj_thw_rate2 = 0.9 * self.proj_thw_rate2 + 0.1 * (x.reshape(T, B, -1, (H // 2) * (W // 2)).eq(0.).float().mean(dim=(1, 2)))

        x = self.proj_conv3(x)
        x = self.proj_lif3(x)
        x = self.maxpool3(x)
        self.proj_rate3 = 0.9 * self.proj_rate3 + 0.1 * (x.eq(0.).float().mean())
        self.proj_thw_rate3 = 0.9 * self.proj_thw_rate3 + 0.1 * (x.reshape(T, B, -1, (H // 4) * (W // 4)).eq(0.).float().mean(dim=(1, 2)))

        x = self.proj_conv4(x)
        x = x.reshape(T, B, -1, H // 4, W // 4)
       
        return x

@register_model
class QuantBinarySpikingformerCifar10(nn.Module):
    def __init__(self, step=4, in_channels=3, num_classes=10,
                 embed_dims=256, num_heads=4, mlp_ratios=4, depths=4,
                 base_channels=None, **kwargs):
        super().__init__()

        self.step = step
        self.patch_embed = SPS(step=step, in_channels=in_channels,
                               embed_dims=embed_dims, base_channels=base_channels)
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


@register_model
class QuantBinarySpikingformerCifar100(QuantBinarySpikingformerCifar10):
    """Spikingformer-2-512 quantized variant for CIFAR-100 (3->32->64->128->256->512 SPS, Table VI)."""
    def __init__(self, step=4, in_channels=3, num_classes=100,
                 embed_dims=512, num_heads=8, mlp_ratios=4, depths=2, **kwargs):
        super().__init__(
            step=step, in_channels=in_channels, num_classes=num_classes,
            embed_dims=embed_dims, num_heads=num_heads, mlp_ratios=mlp_ratios,
            depths=depths, base_channels=32, **kwargs,
        )


if __name__ == "__main__":
    x = torch.randn(2, 3, 32, 32).cuda()
    model = QuantBinarySpikingformerCifar10().cuda()

    model.eval()
    x = model(x)
    print(x.shape)

