import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.autograd import Function


class DsqQuantizer(nn.Module):
    def __init__(self, Qn, Qp, per_channel=True, alpha=0.4):
        super(DsqQuantizer, self).__init__()
        self.Qn = Qn
        self.Qp = Qp
        self.per_channel = per_channel
        self.alpha = alpha
        self.tanh_scale = 1 / (1 - alpha)
        self.tanh_k = math.log((self.tanh_scale + 1) / (self.tanh_scale - 1))

    def forward(self, input, scale):
        if self.per_channel:
            scale = scale.view(-1, *[1] * (input.dim() - 1))
        i_q = torch.div(input, scale)
        i_q = torch.clamp(i_q, self.Qn, self.Qp)
        i_q = i_q.floor() + (self.tanh_scale * torch.tanh(self.tanh_k * (i_q - i_q.floor() - 0.5))) * 0.5 + 0.5
        i_q = (i_q.round() - i_q).detach() + i_q
        i_q = i_q * scale

        return i_q


class DsqWeightQuantizer(nn.Module):
    def __init__(self, w_bits=4, symmetric=True, per_channel=True, out_channels=None, batch_init=20):
        super(DsqWeightQuantizer, self).__init__()
        assert(per_channel == False or out_channels is not None)
        self.w_bits = w_bits
        self.symmetric = symmetric
        self.batch_init = batch_init
        if self.symmetric:
            # signed weight/activation is quantized to [-2^(b-1), 2^(b-1)-1]
            self.Qn = - 2 ** (w_bits - 1)
            self.Qp = 2 ** (w_bits - 1) - 1
        else:
            # unsigned activation is quantized to [0, 2^b-1]
            self.Qn = 0
            self.Qp = 2 ** w_bits - 1
        self.per_channel = per_channel
        if per_channel:
            self.s = Parameter(torch.ones(out_channels), requires_grad=True)
        else:
            self.s = Parameter(torch.ones(1), requires_grad=True)
        self.dsq = DsqQuantizer(self.Qn, self.Qp, per_channel)
        self.init_state = 0

    def forward(self, weight):
        if not self.training:
            if self.init_state == 0:
                with torch.no_grad():
                    if self.per_channel:
                        weight_tmp = weight.detach().contiguous().view(weight.size()[0], -1)
                        self.s.data = torch.clamp(torch.mean(torch.abs(weight_tmp), dim=1) * 2 / self.Qp ** 0.5, 
                                                  min=torch.finfo(torch.float32).eps)
                    else:
                        self.s.data = torch.clamp(torch.mean(torch.abs(weight.detach())) * 2 / self.Qp ** 0.5, 
                                                  min=torch.finfo(torch.float32).eps).unsqueeze(0)
                    self.init_state += 1
        else:
            if self.init_state == 0:
                with torch.no_grad():
                    if self.per_channel:
                        weight_tmp = weight.detach().contiguous().view(weight.size()[0], -1)
                        self.s.data = torch.clamp(torch.mean(torch.abs(weight_tmp), dim=1) * 2 / self.Qp ** 0.5, 
                                                  min=torch.finfo(torch.float32).eps)
                    else:
                        self.s.data = torch.clamp(torch.mean(torch.abs(weight.detach())) * 2 / self.Qp ** 0.5, 
                                                  min=torch.finfo(torch.float32).eps).unsqueeze(0)
                    self.init_state += 1
            elif self.init_state < self.batch_init:
                with torch.no_grad():
                    if self.per_channel:
                        weight_tmp = weight.detach().contiguous().view(weight.size()[0], -1)
                        self.s.data = torch.clamp(0.9 * self.s.data + 0.1 * torch.mean(torch.abs(weight_tmp), dim=1) * 2 / self.Qp ** 0.5,
                                                  min=torch.finfo(torch.float32).eps)
                    else:
                        self.s.data = torch.clamp(0.9 * self.s.data + 0.1 * torch.mean(torch.abs(weight.detach())) * 2 / self.Qp ** 0.5,
                                                  min=torch.finfo(torch.float32).eps)
                    self.init_state += 1
            elif self.init_state == self.batch_init:
                self.init_state += 1

        if self.w_bits == 32:
            w_q = weight
        elif self.w_bits == 1:
            print('Binary quantization is not supported!')
            assert self.w_bits != 1
        else:
            w_q = self.dsq(weight, self.s)

        return w_q

class DsqActivationQuantizer(nn.Module):
    def __init__(self, a_bits=4, symmetric=True, batch_init=20):
        super(DsqActivationQuantizer, self).__init__()
        self.a_bits = a_bits
        self.symmetric = symmetric
        self.batch_init = batch_init
        if self.symmetric:
            # signed weight/activation is quantized to [-2^(b-1), 2^(b-1)-1]
            self.Qn = - 2 ** (self.a_bits - 1)
            self.Qp = 2 ** (self.a_bits - 1) - 1
        else:
            # unsigned activation is quantized to [0, 2^b-1]
            self.Qn = 0
            self.Qp = 2 ** self.a_bits - 1
        self.s = Parameter(torch.ones(1), requires_grad=True)
        self.dsq = DsqQuantizer(self.Qn, self.Qp, False)
        self.init_state = 0

    def forward(self, activation):
        if self.a_bits == 32:
            a_q = activation
        elif self.a_bits == 1:
            print('Binary quantization is not supported!')
            assert self.a_bits != 1
        else:
            if self.training and self.init_state == 0:
                with torch.no_grad():
                    self.s.data = torch.clamp(torch.mean(torch.abs(activation.detach())) * 2 / self.Qp ** 0.5,
                                              min=torch.finfo(torch.float32).eps).unsqueeze(0)
                    self.init_state += 1
            elif self.training and self.init_state < self.batch_init:
                with torch.no_grad():
                    self.s.data = torch.clamp(0.9 * self.s.data + 0.1 * torch.mean(torch.abs(activation.detach())) * 2 / self.Qp ** 0.5,
                                              min=torch.finfo(torch.float32).eps)
                    self.init_state += 1
            elif self.training and self.init_state == self.batch_init:
                self.init_state += 1
            a_q = self.dsq(activation, self.s)

        return a_q



class LsqQuantizer(nn.Module):
    def __init__(self, Qn, Qp, per_channel=True):
        super(LsqQuantizer, self).__init__()
        self.Qn = Qn
        self.Qp = Qp
        self.per_channel = per_channel

    @staticmethod
    def grad_scale(x, g):
        y = x
        y_grad = x * g
        return (y - y_grad).detach() + y_grad

    def forward(self, input, scale, g):
        scale = self.grad_scale(scale, g)
        if self.per_channel:
            scale = scale.view(-1, *[1] * (input.dim() - 1))
        i_q = torch.div(input, scale)
        i_q = (i_q.round() - i_q).detach() + i_q
        i_q = torch.clamp(i_q, self.Qn, self.Qp) * scale

        return i_q


class LsqWeightQuantizer(nn.Module):
    def __init__(self, w_bits=4, symmetric=True, per_channel=True, out_channels=None, batch_init=20):
        super(LsqWeightQuantizer, self).__init__()
        assert(per_channel == False or out_channels is not None)
        self.w_bits = w_bits
        self.symmetric = symmetric
        self.batch_init = batch_init
        if self.symmetric:
            # signed weight/activation is quantized to [-2^(b-1), 2^(b-1)-1]
            self.Qn = - 2 ** (w_bits - 1)
            self.Qp = 2 ** (w_bits - 1) - 1
        else:
            # unsigned activation is quantized to [0, 2^b-1]
            self.Qn = 0
            self.Qp = 2 ** w_bits - 1
        self.per_channel = per_channel
        if per_channel:
            self.s = Parameter(torch.ones(out_channels), requires_grad=True)
        else:
            self.s = Parameter(torch.ones(1), requires_grad=True)
        self.lsq = LsqQuantizer(self.Qn, self.Qp, per_channel)
        self.init_state = 0

    def forward(self, weight):
        if not self.training:
            if self.init_state == 0:
                with torch.no_grad():
                    if self.per_channel:
                        self.g = 1.0 / (weight.numel() / weight.size()[0] * self.Qp) ** 0.5
                        weight_tmp = weight.detach().contiguous().view(weight.size()[0], -1)
                        self.s.data = torch.clamp(torch.mean(torch.abs(weight_tmp), dim=1) * 2 / self.Qp ** 0.5, 
                                                  min=torch.finfo(torch.float32).eps)
                    else:
                        self.g = 1.0 / (weight.numel() * self.Qp) ** 0.5
                        self.s.data = torch.clamp(torch.mean(torch.abs(weight.detach())) * 2 / self.Qp ** 0.5, 
                                                  min=torch.finfo(torch.float32).eps).unsqueeze(0)
                    self.init_state += 1
        else:
            if self.init_state == 0:
                with torch.no_grad():
                    if self.per_channel:
                        self.g = 1.0 / (weight.numel() / weight.size()[0] * self.Qp) ** 0.5
                        weight_tmp = weight.detach().contiguous().view(weight.size()[0], -1)
                        self.s.data = torch.clamp(torch.mean(torch.abs(weight_tmp), dim=1) * 2 / self.Qp ** 0.5, 
                                                  min=torch.finfo(torch.float32).eps)
                    else:
                        self.g = 1.0 / (weight.numel() * self.Qp) ** 0.5
                        self.s.data = torch.clamp(torch.mean(torch.abs(weight.detach())) * 2 / self.Qp ** 0.5, 
                                                  min=torch.finfo(torch.float32).eps).unsqueeze(0)
                    self.init_state += 1
            elif self.init_state < self.batch_init:
                with torch.no_grad():
                    if self.per_channel:
                        weight_tmp = weight.detach().contiguous().view(weight.size()[0], -1)
                        self.s.data = torch.clamp(0.9 * self.s.data + 0.1 * torch.mean(torch.abs(weight_tmp), dim=1) * 2 / self.Qp ** 0.5,
                                                  min=torch.finfo(torch.float32).eps)
                    else:
                        self.s.data = torch.clamp(0.9 * self.s.data + 0.1 * torch.mean(torch.abs(weight.detach())) * 2 / self.Qp ** 0.5,
                                                  min=torch.finfo(torch.float32).eps)
                    self.init_state += 1
            elif self.init_state == self.batch_init:
                self.init_state += 1

        if self.w_bits == 32:
            w_q = weight
        elif self.w_bits == 1:
            print('Binary quantization is not supported!')
            assert self.w_bits != 1
        else:
            w_q = self.lsq(weight, self.s, self.g)

        return w_q


class LsqActivationQuantizer(nn.Module):
    def __init__(self, a_bits=4, symmetric=True, batch_init=20):
        super(LsqActivationQuantizer, self).__init__()
        self.a_bits = a_bits
        self.symmetric = symmetric
        self.batch_init = batch_init
        if self.symmetric:
            # signed weight/activation is quantized to [-2^(b-1), 2^(b-1)-1]
            self.Qn = - 2 ** (self.a_bits - 1)
            self.Qp = 2 ** (self.a_bits - 1) - 1
        else:
            # unsigned activation is quantized to [0, 2^b-1]
            self.Qn = 0
            self.Qp = 2 ** self.a_bits - 1
        self.s = Parameter(torch.ones(1), requires_grad=True)
        self.lsq = LsqQuantizer(self.Qn, self.Qp, False)
        self.init_state = 0

    def forward(self, activation):
        if self.a_bits == 32:
            a_q = activation
        elif self.a_bits == 1:
            print('Binary quantization is not supported!')
            assert self.a_bits != 1
        else:
            if self.init_state == 0:
                with torch.no_grad():
                    self.g = 1.0 / (activation.numel() * self.Qp) ** 0.5
                    self.s.data = torch.clamp(torch.mean(torch.abs(activation.detach())) * 2 / self.Qp ** 0.5,
                                              min=torch.finfo(torch.float32).eps).unsqueeze(0)
                    self.init_state += 1
            elif self.init_state < self.batch_init:
                with torch.no_grad():
                    self.s.data = torch.clamp(0.9 * self.s.data + 0.1 * torch.mean(torch.abs(activation.detach())) * 2 / self.Qp ** 0.5,
                                              min=torch.finfo(torch.float32).eps)
                    self.init_state += 1
            elif self.init_state == self.batch_init:
                self.init_state += 1
            a_q = self.lsq(activation, self.s, self.g)

        return a_q


class QuantConv2d(nn.Conv2d):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=False,
        padding_mode="zeros",
        w_bits=4,
        w_symmetric=True,
        w_per_channel=True,
        batch_init=20
    ):
        super(QuantConv2d, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            padding_mode,
        )
        self.weight_quantizer = DsqWeightQuantizer(
            w_bits=w_bits, 
            symmetric=w_symmetric, 
            per_channel=w_per_channel, 
            out_channels=out_channels, 
            batch_init=batch_init
        )
        # nn.init.kaiming_uniform_(self.weight)

    def forward(self, input):
        quant_weight = self.weight_quantizer(self.weight)

        output = F.conv2d(
            input,
            quant_weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )

        return output


class QuantBNFusedConv2d(QuantConv2d):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=False,
        padding_mode="zeros",
        eps=1e-5,
        momentum=0.1,
        w_bits=4,
        w_symmetric=True,
        w_per_channel=True,
        batch_init=20,
        qaft=False,
        quant_type="dsq",
    ):
        super(QuantBNFusedConv2d, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            padding_mode,
        )
        self.qaft = qaft
        self.eps = eps
        self.momentum = momentum
        self.gamma = Parameter(torch.ones(out_channels))
        self.beta = Parameter(torch.zeros(out_channels))
        self.register_buffer("running_mean", torch.zeros((out_channels), dtype=torch.float32))
        self.register_buffer("running_var", torch.ones((out_channels), dtype=torch.float32))
        q_cls = LsqWeightQuantizer if quant_type.lower() == "lsq" else DsqWeightQuantizer
        self.weight_quantizer = q_cls(
            w_bits=w_bits,
            symmetric=w_symmetric,
            per_channel=w_per_channel,
            out_channels=out_channels,
            batch_init=batch_init,
        )
        # nn.init.kaiming_uniform_(self.weight)

    def forward(self, input):
        if not self.qaft and self.training:
            output = F.conv2d(
                input,
                self.weight,
                self.bias,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
            )
            dims = [dim for dim in range(4) if dim != 1]
            batch_mean = torch.mean(output, dim=dims)
            batch_var = torch.var(output, dim=dims)

            batch_std = torch.sqrt(batch_var + self.eps)
            batch_inv = self.gamma / batch_std

            with torch.no_grad():
                if self.weight_quantizer.init_state == 0:
                    self.running_mean.copy_(batch_mean)
                    self.running_var.copy_(batch_var)
                else:
                    self.running_mean.mul_(1 - self.momentum).add_(self.momentum * batch_mean)
                    self.running_var.mul_(1 - self.momentum).add_(self.momentum * batch_var)

            running_std = torch.sqrt(self.running_var + self.eps)
            running_inv = self.gamma / running_std
            if self.bias is not None:
                fused_bias = self.beta + (self.bias - batch_mean) * batch_inv
            else:
                fused_bias = self.beta - batch_mean * batch_inv
        else:
            running_inv = self.gamma / torch.sqrt(self.running_var + self.eps)
            if self.bias is not None:
                fused_bias = self.beta + (self.bias - self.running_mean) * running_inv
            else:
                fused_bias = self.beta - self.running_mean * running_inv

        fused_weight = self.weight * running_inv.view(-1, 1, 1, 1)
        quant_weight = self.weight_quantizer(fused_weight)

        if not self.qaft and self.training:
            scale_weight = quant_weight * (running_std / batch_std).view(-1, 1, 1, 1)
            output = F.conv2d(
                input,
                scale_weight,
                fused_bias,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
            )
        else:
            output = F.conv2d(
                input,
                quant_weight,
                fused_bias,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
            )

        return output


class QuantAdd(nn.Module):
    def __init__(self, a_bits=4, a_symmetric=True, batch_init=20):
        super().__init__()
        self.residual_quantizer = DsqActivationQuantizer(
            a_bits=a_bits,
            symmetric=a_symmetric,
            batch_init=batch_init
        )

    def forward(self, x, y):
        quant_x = self.residual_quantizer(x)
        return quant_x + y


