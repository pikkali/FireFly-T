import numpy as np
import torch


def load_checkpoint(checkpoint_path, model=None, device="cpu"):
    """Load a PyTorch checkpoint file and optionally restore state_dict into model."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if model is not None:
        state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
        model.load_state_dict(state_dict)
        # Mark loaded quantizers as initialized so eval() does not overwrite trained scale factors
        for m in model.modules():
            if hasattr(m, "init_state"):
                m.init_state = getattr(m, "batch_init", 20) + 1
    return checkpoint


def print_model_info(model):
    """Print model architecture and parameter counts."""
    print("\nModel Architecture:")
    print(model)
    print("\nModel Parameters:")
    total_params = 0
    for name, param in model.named_parameters():
        param_count = param.numel()
        total_params += param_count
        print(f"{name}: {param.shape} ({param_count} parameters)")
    print(f"\nTotal Parameters: {total_params}")


def print_checkpoint_info(checkpoint):
    """Print top-level keys and tensor shapes in a checkpoint dictionary."""
    print("\nCheckpoint Keys:")
    for key in checkpoint.keys():
        print(f"- {key}")
    if "state_dict" in checkpoint:
        print("\nState Dict Layers:")
        for layer_name, tensor in checkpoint["state_dict"].items():
            print(f"- {layer_name}: {tensor.shape}")


def evaluate(model, test_loader, device):
    """Evaluate Top-1 classification accuracy (%) over test_loader."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total


def save_array_to_binary_file(array, path):
    """Save an int32 array with header [ndim, dim_0, ..., dim_{n-1}, data...] for SpinalHDL."""
    array = np.asarray(array, dtype=np.int32)
    ndims = np.array([array.ndim], dtype=np.int32)
    dims = np.array(array.shape, dtype=np.int32)
    data = array.flatten().astype(np.int32)
    with open(path, "wb") as f:
        f.write(ndims.tobytes())
        f.write(dims.tobytes())
        f.write(data.tobytes())


def export_quant_bnfused_conv2d(module, out_dir, prefix="", bias_qn=-128, bias_qp=127):
    """
    Export BN-fused quantized convolution weights (Ky, Kx, Co, Ci) and int8 biases to .bin.
    Canonicalizes negative learned step sizes `s < 0` by absorbing `sign(s)` into integer weights
    so that `w_hw * |s| == w_q * s` and downstream LIF thresholds `V_th / |s|` remain positive.
    """
    running_inv = module.gamma / torch.sqrt(module.running_var.data + module.eps)
    fused_weight = module.weight.data * running_inv.view(-1, 1, 1, 1)
    scale = module.weight_quantizer.s.data
    abs_scale = scale.abs().clamp(min=1e-6)
    sign_scale = torch.where(scale >= 0, torch.ones_like(scale), -torch.ones_like(scale))
    qn, qp = module.weight_quantizer.Qn, module.weight_quantizer.Qp
    if module.bias is not None:
        fused_bias = module.beta + (module.bias - module.running_mean) * running_inv
    else:
        fused_bias = module.beta - module.running_mean * running_inv
    if module.weight_quantizer.per_channel:
        sizes = fused_weight.size()
        fused_weight = fused_weight.contiguous().view(fused_weight.size()[0], -1)
        fused_weight = torch.transpose(fused_weight, 0, 1)
        alpha = torch.broadcast_to(scale, fused_weight.size())
        sgn = torch.broadcast_to(sign_scale, fused_weight.size())
        quant_weight = torch.round(torch.div(fused_weight, alpha).clamp(qn, qp))
        quant_weight = (quant_weight * sgn).clamp(qn, qp)
        quant_weight = torch.transpose(quant_weight, 0, 1).contiguous().view(sizes)
    else:
        quant_weight = torch.round(torch.div(fused_weight, scale).clamp(qn, qp))
        quant_weight = (quant_weight * sign_scale).clamp(qn, qp)
    quant_bias = torch.round(torch.div(fused_bias, abs_scale)).clamp(bias_qn, bias_qp)
    save_array_to_binary_file(
        quant_weight.permute(2, 3, 0, 1).data.cpu().numpy(),
        f"{out_dir}/{prefix}_weight.bin",
    )
    save_array_to_binary_file(quant_bias.cpu().data.numpy(), f"{out_dir}/{prefix}_bias.bin")


def export_lif_node(module, scale, qn, qp, out_dir, prefix=""):
    """Export quantized LIF neuron thresholds normalized by positive |scale| to .bin."""
    abs_scale = scale.abs().clamp(min=1e-6)
    threshold = torch.round(torch.div(module.threshold, abs_scale)).clamp(qn, qp)
    save_array_to_binary_file(threshold.cpu().data.numpy(), f"{out_dir}/{prefix}_thresh.bin")


def export_scale(scale, out_dir, name=""):
    """Export quantization / attention scale factors to .bin."""
    save_array_to_binary_file(scale.cpu().data.numpy(), f"{out_dir}/{name}.bin")
