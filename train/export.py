import argparse
import os
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from models.quant_binary_spikingformer_cifar10 import (
    QuantBinarySpikingformerCifar10,
    QuantBinarySpikingformerCifar100,
)
from models.quant_binary_spikingformer_imagenet import QuantBinarySpikingformerImageNet
from models.cifarnet import QuantCifarNet
from utils.common import (
    evaluate,
    export_lif_node,
    export_quant_bnfused_conv2d,
    export_scale,
    load_checkpoint,
    save_array_to_binary_file,
)


def export_spikingformer(model, export_dir, qn=-128, qp=127):
    os.makedirs(export_dir, exist_ok=True)
    eq_delta_qk = []
    eq_delta_qkv = []
    res_scales = []

    # SPS convolutional stem
    export_prefix = "sps"
    sps_stages = [
        (model.patch_embed.proj_conv1, model.patch_embed.proj_lif1),
        (model.patch_embed.proj_conv2, model.patch_embed.proj_lif2),
        (model.patch_embed.proj_conv3, model.patch_embed.proj_lif3),
        (model.patch_embed.proj_conv4, model.block[0].attn.proj_lif),
    ]
    for idx, (conv, lif) in enumerate(sps_stages):
        prefix = f"{export_prefix}_conv_{idx}"
        export_quant_bnfused_conv2d(conv, export_dir, prefix=prefix)
        export_lif_node(lif, conv.weight_quantizer.s.data, qn, qp, export_dir, prefix=prefix)

    # SSA encoder blocks
    export_prefix = "ssa"
    for i, block in enumerate(model.block):
        if i != 0:
            prev_conv = model.block[i - 1].mlp.fc2_conv
            export_lif_node(
                block.attn.proj_lif, prev_conv.weight_quantizer.s.data,
                qn, qp, export_dir, prefix=f"{export_prefix}_{i - 1}_mlp_conv_1",
            )
        # Attention Q/K/V projections
        for tag, conv, lif in [
            ("q", block.attn.q_conv, block.attn.q_lif),
            ("k", block.attn.k_conv, block.attn.k_lif),
            ("v", block.attn.v_conv, block.attn.v_lif),
        ]:
            prefix = f"{export_prefix}_{i}_attn_{tag}"
            export_quant_bnfused_conv2d(conv, export_dir, prefix=prefix)
            export_lif_node(lif, conv.weight_quantizer.s.data, qn, qp, export_dir, prefix=prefix)

        for name, val in [
            ("deltaQK", block.attn.deltaQK),
            ("scaleQK", block.attn.scaleQK),
            ("deltaQKV", block.attn.deltaQKV),
            ("scaleQKV", block.attn.scaleQKV),
        ]:
            export_scale(val, export_dir, name=f"{export_prefix}_{i}_attn_{name}")

        sk = block.attn.scaleQK.data
        sk_safe = torch.where(sk.abs() < 1e-6, torch.full_like(sk, 1e-6), sk)
        skv = block.attn.scaleQKV.data
        skv_safe = torch.where(skv.abs() < 1e-6, torch.full_like(skv, 1e-6), skv)
        dqk = int(torch.round(block.attn.deltaQK.data / sk_safe).clamp(1, 15).item())
        dqkv = int(torch.round(block.attn.deltaQKV.data / skv_safe).clamp(1, 15).item())
        eq_delta_qk.append(dqk)
        eq_delta_qkv.append(dqkv)

        export_quant_bnfused_conv2d(block.attn.proj_conv, export_dir, prefix=f"{export_prefix}_{i}_attn_conv")
        export_lif_node(
            block.mlp.fc1_lif, block.attn.proj_conv.weight_quantizer.s.data,
            qn, qp, export_dir, prefix=f"{export_prefix}_{i}_attn_conv",
        )
        export_scale(block.add_attn.residual_quantizer.s.data, export_dir, name=f"{export_prefix}_{i}_attn_scaleRes")
        attn_res_s = int(torch.round(
            (block.add_attn.residual_quantizer.s.data.abs().mean() / block.attn.proj_conv.weight_quantizer.s.data.abs().mean().clamp(min=1e-6)) * 16.0
        ).clamp(1, 15).item())
        res_scales.append(attn_res_s)

        # MLP
        export_quant_bnfused_conv2d(block.mlp.fc1_conv, export_dir, prefix=f"{export_prefix}_{i}_mlp_conv_0")
        export_lif_node(
            block.mlp.fc2_lif, block.mlp.fc1_conv.weight_quantizer.s.data,
            qn, qp, export_dir, prefix=f"{export_prefix}_{i}_mlp_conv_0",
        )
        export_quant_bnfused_conv2d(block.mlp.fc2_conv, export_dir, prefix=f"{export_prefix}_{i}_mlp_conv_1")
        export_scale(block.add_mlp.residual_quantizer.s.data, export_dir, name=f"{export_prefix}_{i}_mlp_scaleRes")
        mlp_res_s = int(torch.round(
            (block.add_mlp.residual_quantizer.s.data.abs().mean() / block.mlp.fc2_conv.weight_quantizer.s.data.abs().mean().clamp(min=1e-6)) * 16.0
        ).clamp(1, 15).item())
        res_scales.append(mlp_res_s)

    # Export equalized integer attention thresholds & Q4 residual scales consumed by FireFly-T RTL
    save_array_to_binary_file(eq_delta_qk, f"{export_dir}/ssa_attn_equalized_deltaQK.bin")
    save_array_to_binary_file(eq_delta_qkv, f"{export_dir}/ssa_attn_equalized_deltaQKV.bin")
    save_array_to_binary_file(res_scales, f"{export_dir}/ssa_residual_scale.bin")


def export_cifarnet(model, export_dir, qn=-128, qp=127):
    os.makedirs(export_dir, exist_ok=True)
    stages = [
        (model.conv2, model.lif2),
        (model.conv3, model.lif3),
        (model.conv4, model.lif4),
        (model.conv5, model.lif5),
        (model.conv6, model.lif6),
        (model.conv7, model.lif7),
        (model.conv8, model.lif8),
    ]
    for idx, (conv, lif) in enumerate(stages):
        prefix = f"conv_{idx}"
        export_quant_bnfused_conv2d(conv, export_dir, prefix=prefix)
        export_lif_node(lif, conv.weight_quantizer.s.data, qn, qp, export_dir, prefix=prefix)


def export_input_spike(model, test_loader, export_dir, model_type, device, num_samples=4):
    """Capture real test images' stem spike feature maps as (N, H, W, T, C) int32 binary."""
    captured = []
    if model_type == "cifarnet":
        target_mod = model.lif1
    elif model_type == "imagenet":
        target_mod = model.patch_embed.maxpool0
    else:
        target_mod = model.patch_embed.proj_lif0
    handle = target_mod.register_forward_hook(lambda m, inp, out: captured.append(out.detach().cpu()))
    model.eval()
    with torch.no_grad():
        images, _ = next(iter(test_loader))
        n = min(num_samples, images.shape[0])
        _ = model(images[:n].to(device))
    handle.remove()
    if captured:
        # Shape from BrainCog layer-by-layer LIF: (T * B, C, H, W) -> (B, H, W, T, C)
        spk = captured[0]
        t_step = model.step
        _, c, h, w = spk.shape
        b = spk.shape[0] // t_step
        spk = spk.reshape(t_step, b, c, h, w).permute(1, 3, 4, 0, 2).contiguous()
        arr = (spk > 0).int().numpy()
        save_array_to_binary_file(arr, f"{export_dir}/input_spike.bin")
        print(f"Exported real input spike map {arr.shape} (sparsity={(arr == 0).mean() * 100:.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export quantized FireFly-T model parameters to binary files")
    parser.add_argument("--model", choices=["cifar10", "cifar100", "imagenet", "cifarnet"], default="cifar10",
                        help="Quantized FireFly-T model variant to export")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to the trained model checkpoint (.pth.tar)")
    parser.add_argument("--export-dir", type=str, default="./param/exported",
                        help="Directory to save exported .bin parameter files")
    parser.add_argument("--data-dir", type=str, default="./datasets",
                        help="Dataset root directory (used when --eval or --export-input is set)")
    parser.add_argument("--eval", action="store_true",
                        help="Evaluate accuracy on test set before exporting")
    parser.add_argument("--export-input", action="store_true",
                        help="Export real test image spike maps (input_spike.bin) for RTL simulation")
    parser.add_argument("--num-samples", type=int, default=4,
                        help="Number of real test images to export into input_spike.bin (default: 4)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run on")
    args = parser.parse_args()

    if args.model == "cifar10":
        model = QuantBinarySpikingformerCifar10().to(args.device)
    elif args.model == "cifar100":
        model = QuantBinarySpikingformerCifar100().to(args.device)
    elif args.model == "cifarnet":
        model = QuantCifarNet().to(args.device)
    else:
        model = QuantBinarySpikingformerImageNet().to(args.device)

    load_checkpoint(args.checkpoint, model=model, device=args.device)

    test_loader = None
    if (args.eval or args.export_input) and args.model in ("cifar10", "cifarnet"):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        test_dataset = torchvision.datasets.CIFAR10(
            root=args.data_dir, train=False, transform=transform, download=True
        )
        test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4)
        if args.eval:
            accuracy = evaluate(model, test_loader, device=args.device)
            print(f"Model Accuracy on CIFAR-10 Test Set: {accuracy:.2f}%")
    elif (args.eval or args.export_input) and args.model == "cifar100":
        # Match BrainCog's build_transform normalization for 32x32 CIFAR datasets
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        test_dataset = torchvision.datasets.CIFAR100(
            root=args.data_dir, train=False, transform=transform, download=True
        )
        test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4)
        if args.eval:
            accuracy = evaluate(model, test_loader, device=args.device)
            print(f"Model Accuracy on CIFAR-100 Test Set: {accuracy:.2f}%")
    elif (args.eval or args.export_input) and args.model == "imagenet":
        val_dir = os.path.join(args.data_dir, "val")
        if not os.path.isdir(val_dir):
            val_dir = args.data_dir
        transform = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        test_dataset = torchvision.datasets.ImageFolder(root=val_dir, transform=transform)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
        if args.eval:
            accuracy = evaluate(model, test_loader, device=args.device)
            print(f"Model Accuracy on ImageNet Val Set: {accuracy:.2f}%")

    if args.model == "cifarnet":
        export_cifarnet(model, args.export_dir)
    else:
        export_spikingformer(model, args.export_dir)

    if test_loader is not None and (args.eval or args.export_input):
        export_input_spike(
            model, test_loader, args.export_dir, args.model, args.device,
            num_samples=args.num_samples,
        )
    print(f"Exported quantized parameters to {args.export_dir}")
