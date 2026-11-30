import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from models.quant_binary_spikingformer_cifar10 import QuantBinarySpikingformerCifar10
from utils.common import evaluate, load_checkpoint


def pairwise_std(x):
    assert x.ndim == 2 and x.shape[1] % 4 == 0, "Input must be (M, N) with N divisible by 4"
    x_groups = x.view(x.shape[0], x.shape[1] // 4, 4)
    return x_groups.std(dim=(0, 2)).mean().cpu().numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze intra-group sparsity std dev across layers")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to QuantBinarySpikingformerCifar10 checkpoint (.pth.tar)")
    parser.add_argument("--data-dir", type=str, default="./datasets",
                        help="Root directory for CIFAR-10 dataset")
    parser.add_argument("--output", type=str, default="std.pdf",
                        help="Output figure path")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = QuantBinarySpikingformerCifar10().to(args.device)
    load_checkpoint(args.checkpoint, model=model, device=args.device)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    test_dataset = torchvision.datasets.CIFAR10(
        root=args.data_dir, train=False, transform=transform, download=True
    )
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4)

    accuracy = evaluate(model, test_loader, device=args.device)
    print(f"Model Accuracy on CIFAR-10 Test Set: {accuracy:.2f}%")

    data = [
        pairwise_std(model.patch_embed.proj_thw_rate1),
        pairwise_std(model.patch_embed.proj_thw_rate2),
        pairwise_std(model.patch_embed.proj_thw_rate3),
    ]
    for i in range(4):
        data.extend([
            pairwise_std(model.block[i].attn.proj_thw_rate),
            pairwise_std(model.block[i].attn.qkv_thw_rate),
            pairwise_std(model.block[i].mlp.fc1_thw_rate),
            pairwise_std(model.block[i].mlp.fc2_thw_rate),
        ])

    x = np.arange(len(data))
    plt.figure(figsize=(6, 3.5))
    plt.plot(x, data, linestyle="-", color="#1f77b4", linewidth=2, alpha=0.8, label="Std. Dev.")
    plt.axhline(y=np.mean(data), color="#d62728", linestyle="--", linewidth=1.5, alpha=0.8, label="Average")
    plt.axhline(y=0.05, color="green", linestyle="--", linewidth=1.5, alpha=0.8, label="y = 0.05")
    plt.yscale("symlog")
    plt.ylim(0, 0.1)
    plt.title("Standard Deviation of Intra-Group Sparsity Across Layers", fontsize=11, pad=10, fontweight="bold")
    plt.xlabel("Layer Index", fontsize=10.5)
    plt.ylabel("Standard Deviation", fontsize=10.5)
    plt.xticks(np.arange(0, len(data), 5), np.arange(0, len(data), 5), fontsize=9)
    plt.yticks(np.logspace(-2, -1, 5), [f"{v:.2f}" for v in np.logspace(-2, -1, 5)], fontsize=9)
    plt.grid(True, axis="both", alpha=0.5)
    plt.legend(fontsize=10, frameon=True, facecolor="white", edgecolor="black",
               loc="upper left", bbox_to_anchor=(0, 1), framealpha=0.9)
    plt.tight_layout()
    plt.savefig(args.output, bbox_inches="tight")
