# [TC'26] FireFly-T: High-Throughput Sparsity Exploitation for Spiking Transformer Acceleration with Dual-Engine Overlay Architecture

[![IEEE TC](https://img.shields.io/badge/IEEE%20TC'26-10.1109%2FTC.2026.3672901-00629B.svg)](https://ieeexplore.ieee.org/document/11432885)
[![arXiv](https://img.shields.io/badge/arXiv-2505.12771-b31b1b.svg)](https://arxiv.org/abs/2505.12771)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Authors:** Tenglong Li, Jindong Li, Guobin Shen, Dongcheng Zhao, Qian Zhang, Yi Zeng  
**Venue:** *IEEE Transactions on Computers (TC)*, Vol. 75, No. 6, pp. 2185–2199, June 2026  
**Paper:** [IEEE Xplore (11432885)](https://ieeexplore.ieee.org/document/11432885) | [DOI](https://doi.org/10.1109/TC.2026.3672901) | [arXiv (2505.12771)](https://arxiv.org/abs/2505.12771)

Official open-source implementation of **FireFly-T**, a **SpinalHDL** dual-engine FPGA overlay hardware accelerator for **Spiking Transformers** (e.g., Spikingformer) and **Spiking Convolutional Neural Networks (SCNNs)** on Xilinx Zynq UltraScale+ edge FPGAs (KV260 / `xczu5ev`).

> **Related FireFly Series Repositories:** [FireFly-P (ISCAS'26)](https://github.com/pikkali/FireFly-P) · [FireFly-S (TCAS-I'25)](https://github.com/pikkali/FireFly-S) · [FireFly v2 (TCAD'24)](https://github.com/adamgallas/FireFly-v2) · [FireFly v1 (TVLSI'23)](https://github.com/adamgallas/FireFly-v1)

---

### Highlights & Architecture Overview

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="FireFly-T Dual-Engine Overlay Architecture: Orchestrator, Sparse Engine, and Binary Engine"/>
</p>

FireFly-T exploits fine-grained activation sparsity and binary spiking self-attention through three tightly pipelined hardware components:

- **High-Throughput Sparse Engine** (`src/FireFly-T/source/sparse/`): Combines a multi-lane bitmap sparse decoder (`SparseEncoder`) with bank-conflict-free out-of-order workload balancing (`WeightDispatch`, `WeightMux`) and 4-lane INT12 Xilinx DSP48E2 synaptic PEs (`DenseInt12XAddPE`, `Int12XAcc`) to achieve scalable multidimensional parallelism across spatial, temporal, input-channel, and output-channel dimensions.
- **Resource-Efficient Binary Engine** (`src/FireFly-T/source/binary/`): Leverages SRAM byte-level writes for implicit 3D dataflow transposition (`BinaryEngine`) and LUT6-optimized AND-PopCount logic (`AndCount`) to execute binary spiking self-attention (`QK^T` and `Attn * V`) with minimal LUT and DSP overhead.
- **Flexible Orchestrator** (`src/FireFly-T/source/orchestrator/`): Coordinates global layer control (`CtrlBuffer`), interleaved feature-map padding and im2col streaming (`Im2colPadding`, `Im2col`), and latency-hiding pipelines overlapping Sparse and Binary Engine execution.

### Performance Summary on Xilinx KV260 (`xczu5ev`, 300 MHz)

| Model | Dataset | Top-1 Acc. | FPS | GOP/s | GOP/s/W | GOP/s/DSP | LUTs | BRAMs | DSPs | Config |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CIFAR-Net** | CIFAR-10 | 93.60% | 354 | 3,630 | 978.61 | 28.35 | 24k | 74 | 128 | `G = 2` |
| **Spikingformer-4-256** | CIFAR-10 | 94.45% | 907 | 3,029 | 696.64 | 9.96 | 46k | 100 | 304 | `G = 4` |
| **Spikingformer-2-512** | CIFAR-100 | 78.38% | 630 | 3,317 | 762.87 | 10.91 | 46k | 100 | 304 | `G = 4` |
| **Spikingformer-8-512** | ImageNet | 71.55% | 50 | 3,397 | 781.13 | 11.11 | 46k | 100 | 304 | `G = 4` |

<details>
<summary><b>Open-Source RTL Verification (Verilator Bit-Exact & Vivado 2024.2 Post-Route @ 300 MHz)</b></summary>

All four hardware configurations have been verified bit-exact in Verilator and implemented through full Post-Route P&R in Vivado 2024.2 (`xck26-sfvc784-2LV-c` for CIFAR-10/100; `xczu7ev-ffvc1156-2-e` for ImageNet, 300 MHz):

| Benchmark | Bundled Top-1 Acc. | Verilator FPS (@ 300 MHz) | Verilator GOP/s | Paper FPS | Post-Route LUTs | Post-Route FFs | BRAMs | DSPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CIFAR-Net** (`G = 2`) | **94.05%** | **360.95** | **3,706.14** | 354 | 23,428 | 107,335 | 74 | 128 |
| **Spikingformer-4-256** (`G = 4`) | **94.45%** | **1,183.97** | **3,952.87** | 907 | 45,633 | 117,022 | 100 | 304 |
| **Spikingformer-2-512** (`G = 4`) | **78.74%** | **758.67** | **3,984.00** | 630 | 45,464 | 116,936 | 100 | 304 |
| **Spikingformer-8-512** (`G = 4`) | **71.73%** | **52.45** | **3,560.12** | 50 | 45,560 | 117,119 | 100 | 304 |

> *Notes:* (1) Verilator throughput reflects ideal zero-backpressure AXI4-Stream feeding (excluding on-board PS–PL DDR bandwidth and DMA overheads measured on KV260 in Table VI). (2) Bundled `CIFAR-Net` and `Spikingformer-2-512` weights are newly trained 4-bit quantized checkpoints (`QuantAdd a_bits=4`); `Spikingformer-4-256` and `Spikingformer-8-512` use the original 4-bit residual paper checkpoints.

</details>

---

### Repository Structure

```text
FireFly-T/
├── assets/
│   └── architecture.png       # Dual-engine overlay architecture overview diagram
├── build.sbt                  # SBT build definition (Scala 2.12.18, SpinalHDL 1.10.2a)
├── CITATION.cff               # Machine-readable citation metadata
├── project/
│   └── build.properties       # SBT version specification
├── data/
│   ├── oocFlow.tcl            # Out-of-context Vivado synthesis script
│   ├── params/                # Bundled exported quantized weights & real spike inputs (.tar.gz)
│   ├── sim/                   # Behavioral Verilog models (DSP48E2.v, SimpleDualPortRam.v)
│   └── xdc/                   # Clock constraint templates
├── src/
│   ├── FireFly-T/
│   │   ├── source/
│   │   │   ├── top/           # Unified top-level FireFlyT overlay & AXI4-Stream interfaces
│   │   │   ├── orchestrator/  # CtrlBuffer, Im2col, Im2colPadding, FifoWithStock
│   │   │   ├── sparse/        # SparseEncoder, WeightDispatch, WeightMux, DenseInt12XAddPE, DenseNeuronPE
│   │   │   ├── binary/        # BinaryEngine, AndCount
│   │   │   └── buffer/        # Feature-map, Q/K/V/QK/QKV attention, and residual buffers
│   │   └── sim/
│   │       ├── FireFlyTSimRunner.scala                       # Shared Verilator harness & metric reporter
│   │       ├── SimFireFlyT_Cifar10_CifarNet.scala            # CIFAR-10 CIFAR-Net (G = 2, 128 DSPs)
│   │       ├── SimFireFlyT_Cifar10_Spikingformer_4_256.scala # CIFAR-10 Spikingformer-4-256 (G = 4, 304 DSPs)
│   │       ├── SimFireFlyT_Cifar100_Spikingformer_2_512.scala# CIFAR-100 Spikingformer-2-512 (G = 4, 304 DSPs)
│   │       └── SimFireFlyT_ImageNet_Spikingformer_8_512.scala# ImageNet Spikingformer-8-512 (G = 4, 304 DSPs)
│   └── Lib/
│       └── source/
│           ├── utils/         # Shared counters, bundles, memory & math helpers
│           └── xilinx/DSP48E2/# Xilinx DSP48E2 SpinalHDL BlackBox & config helpers
├── analysis/                  # Architectural simulator & paper figure scripts (Figs. 12-14)
│   ├── simulator.py           # Cycle-accurate WorkloadBalancingSimulator (Crossbar vs. FireFly-T)
│   ├── plot_sparse_decoder.py # Reproduces Fig. 12 (Composite performance F vs. P_Ci)
│   ├── plot_load_balancing.py # Reproduces Fig. 13 (Worker dim, bank conflicts & scalability)
│   ├── plot_sparsity_pattern.py # Reproduces Fig. 14 (Sparsity pattern sensitivity)
│   └── data/sparsity_pattern.csv
└── train/                     # PyTorch quantization-aware training & weight export
    ├── main.py                # Training & evaluation entry point
    ├── export.py              # Export quantized weights/biases/thresholds to .bin files
    ├── elaborate.py           # Intra-group sparsity std-dev analysis
    ├── sparsity.py            # Layer-wise sparsity distribution plot (Paper Fig. 11)
    ├── models/                # Spikingformer (CIFAR-10 / ImageNet) & CifarNet definitions
    ├── utils/
    │   ├── common.py          # Shared checkpoint, evaluation & binary export utilities
    │   └── quantizer.py       # Quantized Conv2d / BN-fused Conv2d / residual quantizers
    └── requirements.txt
```

---

### Hardware Build & Simulation

#### Prerequisites

- JDK 17 (or JDK 11+)
- [sbt](https://www.scala-sbt.org/) 1.10.x
- [Verilator](https://verilator.org/) (for cycle-accurate RTL simulation)

#### Compile RTL & Testbenches

```bash
sbt compile
sbt "Test / compile"
```

#### Run End-to-End RTL Simulation

All testbenches run bit-exact verification against the golden software reference and report cycle count, mean sparsity, estimated FPS, and GOP/s at 300 MHz. By default they automatically extract and load the bundled exported quantized parameters from `data/params/`; pass `--param-dir` for external weights, `--synthetic` for synthetic weights, or `--emit-verilog <DIR>` to generate synthesizable Verilog.

```bash
# CIFAR-10 CIFAR-Net (G = 2, 128 DSPs, bundled real quantized weights & real spike input)
sbt "Test / runMain SimFireFlyT_Cifar10_CifarNet"

# CIFAR-10 Spikingformer-4-256 (G = 4, 304 DSPs, bundled real quantized weights)
sbt "Test / runMain SimFireFlyT_Cifar10_Spikingformer_4_256"

# CIFAR-100 Spikingformer-2-512 (G = 4, 304 DSPs, bundled real quantized weights)
sbt "Test / runMain SimFireFlyT_Cifar100_Spikingformer_2_512"

# ImageNet Spikingformer-8-512 (G = 4, 304 DSPs, bundled real quantized weights)
sbt "Test / runMain SimFireFlyT_ImageNet_Spikingformer_8_512"
```

Supported CLI flags for all simulation targets: `--batch <N>`, `--seed <S>`, `--param-dir <DIR>`, `--synthetic`, `--fire-rate <R>`, `--freq-mhz <F>`, `--emit-verilog <DIR>`.

---

### Architectural Analysis & Paper Figures (Figs. 11–14)

```bash
# Fig. 11: Layer-wise activation sparsity distribution
python train/sparsity.py --output fig11_sparsity.pdf

# Fig. 12: Sparse decoder composite performance F vs. P_Ci (add --simulate to re-run sweep)
python analysis/plot_sparse_decoder.py --output fig12_sparse_decoder.pdf

# Fig. 13: Workload balancing & spatiotemporal scalability (add --simulate to re-run sweep)
python analysis/plot_load_balancing.py --output fig13_load_balancing.pdf

# Fig. 14: Sparsity pattern sensitivity (add --simulate to re-run sweep from scratch)
python analysis/plot_sparsity_pattern.py --output fig14_sparsity_pattern.pdf
```

---

### Model Training & Weight Export

```bash
cd train
pip install -r requirements.txt

# Train QuantBinarySpikingformer on CIFAR-10
python main.py \
  --dataset cifar10 \
  --model QuantBinarySpikingformerCifar10 \
  --node-type LIFNode \
  --step 4 \
  --batch-size 128 \
  --epochs 2000 \
  --opt adamw \
  --lr 0.005 \
  --output ./logs

# Export quantized parameters (.bin) and real test spike inputs for hardware simulation
python export.py \
  --model cifar10 \
  --checkpoint ./logs/<run_dir>/model_best.pth.tar \
  --export-dir ./exported/spikingformer_4_256 \
  --data-dir ./datasets \
  --eval --export-input
```

---

### Citation

If you find this work useful in your research, please cite our paper:

```bibtex
@ARTICLE{11432885,
  author={Li, Tenglong and Li, Jindong and Shen, Guobin and Zhao, Dongcheng and Zhang, Qian and Zeng, Yi},
  journal={IEEE Transactions on Computers}, 
  title={FireFly-T: High-Throughput Sparsity Exploitation for Spiking Transformer Acceleration With Dual-Engine Overlay Architecture}, 
  year={2026},
  volume={75},
  number={6},
  pages={2185-2199},
  keywords={Transformers;Decoding;Engines;Parallel processing;Throughput;Scalability;Energy efficiency;Data mining;Computer architecture;Attention mechanisms;Spiking transformer;fine-grained sparsity;dual-engine overlay architecture;hardware accelerator},
  doi={10.1109/TC.2026.3672901}}
```

### License

This project is released under the [MIT License](LICENSE).
