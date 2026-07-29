Validated 177 lines
# FedREL: Federated Re-parameterization Equivalent Learning

![PRCV 2026](https://img.shields.io/badge/PRCV-2026%20Accepted-2ea44f)
![Python](https://img.shields.io/badge/Python-3.9%2B-3776ab?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-ee4c2c?logo=pytorch&logoColor=white)

Official PyTorch implementation of **FedREL**, accepted by the **Chinese Conference on Pattern Recognition and Computer Vision (PRCV 2026)**.

> **FedREL: Federated Re-parameterization Equivalent Learning**
>
> Chunpeng Wang
>
> School of Artificial Intelligence, Tianjin University

## Overview

Model-homogeneous federated learning simplifies aggregation by giving every client the same architecture, but improving that architecture often increases the number of parameters communicated in every round. FedREL separates the architecture used for **local optimization** from the representation used for **federated communication**:

1. Each client trains an expanded multi-branch network to improve local representation learning.
2. The branches are exactly fused into compact, re-parameterized equivalent operators.
3. Only the equivalent parameters are uploaded and aggregated.
4. The aggregated equivalent parameters are loaded back into the client models for the next round.

This design strengthens local learning without requiring all training branches to be transmitted.

## Method

FedREL contains two re-parameterizable modules:

- **ConvREL**: a four-branch convolutional module with one global branch, two local branches, and one residual branch. Convolution and BatchNorm parameters are folded and merged into one equivalent convolution before communication.
- **LinearREL**: a dual-branch linear module followed by LayerNorm. The two linear branches are merged into one equivalent linear operator for communication.

The server performs sample-size-weighted aggregation over the equivalent parameters. Re-parameterization is exact and therefore introduces no additional approximation error.

## Main Results

Experiments use 100 clients, a 10% client participation rate, 10 local epochs, SGD with a learning rate of 0.01, a batch size of 512, and 500 communication rounds.

### Test Accuracy under Severe Non-IID Settings

| Dataset | Setting | FedAvg | FedREL |
|---|---:|---:|---:|
| CIFAR-10 | 2 classes/client, 0.1 | 88.55 ± 2.69 | **89.04 ± 2.20** |
| CIFAR-10 | 2 classes/client, 0.4 | 87.70 ± 2.84 | **88.16 ± 2.28** |
| CIFAR-100 | 10 classes/client, 0.1 | 63.51 ± 2.14 | **65.73 ± 2.39** |
| CIFAR-100 | 10 classes/client, 0.4 | 62.27 ± 1.51 | **64.77 ± 1.67** |

At 60% accuracy on CIFAR-100 with 10 classes per client and a non-IID control value of 0.1, FedREL requires **51.21 GiB** of cumulative communication, compared with **110.78 GiB** for FedAvg. FedREL is also the only evaluated method to reach 70% accuracy in this setting.

## Repository Structure

```text
.
└── experiments/
    ├── dataset.py                  # Dataset loading and non-IID partitioning
    ├── utils.py                    # Reproducibility and device utilities
    └── FLHetero/
        ├── Blocks.py               # ConvREL, LinearREL, and parameter fusion
        ├── FedREL.py               # Federated training entry point
        ├── node.py                 # Client data loaders
        └── Models/
            └── CNNs.py             # Baseline CNN and FedREL network
```

## Installation

Clone the repository and create a Python environment:

```bash
git clone https://github.com/ERASSER316/FedREL_PRCV.git
cd FedREL_PRCV

python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```bash
pip install torch torchvision numpy tqdm
```

## Data

CIFAR-10, CIFAR-100, and MNIST are downloaded automatically by `torchvision` to the directory specified by `--data-path`.

The code also includes a Tiny-ImageNet loader. It expects preprocessed pickle files named `train` and `test` in the data directory, each using CIFAR-style `data` and `fine_labels` fields.

## Running Experiments

Run commands from the repository root so that the `experiments` package can be imported correctly.

### FedREL on CIFAR-100

```bash
python -m experiments.FLHetero.FedREL \
  --data-name cifar100 \
  --data-path ./data \
  --num-nodes 100 \
  --fraction 0.1 \
  --classes-per-node 10 \
  --low-prob 0.1 \
  --num-steps 500 \
  --epochs 10 \
  --batch-size 512 \
  --lr 0.01 \
  --model-name CNN_1_REL \
  --gpu 0 \
  --save-path Results/FedREL
```

### FedREL on CIFAR-10

```bash
python -m experiments.FLHetero.FedREL \
  --data-name cifar10 \
  --data-path ./data \
  --classes-per-node 2 \
  --low-prob 0.1 \
  --model-name CNN_1_REL \
  --gpu 0
```

### FedAvg-Style CNN Baseline

Use the same training pipeline with the conventional homogeneous CNN:

```bash
python -m experiments.FLHetero.FedREL \
  --data-name cifar100 \
  --data-path ./data \
  --classes-per-node 10 \
  --low-prob 0.1 \
  --model-name CNN_1 \
  --gpu 0
```

The main arguments are:

| Argument | Description | Default |
|---|---|---:|
| `--data-name` | Dataset: `cifar10`, `cifar100`, `tiny-imagenet`, or `mnist` | `cifar100` |
| `--num-nodes` | Number of simulated clients | `100` |
| `--fraction` | Fraction of clients selected per round | `0.1` |
| `--classes-per-node` | Number of major classes assigned to each client | Dataset-specific |
| `--low-prob` | Non-IID partition control value | `0.4` |
| `--num-steps` | Number of communication rounds | `500` |
| `--epochs` | Number of local epochs | `10` |
| `--batch-size` | Local batch size | `512` |
| `--lr` | Local SGD learning rate | `0.01` |
| `--model-name` | `CNN_1_REL` for FedREL or `CNN_1` for the baseline | `CNN_1_REL` |
| `--gpu` | CUDA device index | `0` |
| `--save-path` | Directory for result files | `Results/FedREL` |

Training writes the mean client test accuracy for each communication round to a CSV file. When training finishes successfully, the filename is prefixed with `Done_`.

## Citation

If this work is useful in your research, please cite:

```bibtex
@inproceedings{wang2026fedrel,
  title     = {FedREL: Federated Re-parameterization Equivalent Learning},
  author    = {Wang, Chunpeng},
  booktitle = {Chinese Conference on Pattern Recognition and Computer Vision (PRCV)},
  year      = {2026},
  note      = {Accepted}
}
```

The BibTeX entry will be updated when the final proceedings metadata becomes available.
