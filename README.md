# CADS: Cross-Platform Autoregressive DNA Sequence Reconstruction via Explicit Cross-Copy Consensus Fusion

This repository provides the official implementation of **CADS: Cross-Platform Autoregressive DNA Sequence Reconstruction via Explicit Cross-Copy Consensus Fusion**.

CADS is a deep learning framework for DNA sequence reconstruction in DNA data storage. It reconstructs original DNA sequences from clusters of noisy sequencing reads through explicit cross-copy consensus fusion and autoregressive decoding, without requiring a predefined target sequence length.

The framework supports zero-shot generalization to unseen datasets from different sequencing platforms without dataset-specific fine-tuning.

## 1. Method Overview

CADS adopts an encoder–decoder architecture to jointly model cross-copy consistency and read-specific contextual features. It incorporates explicit cross-copy consensus fusion, autoregressive sequence generation, alignment-aware supervision, and data augmentation to improve reconstruction accuracy and cross-platform generalization.

The main components of CADS include:

- **Local Feature Extraction**

  Parallel one-dimensional convolutional branches with different kernel sizes capture local nucleotide patterns and sequencing error characteristics.

- **Intra-Copy Self-Attention**

  Multi-head self-attention with Rotary Position Embedding (RoPE) captures contextual dependencies within individual sequencing reads.

- **Explicit Cross-Copy Consensus Fusion**

  Contextual features are aggregated across sequencing copies to construct an explicit consensus representation. Consensus-guided attention enables each read to retrieve relevant information across positions while preserving read-specific features.

- **Memory Fusion**

  A linear attention-based memory fusion module integrates encoded features across sequencing copies and sequence positions.

- **Autoregressive Decoder**

  A Transformer-based autoregressive decoder generates the reconstructed sequence nucleotide by nucleotide until an end-of-sequence (EOS) token is emitted, enabling variable-length sequence reconstruction without a predefined target length.

- **Dynamic Edit Alignment Loss (DEAL)**

  DEAL incorporates model-predicted probabilities into a dynamic programming-based edit-path search to construct alignment-aware supervision labels and mitigate supervision misalignment caused by insertion and deletion errors.

- **Data Augmentation**

  Data augmentation incorporates sequence-length variation, platform-specific error distributions, and read-cluster perturbations to improve robustness and generalization across different sequencing conditions.

## 2. Repository Structure

The repository contains the following files:

```text
CADS/
├── README.md       # Project description and usage instructions
├── code.zip        # Source code of CADS
└── datasets        # Instructions for obtaining the datasets
```

After extracting `code.zip`, the source code is organized as follows:

```text
code/
├── our_model.py
├── dataloader.py
├── gate_loss.py
├── train_seq2seq_v12_loop.py
├── train_seq2seq_v12_loop_eval.py
├── train_v12_10_5seeds.sh
├── train_v12_20_5seeds.sh
├── train_v12_30_5seeds.sh
├── eval_v12_10_5seeds.sh
├── eval_v12_20_5seeds.sh
└── eval_v12_30_5seeds.sh
```

| File | Description |
|---|---|
| `our_model.py` | Implementation of the CADS architecture |
| `dataloader.py` | Data loading, tokenization, and data augmentation |
| `gate_loss.py` | Implementation of Dynamic Edit Alignment Loss (DEAL) |
| `train_seq2seq_v12_loop.py` | Main training and evaluation script |
| `train_seq2seq_v12_loop_eval.py` | Evaluation script for trained models |
| `train_v12_10_5seeds.sh` | Training and evaluation at 10× coverage |
| `train_v12_20_5seeds.sh` | Training and evaluation at 20× coverage |
| `train_v12_30_5seeds.sh` | Training and evaluation at 30× coverage |
| `eval_v12_10_5seeds.sh` | Evaluation at 10× coverage |
| `eval_v12_20_5seeds.sh` | Evaluation at 20× coverage |
| `eval_v12_30_5seeds.sh` | Evaluation at 30× coverage |

## 3. Requirements

The implementation requires the following dependencies:

- Python >= 3.9
- PyTorch >= 2.0
- NumPy
- Matplotlib
- Editdistance
- Tqdm

The experiments reported in the paper were conducted using a single NVIDIA GeForce RTX 3090 GPU.

The training code was developed and tested with PyTorch 2.5–2.7 in a CUDA-enabled environment.

### Installation

Clone the repository:

```bash
git clone https://github.com/Larissa-11/CADS.git
cd CADS
```

Extract the source code:

```bash
unzip code.zip
```

Create and activate a Python environment:

```bash
conda create -n cads python=3.10 -y
conda activate cads
```

Install PyTorch according to your CUDA environment by following the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

Install the remaining dependencies:

```bash
pip install numpy matplotlib editdistance tqdm
```

## 4. Datasets

### 4.1 Dataset Description

CADS is evaluated on four public DNA storage datasets collected from Illumina and Oxford Nanopore sequencing platforms.

The training, validation, and test datasets are mutually independent, enabling the evaluation of zero-shot generalization across different sequencing platforms and error distributions.

| Dataset | Number of References | Sequence Length (nt) | Error Rate | Sequencing Technology |
|---|---:|---:|---:|---|
| Erlich | 72,000 | 152 | 0.29% | Illumina MiSeq |
| Organick | 589,983 | 110 | 0.57% | Illumina NextSeq |
| Grass | 4,982 | 117 | 1.05% | Illumina MiSeq |
| Srinivasavaradhan | 9,954 | 110 | 5.18% | Nanopore MinION |

Each test dataset is evaluated at three sequencing coverage levels (10×, 20×, and 30×), resulting in 12 dataset–coverage combinations.

The processed test datasets follow the naming convention below:

```text
datasets/
├── Erlich_test_10.txt
├── Erlich_test_20.txt
├── Erlich_test_30.txt
├── Organick_test_10.txt
├── Organick_test_20.txt
├── Organick_test_30.txt
├── Grass_test_10.txt
├── Grass_test_20.txt
├── Grass_test_30.txt
├── Srinivasavaradhan_test_10.txt
├── Srinivasavaradhan_test_20.txt
└── Srinivasavaradhan_test_30.txt
```

### 4.2 Data Format

Each record contains an original DNA sequence and its corresponding cluster of noisy sequencing reads.

```text
<original DNA sequence>
*****************************
<noisy sequencing read 1>
<noisy sequencing read 2>
...
<noisy sequencing read K>
```

Here, `K` denotes the number of sequencing copies in a cluster.

The data-loading pipeline uses JSON-formatted records with the following structure:

```json
{
    "index": 0,
    "data": "<original DNA sequence>",
    "noisy_copies": [
        "<noisy sequencing read 1>",
        "<noisy sequencing read 2>",
        "<noisy sequencing read 3>"
    ]
}
```

Before running the training or evaluation scripts, ensure that the datasets are prepared in the required format and that the dataset paths are correctly configured.

### 4.3 Data Availability

Due to their large size, the processed datasets used in this study are available upon reasonable request.

Please contact:

**E-mail:** [zhengyanfen95@gmail.com](mailto:zhengyanfen95@gmail.com)

For further information, please refer to the [datasets](./datasets) file in this repository.

## 5. Training Objective

CADS is trained using a weighted combination of standard Cross-Entropy (CE) loss and Dynamic Edit Alignment Loss (DEAL).

The overall training objective is defined as:

$$
\mathcal{L} =
(1-\lambda)\mathcal{L}_{\mathrm{CE}}
+\lambda\mathcal{L}_{\mathrm{DEAL}}
$$

where:

- $\mathcal{L}_{\mathrm{CE}}$ provides standard token-level supervision.
- $\mathcal{L}_{\mathrm{DEAL}}$ provides alignment-aware supervision.
- $\lambda$ controls the relative contribution of DEAL.
- $\gamma$ determines the deletion penalty during dynamic edit alignment.

The default hyperparameter settings are:

| Hyperparameter | Value |
|---|---:|
| CE weight | 0.6 |
| DEAL weight ($\lambda$) | 0.4 |
| Deletion penalty ($\gamma$) | 2 |

These hyperparameters are selected based on validation-set performance.

## 6. Experimental Settings

The main experimental settings used in the paper are summarized below.

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| GPU | NVIDIA GeForce RTX 3090 |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Weight decay | 0.0001 |
| Learning rate scheduler | CosineAnnealingLR |
| Batch size | 64 |
| Training epochs | 50 |
| Automatic mixed precision | bfloat16 |
| Decoding strategy | Greedy decoding |
| Sequencing coverage | 10×, 20×, 30× |
| DEAL weight | 0.4 |
| Deletion penalty | 2 |
| Number of independent runs | 5 |

The model is evaluated on the validation set after each training epoch, and the checkpoint with the best validation performance is retained for subsequent evaluation.

Unless otherwise specified, the reported results are averaged over five independent runs.

## 7. Training

Before training, update the dataset paths, checkpoint directories, and output directories in the corresponding scripts according to your local environment.

Enter the source code directory:

```bash
cd code
```

### Training at 10× Coverage

```bash
bash train_v12_10_5seeds.sh
```

### Training at 20× Coverage

```bash
bash train_v12_20_5seeds.sh
```

### Training at 30× Coverage

```bash
bash train_v12_30_5seeds.sh
```

Each training script performs five independent runs using different random seeds.

The default random seeds are:

```text
2026, 2027, 2028, 2029, 2030
```

For each run, the best-performing checkpoint on the validation set is retained and evaluated on the four independent test datasets.

## 8. Evaluation

To evaluate trained models, configure the corresponding checkpoint and test dataset paths before executing the evaluation scripts.

### Evaluation at 10× Coverage

```bash
bash eval_v12_10_5seeds.sh
```

### Evaluation at 20× Coverage

```bash
bash eval_v12_20_5seeds.sh
```

### Evaluation at 30× Coverage

```bash
bash eval_v12_30_5seeds.sh
```

CADS is directly evaluated on the four independent test datasets without dataset-specific retraining or fine-tuning.

## 9. Evaluation Metrics

Two complementary metrics are employed to evaluate DNA sequence reconstruction performance at the nucleotide and sequence levels.

### 9.1 Reconstruction Rate

The reconstruction rate measures nucleotide-level reconstruction accuracy using the normalized Levenshtein distance.

$$
\mathrm{Reconstruction\ Rate} =
\frac{1}{N}
\sum_{i=1}^{N}
\left(
1-\frac{d_{\mathrm{Lev}}(\hat{y}_i,y_i)}{|y_i|}
\right)
\times 100\%
$$

where:

- $N$ denotes the total number of reference sequences.
- $y_i$ denotes the original reference sequence.
- $\hat{y}_i$ denotes the reconstructed sequence.
- $|y_i|$ denotes the length of the reference sequence.
- $d_{\mathrm{Lev}}$ denotes the Levenshtein distance between two sequences.

### 9.2 Recovery Rate

The recovery rate measures the proportion of reconstructed sequences that exactly match their corresponding reference sequences.

$$
\mathrm{Recovery\ Rate} =
\frac{1}{N}
\sum_{i=1}^{N}
\mathbb{I}(\hat{y}_i=y_i)
\times 100\%
$$

where $\mathbb{I}(\cdot)$ denotes the indicator function.

Higher values indicate better reconstruction performance for both metrics.

## 10. Experimental Results

The following tables summarize the reconstruction performance of CADS on the four independent test datasets reported in the paper.

### 10.1 Reconstruction Rate (%)

| Dataset | 10× Coverage | 20× Coverage | 30× Coverage |
|---|---:|---:|---:|
| Erlich | 100.00 | 100.00 | 100.00 |
| Organick | 100.00 | 100.00 | 100.00 |
| Grass | 99.88 | 99.86 | 99.93 |
| Srinivasavaradhan | 99.57 | 99.71 | 99.72 |

### 10.2 Recovery Rate (%)

| Dataset | 10× Coverage | 20× Coverage | 30× Coverage |
|---|---:|---:|---:|
| Erlich | 99.88 | 99.93 | 99.97 |
| Organick | 99.94 | 99.96 | 99.96 |
| Grass | 95.94 | 96.57 | 97.96 |
| Srinivasavaradhan | 79.06 | 86.34 | 86.81 |

CADS achieves the highest or jointly highest nucleotide-level reconstruction rate in 9 of the 12 dataset–coverage combinations among the evaluated methods.

Additional experimental results, including robustness to contaminated reads, image data recovery quality, ablation studies, hyperparameter sensitivity analysis, and computational resource consumption, are provided in the manuscript.

## 11. Code and Data Availability

The source code is publicly available in this repository.

Due to their large size, the processed datasets used in this study are available upon reasonable request by contacting [zhengyanfen95@gmail.com](mailto:zhengyanfen95@gmail.com).

## 12. Contact

For questions regarding the implementation, experimental settings, or datasets, please contact:

**Yanfen Zheng**

E-mail: [zhengyanfen95@gmail.com](mailto:zhengyanfen95@gmail.com)

**Corresponding Author: Qiang Zhang**

E-mail: [zhangq@dlut.edu.cn](mailto:zhangq@dlut.edu.cn)
