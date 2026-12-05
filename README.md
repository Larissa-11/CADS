# CADS: Cross-Platform Autoregressive DNA Sequence Reconstruction via Explicit Cross-Copy Consensus Fusion

Official code and datasets for the paper **"CADS: Cross-Platform Autoregressive DNA Sequence Reconstruction via Explicit Cross-Copy Consensus Fusion"**.

## Method Overview

CADS reconstructs the original DNA sequence from a cluster of noisy sequencing copies without explicit read alignment. Each copy is tokenized independently (A/C/G/T with PAD/GAP/BOS/EOS tokens) and processed by an encoder that fuses the copies through **explicit cross-copy consensus attention**: each token of every copy attends to the consensus-pooled key/value vectors of all copies, first with per-layer multi-scale windowed mixing and finally with a global cross-copy consensus layer. The fused memory then feeds a standard causal Transformer decoder that generates the sequence autoregressively (greedy or beam-search decoding).

Key components:

- **Encoder**: Conv1d feature extractor + RoPE row self-attention + windowed cross-copy attention (MSA-style) + global cross-copy consensus fusion.
- **Memory fusion**: lightweight linear attention over the flattened copy memory before decoding.
- **Decoder**: autoregressive Transformer decoder with sinusoidal position encoding.
- **Loss**: CE + GATE (gap-aware dynamic-programming-aligned cross-entropy).

## Repository Layout

```
CADS/
├── README.md
├── code/
│   ├── our_model.py                     # CADS model (merged final architecture)
│   ├── dataloader.py                    # cluster dataset, augmentation, tokenization
│   ├── gate_loss.py                     # GATE gap-aware DP alignment loss
│   ├── train_seq2seq_v12_loop.py        # multi-seed training entry point
│   ├── train_seq2seq_v12_loop_eval.py   # evaluation entry point (--eval_only)
│   ├── train_v12_10_5seeds.sh           # train + evaluate, 10× coverage
│   ├── train_v12_20_5seeds.sh           # train + evaluate, 20× coverage
│   ├── train_v12_30_5seeds.sh           # train + evaluate, 30× coverage
│   ├── eval_v12_10_5seeds.sh            # evaluate existing checkpoints, 10×
│   ├── eval_v12_20_5seeds.sh            # evaluate existing checkpoints, 20×
│   └── eval_v12_30_5seeds.sh            # evaluate existing checkpoints, 30×
└── datasets/                            # test datasets used in the paper (txt)
    ├── Erlich_test_{10,20,30}.txt
    ├── Grass_test_{10,20,30}.txt
    ├── Organick_test_{10,20,30}.txt
    └── Srinivasavaradhan_test_{10,20,30}.txt
```

## Requirements

- Python ≥ 3.9
- PyTorch ≥ 2.0 (CUDA optional)
- `numpy`, `matplotlib`, `editdistance`, `tqdm`

The training code was developed and tested with PyTorch 2.5–2.7 on CUDA (e.g., a `Deep-DNA` conda environment with torch 2.7.0+cu118).

## Datasets

`datasets/` contains the 12 test sets used in the paper (4 sources × 3 coverages, ≈ 1.2 GB total). Each txt file stores one cluster per record:

```
<original sequence>          # ground truth
*****************************
<noisy copy 1>               # K noisy copies, one per line
<noisy copy 2>
...
```

The pipeline consumes clusters in JSON form (`{"index": ..., "data": <original>, "noisy_copies": [...]}`) from directory paths (e.g., `.../shaoqi_dataset/clusters_Srinivasavaradhan_20`). Training uses Illumina/Nanopore cluster directories (`clusters_BinnedNanoporeFirstFlowcell_*`, `clusters_Synthetic_Nanopore_*`, `clusters_Synthetic_Illumina_*`); validation uses `clusters_BinnedPilotNanopore_*` and `clusters_BinnedtestIllumina_*`.

## Quick Start

Train 5 seeds and evaluate on the four shaoqi test sets at a given coverage (default paths point to the authors' data layout; adjust for your environment):

```bash
cd code
bash train_v12_10_5seeds.sh    # 10× coverage
bash train_v12_20_5seeds.sh    # 20× coverage
bash train_v12_30_5seeds.sh    # 30× coverage
```

Each script trains 5 seeds (base seed **2026**, run `i` uses seed `2026 + i − 1`, i.e., 2026–2030), then evaluates the best checkpoint of every seed on the four test datasets and prints per-dataset recovery/reconstruction rates.


