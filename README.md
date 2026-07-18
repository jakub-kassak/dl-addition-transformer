# 2D Positional Addition Transformer

This project implements a Transformer model for multi-digit multi-operand addition with a focus on high performance and length generalization using multi-dimensional positional encodings. For a better understanding read the [project report](DL_Report___Addition_Transformer.pdf).

## Layout

```
src/addtr/        # library (model, data, lens, io)
scripts/          # CLI entry points (train, inference, analysis)
configs/          # cluster submission scripts
tests/            # pytest suite
```

The package is installable as `addtr`:

```bash
pip install -e .
PYTHONPATH=src python scripts/train.py --help  # alternative if not installed
```

## Setup

```bash
pip install -r requirements.txt
pip install -e .
```

For Weights & Biases logging, export your API key **in the shell environment, not in scripts**:

```bash
export WANDB_API_KEY=...
```

## Core Tools

### 1. [scripts/train.py](./scripts/train.py)
**Main Idea:** The main entry point for training the addition transformer. It supports curriculum learning, rich monitoring, and automated validation grids.

**Main Features:**
- **Curriculum Learning:** Automatically increases problem difficulty (number of digits) as training progresses.
- **Validation Grid:** Evaluates the model on a wide range of digit lengths and operand counts to track generalization.
- **Rich Monitoring:** Uses `rich` for beautiful terminal tables and `wandb` for experiment tracking.
- **Masked Loss:** Optimizes training by only calculating gradients for the result generation.

**Example:**
```bash
python scripts/train.py \
  --exp_name "my_experiment" \
  --n_layer 6 --n_embd 384 --n_head 6 \
  --max_train_digits 15 --curriculum_start 3 \
  --val_step 4 --max_val_digits 30
```

### 2. [scripts/inference.py](./scripts/inference.py)
**Main Idea:** A script to run manual addition tasks using a trained model checkpoint and inspect the generation process.

**Main Features:**
- **Step-by-Step Generation:** Shows the prompt, the generated scratchpad, and the final decoded result.
- **Position Inspection:** Prints the 2D positional embeddings (P1, P2, P3) for each token.
- **Support for Offsets:** Allows testing the model with positional offsets to verify robustness.

**Example:**
```bash
python scripts/inference.py --ckpt_path "path/to/checkpoint.ckpt" --operands "123,456" --offset 5
```

### 3. [scripts/inspect_data.py](./scripts/inspect_data.py)
**Main Idea:** A utility to visualize the data format being fed into the model, including tokenization and masking.

**Main Features:**
- **Token Decoding:** Shows the human-readable tokens alongside their IDs.
- **Masking Visualization:** Highlights which tokens are used for loss calculation (targets).
- **Position IDs:** Displays the P1, P2, and P3 values for each sequence.

**Example:**
```bash
python scripts/inspect_data.py --min_digits 3 --max_digits 5
```

## Interpretability Tools

### 1. [scripts/attention_explorer.py](./scripts/attention_explorer.py)
**Main Idea:** Visualizes the self-attention patterns of the model to understand how it processes addition.

**Main Features:**
- **Staircase Visualization:** Plots the classic "staircase" pattern of attention in addition transformers.
- **Layer/Head Selection:** Inspect specific layers or heads to see their specialized roles.
- **Transition Analysis:** Highlights how information flows between digits and carry positions.

**Example:**
```bash
python scripts/attention_explorer.py --ckpt "path/to/model.ckpt" --equation "123+456" --all_tokens
```

### 2. [scripts/head_ablation.py](./scripts/head_ablation.py)
**Main Idea:** Identifies critical attention heads by systematically zeroing them out and measuring the impact on accuracy.

**Main Features:**
- **Systematic Sweep:** Evaluates every head in every layer for its importance.
- **Importance Heatmaps:** Generates a heatmap showing accuracy drop per ablated head.
- **Rescaling Support:** Optionally rescales remaining heads to maintain activation variance.

**Example:**
```bash
python scripts/head_ablation.py --ckpt "path/to/model.ckpt" --max_batches 20 --output "head_importance.png"
```

### 3. [scripts/head_lens.py](./scripts/head_lens.py)
**Main Idea:** Decodes the intermediate outputs of individual attention heads directly into the token space using a "lens" (logit lens or tuned lens). However this idea is not very interesting.

**Main Features:**
- **Per-Head Decoding:** See what each head "predicts" before they are aggregated.
- **Tuned Lens Training:** Permits training a small affine transformation to better decode hidden states.

**Example:**
```bash
python scripts/head_lens.py --ckpt "path/to/model.ckpt" --equation "789+123" --method logit
```

### 4. [scripts/head_correlation.py](./scripts/head_correlation.py)
**Main Idea:** Analyzes the similarity between different attention heads by computing correlations between their attention patterns.

**Main Features:**
- **Cross-Head Correlation:** Finds redundant or highly specialized head pairs.
- **Pattern Clustering:** Helps group heads that perform similar "algorithms" (e.g., carry lookahead).

**Example:**
```bash
python scripts/head_correlation.py --ckpt "path/to/model.ckpt" --output "head_correlation.png"
```

### 5. [scripts/probe_patterns.py](./scripts/probe_patterns.py)
**Main Idea:** Runs specific diagnostic tests (e.g., long carry chains) to find systematic model failures or "shortcut" behaviors.

**Main Features:**
- **Hard-Coded Tests:** Includes homogeneity scaling and 99...9+1 carry tests.
- **Copying Bias Detection:** Checks if early layers simply copy input digits instead of computing.

**Example:**
```bash
python scripts/probe_patterns.py --ckpt "path/to/model.ckpt" --method logit
```

### 6. [scripts/tuned_lens_addition.py](./scripts/tuned_lens_addition.py)
**Main Idea:** Implements the Tuned Lens for better decoding of intermediate layer representations.

**Main Features:**
- **Layer-wise Accuracy:** Tracks how prediction accuracy evolves across layers.
- **Calibration:** Provides a way to "look into" the model's computations at each block.

**Example:**
```bash
python scripts/tuned_lens_addition.py --ckpt "path/to/model.ckpt" --validate --val_samples 100
```

## Analysis & Monitoring

### 1. [scripts/search_failures.py](./scripts/search_failures.py)
**Main Idea:** Systematically searches for examples where the model fails, categorizing them by error type (smallest mistake, late correction, etc.).

**Main Features:**
- **Failure Categorization:** Identifies "Smallest Incorrect Example" and "Shortest Late Correction".
- **Layer-wise Analysis:** Uses a lens to see at which layer the mistake occurs or is fixed.

**Example:**
```bash
python scripts/search_failures.py --ckpt "path/to/model.ckpt" --max_batches 50
```

### 2. [scripts/pca_embeddings.py](./scripts/pca_embeddings.py)
**Main Idea:** Performs PCA on token embeddings to visualize their structure in 1D, 2D, or 3D.

**Main Features:**
- **Semantic Clustering:** Shows how digits (0-9) cluster together vs. special tokens (+, =, #).
- **Embeddings Inspection:** Useful for detecting geometric patterns in learned numbers.

**Example:**
```bash
python scripts/pca_embeddings.py --ckpt "path/to/model.ckpt" --dims 2 --output "pca_visualization.png"
```

### 3. [scripts/plot_heatmap.py](./scripts/plot_heatmap.py)
**Main Idea:** Generates heatmaps from training/validation logs to visualize generalization across digit lengths (L) and operands (N).

**Main Features:**
- **Generalization Tracking:** Quickly see where the model fails as operands or digits increase.
- **Training Bounds:** Highlights the training range on the heatmap for easy OOD comparison.

**Example:**
```bash
python scripts/plot_heatmap.py --csv_path "logs/exp/val_results.csv" --metric val_acc_seq
```

## Key Technical Features

### Curriculum Learning
- **Start**: Epoch 0 begins with a base digit length (e.g., 1-3).
- **Progression**: Every epoch adds +1 to the max digit length.
- **Config**: `--curriculum_start` (default 3), `--steps_per_epoch` (default 1000).

### 2D Positional Encodings
We use 2D positional encodings to encode the position of each token in the input sequence.

Example for `123+456=...`:
- **P1**: Sequence index (1 for first operand, 2 for second, etc.)
- **P2**: Digit index (3-2-1-0 for alignment)
- **P3**: Segment identifier (1=Input, 2=Scratchpad, 3=Result)
