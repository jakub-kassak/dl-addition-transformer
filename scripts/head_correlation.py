import torch
import torch.nn as nn
from addtr.model import GPTLightningModule
from addtr.data import AdditionDataModule
import argparse
from tqdm import tqdm
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import math
import numpy as np


class HeadCorrelationAnalyzer:
    def __init__(self, model):
        self.model = model
        self.n_layer = model.hparams.n_layer
        self.n_head = model.hparams.n_head
        self.total_heads = self.n_layer * self.n_head

    def compute_correlations(self, dataloader, device="cpu", max_batches=10):
        self.model.eval()
        self.model.to(device)

        # We will compute correlation incrementally:
        # corr(X, Y) = E[XY] - E[X]E[Y] / (std(X)std(Y))
        # We need sums for: X, X^2, XY

        sum_x = torch.zeros(self.total_heads, device=device)
        sum_x2 = torch.zeros(self.total_heads, device=device)
        sum_xy = torch.zeros(self.total_heads, self.total_heads, device=device)
        total_elements = 0

        with torch.no_grad():
            for i, batch in enumerate(
                tqdm(dataloader, desc="Collecting Attention", total=max_batches)
            ):
                if i >= max_batches:
                    break

                if len(batch) == 6:
                    idx, targets, p1, p2, p3, _ = batch
                else:
                    idx, targets, p1, p2, p3 = batch

                idx, p1, p2, p3 = [b.to(device) for b in [idx, p1, p2, p3]]

                # Forward pass getting attention weights
                # all_attn is a list of [L] tensors of shape (B, H, T, T)
                _, _, all_attn = self.model(idx, p1, p2, p3, return_weights=True)

                # Combine into (B, L*H, T*T)
                # We flatten only the attention spatial dimensions
                B, _, T, _ = all_attn[0].shape

                # stack all layers: (L, B, H, T, T) -> (B, L, H, T, T)
                attn_tensor = torch.stack(all_attn, dim=1)
                # flatten: (B, L*H, T*T)
                attn_flat = attn_tensor.view(B, self.total_heads, -1)

                # Incremental accumulation
                # We treat each position in each sequence as a sample point for correlation?
                # Or correlation of the flattened matrices?
                # Let's do correlation across the flattened vector [B * T * T]

                # Reshape to (B * T * T, total_heads) to treat all positions as samples
                # attn_flat: (B, total_heads, T*T) -> (B * T*T, total_heads)
                samples = attn_flat.permute(0, 2, 1).reshape(-1, self.total_heads)

                curr_n = samples.size(0)
                sum_x += samples.sum(dim=0)
                sum_x2 += (samples**2).sum(dim=0)
                sum_xy += samples.T @ samples

                total_elements += curr_n

        # Calculate final correlations
        mean_x = sum_x / total_elements
        var_x = (sum_x2 / total_elements) - (mean_x**2)
        std_x = torch.sqrt(torch.clamp(var_x, min=1e-9))

        # cov(X, Y) = E[XY] - E[X]E[Y]
        cov_xy = (sum_xy / total_elements) - (mean_x.unsqueeze(1) @ mean_x.unsqueeze(0))

        # corr(X, Y) = cov(X, Y) / (std(X) * std(Y))
        corr_matrix = cov_xy / (std_x.unsqueeze(1) @ std_x.unsqueeze(0))

        return corr_matrix.cpu().numpy()


def plot_correlation(corr_matrix, n_layer, n_head, save_path):
    labels = [f"L{l}H{h}" for l in range(n_layer) for h in range(n_head)]
    df = pd.DataFrame(corr_matrix, index=labels, columns=labels)

    plt.figure(figsize=(12, 10))
    sns.heatmap(df, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1)
    plt.title("Head Attention Correlation (Flattened Pattern)")
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Correlation heatmap saved to {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_batches", type=int, default=10)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--output", type=str, default="head_correlation.png")

    # Data config
    parser.add_argument("--min_digits", type=int, default=1)
    parser.add_argument("--max_digits", type=int, default=10)
    parser.add_argument("--min_operands", type=int, default=2)
    parser.add_argument("--max_operands", type=int, default=2)

    args = parser.parse_args()

    print(f"Loading model from {args.ckpt}...")
    model = GPTLightningModule.load_from_checkpoint(args.ckpt)

    dm = AdditionDataModule(
        min_train_digits=args.min_digits,
        max_train_digits=args.max_digits,
        min_operands=args.min_operands,
        max_operands=args.max_operands,
        max_val_digits=args.max_digits,
        max_val_operands=args.max_operands,
        batch_size=args.batch_size,
        explicit_carry=getattr(model.hparams, "explicit_carry", True),
    )
    dm.setup()
    val_loader = dm.val_dataloader()
    if isinstance(val_loader, list):
        val_loader = val_loader[0]

    analyzer = HeadCorrelationAnalyzer(model)
    corr_matrix = analyzer.compute_correlations(
        val_loader, device=args.device, max_batches=args.max_batches
    )

    plot_correlation(
        corr_matrix, model.hparams.n_layer, model.hparams.n_head, args.output
    )

    # Save CSV
    csv_path = args.output.replace(".png", ".csv")
    labels = [
        f"L{l}H{h}"
        for l in range(model.hparams.n_layer)
        for h in range(model.hparams.n_head)
    ]
    pd.DataFrame(corr_matrix, index=labels, columns=labels).to_csv(csv_path)
    print(f"Correlation data saved to {csv_path}")


if __name__ == "__main__":
    main()
