import torch
from data_1dPE import AdditionDataModule
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min_digits", type=int, default=1)
    parser.add_argument("--max_digits", type=int, default=7)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--n_samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=202)
    parser.add_argument("--dataset_type", type=str, default="position_coupling")
    args = parser.parse_args()
    
    print(f"--- Data Inspection (L={args.min_digits}-{args.max_digits}, seed={args.seed}) ---")
    
    # Initialize DataModule
    dm = AdditionDataModule(
        min_train_digits=args.min_digits,
        max_train_digits=args.max_digits,
        batch_size=args.batch_size,
        curriculum_start=args.max_digits,  # Force max digits immediately for inspection
        seed=args.seed,
        dataset_type=args.dataset_type
    )
    dm.setup()
    
    # We need to manually set the max_digits if we want to test a specific range
    # effectively bypassing the curriculum start if needed, but here we set curriculum_start = max_digits
    loader = dm.train_dataloader()
    batch = next(iter(loader))
    x, y, pos = batch
    
    # Vocabulary for decoding
    itos = dm.itos
    
    def decode(indices):
        return "".join([itos[i.item()] for i in indices])
    
    print(f"\nBatch Shapes:")
    print(f"x:   {x.shape}")
    print(f"y:   {y.shape}")
    print(f"pos: {pos.shape}")
    
    for i in range(min(args.n_samples, x.shape[0])):
        print(f"\nSample {i}:")
        
        # Decode Equation
        seq_x = decode(x[i])
        seq_y = decode(y[i])
        print(f"x (Input):  {seq_x}")
        print(f"y (Target): {seq_y}")
        
        # Positional Encodings
        # We'll align them with x for visualization
        tokens_x = [itos[idx.item()] for idx in x[i]]
        pos_vals = pos[i].tolist()
        
        print("-" * 50)
        print(f"{'Digit':<6} | {'Position Coupling':<20}")
        print("-" * 50)
        for t, p_v in zip(tokens_x, pos_vals):
            print(f"{t:<6} | {p_v:<20}")
    
    print("\n✅ Inspection Complete")


if __name__ == "__main__":
    main()