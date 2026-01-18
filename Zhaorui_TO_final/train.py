"""
2D Positional Addition Transformer Training Script.
Features experiment isolation, validation-only mode, and length generalization tracking.
"""

import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, Callback
from pytorch_lightning.loggers import TensorBoardLogger
import argparse
from rich.console import Console
from rich.table import Table

from model import GPTLightningModule
from data import AdditionDataModule


class ValidationTableCallback(Callback):
    def on_validation_epoch_end(self, trainer, pl_module):
        console = Console()
        table = Table(title=f"Validation Results (Epoch {trainer.current_epoch})")

        table.add_column("Dataset", justify="left", style="cyan", no_wrap=True)
        table.add_column("Token Acc", justify="right", style="green")
        table.add_column("Seq Accuracy", justify="right", style="magenta")
        table.add_column("Loss", justify="right", style="red")

        # Get validation names from datamodule
        val_names = getattr(trainer.datamodule, "val_names", [])
        if not val_names:
            return

        metrics = trainer.callback_metrics

        for i, name in enumerate(val_names):
            # Keys are typically val_acc_token/dataloader_idx_N
            # If there's only one dataloader, no suffix is added by PL sometimes?
            # But we force list of dataloaders, so suffixes should exist.

            suffix = f"/dataloader_idx_{i}"

            # Helper to safely get metric
            def get_m(key_base):
                # Try with suffix
                val = metrics.get(f"{key_base}{suffix}")
                if val is None and i == 0:
                    # Fallback for single dataloader case if it happens
                    val = metrics.get(key_base)
                return val

            token_acc = get_m("val_acc_token")
            seq_acc = get_m("val_acc_seq")
            loss = get_m("val_loss")

            if token_acc is not None:
                table.add_row(
                    name,
                    f"{token_acc:.4f}",
                    f"{seq_acc:.4f}" if seq_acc is not None else "N/A",
                    f"{loss:.4f}" if loss is not None else "N/A",
                )

        console.print(table)


def main():
    parser = argparse.ArgumentParser()
    # Experiment Management
    parser.add_argument(
        "--exp_name",
        type=str,
        default="default_exp",
        help="Name for isolating checkpoints and logs.",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default=None,
        help="Path to a specific checkpoint to load.",
    )
    parser.add_argument(
        "--validate_only",
        action="store_true",
        help="Run validation only on the specified checkpoint.",
    )

    # Hyperparameters
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--num_workers", type=int, default=4, help="Number of DataLoader workers"
    )
    parser.add_argument("--min_train_digits", type=int, default=1)
    parser.add_argument("--max_train_digits", type=int, default=7)
    parser.add_argument("--max_val_digits", type=int, default=15)
    parser.add_argument("--val_step", type=int, default=3)

    parser.add_argument("--max_iters", type=int, default=10000)
    parser.add_argument(
        "--steps_per_epoch",
        type=int,
        default=1000,
        help="Define length of one curriculum epoch.",
    )
    parser.add_argument("--curriculum_start", type=int, default=3)
    parser.add_argument("--eval_interval", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--n_embd", type=int, default=256)
    parser.add_argument("--n_head", type=int, default=8)
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--n_ffwd_width", type=int, default=4)
    parser.add_argument("--n_ffwd_depth", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--rope_theta", type=float, default=40000)
    parser.add_argument(
        "--pos_emb_type",
        type=str,
        default="rope",
        choices=["rope", "learned", "abc_mixed"],
        help="Type of positional embedding to use.",
    )
    args = parser.parse_args()

    pl.seed_everything(args.seed)

    # 1. Data Module
    dm = AdditionDataModule(
        min_train_digits=args.min_train_digits,
        max_train_digits=args.max_train_digits,
        max_val_digits=args.max_val_digits,
        val_step=args.val_step,
        batch_size=args.batch_size,
        curriculum_start=args.curriculum_start,
        num_workers=0 if args.smoke_test else args.num_workers,
    )
    dm.setup()

    # 2. Model Module
    if args.ckpt_path:
        # Load from checkpoint with hyperparams preserved
        model = GPTLightningModule.load_from_checkpoint(args.ckpt_path)
        print(f"✅ Loaded model from {args.ckpt_path} for validation.")
    else:
        model = GPTLightningModule(
            vocab_size=dm.vocab_size,
            n_embd=args.n_embd,
            n_head=args.n_head,
            n_layer=args.n_layer,
            dropout=args.dropout,
            learning_rate=args.learning_rate,
            n_ffwd_width=args.n_ffwd_width,
            n_ffwd_depth=args.n_ffwd_depth,
            total_steps=5 if args.smoke_test else args.max_iters,
            max_pos2=1500,
            eq_token=dm.stoi["="],
            rope_theta=args.rope_theta,
            pos_emb_type=args.pos_emb_type,
        )

    # 3. Trainer Setup
    exp_dir = os.path.join("experiments", args.exp_name)
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(exp_dir, "checkpoints"),
        filename="gpt-2d-add-{step:04d}-acc={val_avg_seq_acc:.4f}",
        every_n_train_steps=args.eval_interval,
        save_top_k=3,
        monitor="val_avg_seq_acc",
        mode="max",
        save_last=True,
    )

    lr_monitor = LearningRateMonitor(logging_interval="step")

    trainer_kwargs = {
        "max_steps": 5 if args.smoke_test else args.max_iters,
        "val_check_interval": 2 if args.smoke_test else args.eval_interval,
        "limit_val_batches": 2 if args.smoke_test else 50,
        "limit_train_batches": 2 if args.smoke_test else args.steps_per_epoch,
        "reload_dataloaders_every_n_epochs": 1,
        "callbacks": [checkpoint_callback, lr_monitor, ValidationTableCallback()],
        "accelerator": "auto",
        "devices": 1,
        "gradient_clip_val": args.grad_clip,
        "logger": TensorBoardLogger("logs", name=args.exp_name),
        # "compile": True,
    }

    trainer = pl.Trainer(**trainer_kwargs)
    trainer.compile_model = True

    # Handle Automatic Resumption
    if not args.ckpt_path and not args.validate_only:
        last_ckpt = os.path.join(exp_dir, "checkpoints", "last.ckpt")
        if os.path.exists(last_ckpt):
            args.ckpt_path = last_ckpt
            print(
                f"🔁 Resuming from last checkpoint for experiment '{args.exp_name}': {last_ckpt}"
            )

    # 4. Action
    if args.validate_only:
        if not args.ckpt_path:
            raise ValueError("Must provide --ckpt_path when using --validate_only.")
        trainer.validate(model, datamodule=dm, ckpt_path=args.ckpt_path)
    else:
        # Debug print
        batch = next(iter(dm.train_dataloader()))
        x, y, p1, p2 = batch
        print(f"\n--- Training Experiment: {args.exp_name} ---")

        def decode_and_mod(l):
            return "".join(
                [
                    str(dm.itos[i.item()])
                    if not isinstance(dm.itos[i.item()], str)
                    or not dm.itos[i.item()].isdigit()
                    else str(int(dm.itos[i.item()]) % 10)
                    for i in l
                ]
            )

        # Simple decode for debugging raw tokens
        decode_raw = lambda l: "".join([f"[{dm.itos[i.item()]}]" for i in l])
        print(f"Sample Input (mod 10): {decode_and_mod(x[0])}")
        print(f"Sample Input (raw):    {decode_raw(x[0])}")
        print("---------------------------\n")

        trainer.fit(model, datamodule=dm, ckpt_path=args.ckpt_path)

    # 5. Final Inference Test
    if not args.smoke_test:
        print("\n" + "="*60)
        print("INFERENCE TEST: Addition with Carry Propagation")
        print("="*60)
        
        model.eval()
        model.to("cpu")
    
        test_cases = [
            ("123", "456"),
            ("52836", "74359"),
            ("99", "1"),
            ("5", "7"),
            ("987654321", "123456789"),
        ]
        
        for n1_str, n2_str in test_cases:
            # Pad to same length (like training data does)
            L = max(len(n1_str), len(n2_str))
            n1_padded = n1_str.zfill(L)  # pad with leading zeros
            n2_padded = n2_str.zfill(L)
            
            prompt_str = f"{n1_padded}+{n2_padded}="
            tokens = [dm.stoi[c] for c in prompt_str]
            
            # Build pos1: [1,1,...,1] + [1] + [2,2,...,2] + [3]
            p1 = [1] * L + [1] + [2] * L + [3]
            
            # Build pos2: exactly like training
            # idx_1_L for n1, idx_1_L for n2, then results start at 1
            p2 = list(range(L, -1, -1)) + list(range(L, -1, -1))
            
            # Add offset
            offset = 50
            p2 = [p + offset for p in p2]
    
            x_in = torch.tensor([tokens], dtype=torch.long)
            p1_in = torch.tensor([p1], dtype=torch.long)
            p2_in = torch.tensor([p2], dtype=torch.long)
    
            # Generate L+2 tokens (to match training's idx_L_0 = [1, 2, ..., L+2])
            generated = model.generate(x_in, p1_in, p2_in, max_new_tokens=L+2)
            generated_tokens = generated[0][len(tokens):]
            
            # Decode: apply mod 10 and reverse
            result_digits = []
            for tok in generated_tokens:
                token_str = dm.itos[tok.item()]
                if token_str not in ["+", "="]:
                    result_digits.append(str(int(token_str) % 10))
            
            # Reverse because output is LSB-first
            predicted = "".join(reversed(result_digits)).lstrip("0") or "0"
            expected = str(int(n1_str) + int(n2_str))
            is_correct = "✓" if predicted == expected else "✗"
            
            print(f"\n{n1_str}+{n2_str}=")
            print(f"  Input (padded):  {prompt_str}")
            print(f"  Raw carry seq:   {[dm.itos[t.item()] for t in generated_tokens]}")
            print(f"  Predicted:       {predicted}")
            print(f"  Expected:        {expected}  {is_correct}")

if __name__ == "__main__":
    main()
