import torch
import torch.nn.functional as F
import argparse
import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm


def load_model(ckpt_path, encoding_type, device):
    """Load model from checkpoint - import correct model class based on encoding type"""
    print(f"Loading {encoding_type.upper()} model from {ckpt_path}...")
    
    # Clear module cache to ensure fresh imports
    if 'model' in sys.modules:
        del sys.modules['model']
    if 'model_1d' in sys.modules:
        del sys.modules['model_1d']
    
    if encoding_type == "1d":
        from model_1d import GPTLightningModule
        print("✓ Using 1D positional encoding model class")
        
    elif encoding_type == "2d":
        from model import GPTLightningModule
        print("✓ Using 2D positional encoding model class")
        
    else:
        raise ValueError(f"Unknown encoding_type: {encoding_type}")
    
    # Debug: Verify correct module
    print(f"  Model class from module: {GPTLightningModule.__module__}")
    
    # Load checkpoint - PyTorch Lightning handles hyperparameters automatically
    model = GPTLightningModule.load_from_checkpoint(ckpt_path, map_location=device)
    model.to(device)
    model.eval()
    model.freeze()
    
    # For 1D models, print the pos_emb_type if available
    if encoding_type == "1d" and hasattr(model, 'hparams') and 'pos_emb_type' in model.hparams:
        print(f"  Position embedding type: {model.hparams.pos_emb_type}")
    
    return model


def inference_1d(model, n1_str, n2_str, dataset_type="absolute", offset_range=20, verbose=False):
    """Inference for 1D positional encoding models"""
    device = model.device

    # Prepare vocab
    chars = [str(i) for i in range(10)] + ["+", "=", "#"]
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    # Ensure both operands have the same length (pad with zeros)
    L = max(len(n1_str), len(n2_str))
    n1_str = f"{n1_str:0>{L}}"
    n2_str = f"{n2_str:0>{L}}"

    # Construct Tokens
    prompt_str = f"{n1_str}+{n2_str}="
    tokens = [stoi[c] for c in prompt_str]
    x = torch.tensor(tokens).unsqueeze(0).to(device)

    # Construct Position Encoding
    offset = np.random.randint(0, offset_range)
    
    if dataset_type == "absolute":
        pos = list(range(len(tokens)))
        pos = [p + offset for p in pos]
    elif dataset_type == "position_coupling":
        pos_n1 = list(range(L, 0, -1))
        pos_plus = [0]
        pos_n2 = list(range(L, 0, -1))
        pos_eq = [0]
        pos = pos_n1 + pos_plus + pos_n2 + pos_eq
        pos = [p + offset for p in pos]
    else:
        raise ValueError(f"Unknown dataset_type: {dataset_type}")
    
    pos_tensor = torch.tensor([pos]).to(device)

    # Generation
    result_digits = []
    
    if dataset_type == "position_coupling":
        next_pos_vals = [i + offset for i in range(1, L + 2)]
    else:
        next_pos_vals = [len(tokens) + i + offset for i in range(L + 1)]

    for step, next_pos in enumerate(next_pos_vals):
        with torch.no_grad():
            output = model(x, pos_tensor)
            if isinstance(output, tuple):
                logits = output[0]
            else:
                logits = output

        last_logits = logits[0, -1, :]
        probs = F.softmax(last_logits, dim=0)
        next_token_id = torch.argmax(probs, dim=0)
        next_token = itos[next_token_id.item()]
        result_digits.append(next_token)

        x = torch.cat([x, next_token_id.view(1, 1)], dim=1)
        pos_tensor = torch.cat([pos_tensor, torch.tensor([[next_pos]], device=device)], dim=1)

    # Check correctness
    final_res_str = "".join(result_digits[::-1])
    try:
        final_res = int(final_res_str) if final_res_str else 0
    except:
        final_res = -1  # Invalid
    correct_res = int(n1_str) + int(n2_str)
    
    is_correct = (final_res == correct_res)
    
    if verbose:
        print(f"{n1_str} + {n2_str} = {final_res} (Expected: {correct_res}) {'✅' if is_correct else '❌'}")
    
    return is_correct


def inference_2d(model, n1_str, n2_str, offset_range=20, verbose=False):
    """Inference for 2D positional encoding models"""
    device = model.device

    # Prepare vocab (may include carry tokens 10-19)
    chars = [str(i) for i in range(20)] + ["+", "="]
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    L = max(len(n1_str), len(n2_str))
    n1_str = f"{n1_str:0>{L}}"
    n2_str = f"{n2_str:0>{L}}"

    prompt_str = f"{n1_str}+{n2_str}="
    tokens = [stoi[c] for c in prompt_str]
    x = torch.tensor(tokens).unsqueeze(0).to(device)

    # Construct Pos1 (Roles): n1->1, +->1, n2->2, =->2
    p1_n1 = [1] * len(n1_str)
    p1_plus = [1]
    p1_n2 = [2] * len(n2_str)
    p1_eq = [2]
    p1_seq = p1_n1 + p1_plus + p1_n2 + p1_eq
    pos1 = torch.tensor(p1_seq).unsqueeze(0).to(device)

    # Construct Pos2 (Significance/Column) with Random Offset
    offset = np.random.randint(0, offset_range)
    p2_n1 = [i + 1 + offset for i in range(len(n1_str))][::-1]
    p2_plus = [0 + offset]
    p2_n2 = [i + 1 + offset for i in range(len(n2_str))][::-1]
    p2_eq = [0 + offset]
    p2_seq = p2_n1 + p2_plus + p2_n2 + p2_eq
    pos2 = torch.tensor(p2_seq).unsqueeze(0).to(device)

    # Generation
    result_digits = []
    next_pos2_vals = [i + offset for i in range(1, L + 2)]

    for step, next_p2 in enumerate(next_pos2_vals):
        with torch.no_grad():
            output = model(x, pos1, pos2)
            if isinstance(output, tuple):
                logits = output[0]
            else:
                logits = output

        last_logits = logits[0, -1, :]
        probs = F.softmax(last_logits, dim=0)
        next_token_id = torch.argmax(probs, dim=0)
        next_token = itos[next_token_id.item()]
        result_digits.append(next_token)

        x = torch.cat([x, next_token_id.view(1, 1)], dim=1)
        pos1 = torch.cat([pos1, torch.tensor([[3]], device=device)], dim=1)
        pos2 = torch.cat([pos2, torch.tensor([[next_p2]], device=device)], dim=1)

    # Check correctness
    final_res_str = "".join([str(int(d) % 10) for d in result_digits])
    try:
        final_res = int(final_res_str[::-1])
    except:
        final_res = -1
    correct_res = int(n1_str) + int(n2_str)
    
    is_correct = (final_res == correct_res)
    
    if verbose:
        print(f"{n1_str} + {n2_str} = {final_res} (Expected: {correct_res}) {'✅' if is_correct else '❌'}")
    
    return is_correct


def batch_test_model(model, encoding_type, dataset_type, min_length, max_length, 
                     num_samples_per_length=100):
    """
    Test model across different digit lengths
    
    Args:
        model: Loaded model
        encoding_type: "1d" or "2d"
        dataset_type: "absolute" or "position_coupling" (for 1D models only)
        min_length: Minimum digit length to test
        max_length: Maximum digit length to test
        num_samples_per_length: Number of test samples per length
    
    Returns:
        results: Dict with lengths as keys and accuracy as values
    """
    results = {}
    
    # Get pos_emb_type info for 1D models
    pos_emb_info = ""
    if encoding_type == "1d" and hasattr(model, 'hparams') and 'pos_emb_type' in model.hparams:
        pos_emb_info = f" [{model.hparams.pos_emb_type.upper()}]"
    
    print(f"\nTesting {encoding_type.upper()}{pos_emb_info} model ({dataset_type if encoding_type=='1d' else 'role+coupling'})")
    print(f"Length range: {min_length} to {max_length}")
    
    for L in tqdm(range(min_length, max_length + 1), desc="Testing lengths"):
        correct = 0
        total = num_samples_per_length
        
        for _ in range(num_samples_per_length):
            # Generate random L-digit numbers as strings directly (avoids overflow)
            n1_str = ''.join([str(np.random.randint(0, 10)) for _ in range(L)])
            n2_str = ''.join([str(np.random.randint(0, 10)) for _ in range(L)])
            
            try:
                if encoding_type == "1d":
                    is_correct = inference_1d(model, n1_str, n2_str, 
                                             dataset_type=dataset_type, 
                                             verbose=False)
                elif encoding_type == "2d":
                    is_correct = inference_2d(model, n1_str, n2_str, 
                                             verbose=False)
                else:
                    raise ValueError(f"Unknown encoding_type: {encoding_type}")
                
                if is_correct:
                    correct += 1
            except Exception as e:
                # If inference fails, count as incorrect
                if L <= 10:  # Only print errors for small lengths
                    print(f"Error at L={L}: {e}")
                pass
        
        accuracy = correct / total
        results[L] = accuracy
        
    return results


def run_all_experiments(model_configs, output_dir, min_length=1, max_length=60, 
                       num_samples=100, device='cpu'):
    """
    Run batch testing on all models and save results
    
    Args:
        model_configs: List of dicts with keys: 'name', 'ckpt_path', 'encoding_type', 'dataset_type' (for 1D)
        output_dir: Directory to save results
        min_length: Minimum digit length
        max_length: Maximum digit length
        num_samples: Number of samples per length
        device: Device to run on
    """
    os.makedirs(output_dir, exist_ok=True)
    all_results = {}
    
    for config in model_configs:
        name = config['name']
        ckpt_path = config['ckpt_path']
        encoding_type = config['encoding_type']
        dataset_type = config.get('dataset_type', None)  # Only needed for 1D models
        
        print(f"\n{'='*80}")
        print(f"Testing: {name}")
        print(f"Checkpoint: {ckpt_path}")
        print(f"Encoding Type: {encoding_type}")
        if dataset_type:
            print(f"Dataset Type: {dataset_type}")
        print(f"{'='*80}")
        
        # Load model with correct class based on encoding_type
        # The pos_emb_type is automatically loaded from the checkpoint's hyperparameters
        model = load_model(ckpt_path, encoding_type, device)
        
        # Run batch testing
        results = batch_test_model(
            model, 
            encoding_type, 
            dataset_type,
            min_length, 
            max_length, 
            num_samples_per_length=num_samples
        )
        
        all_results[name] = results
        
        # Save individual results
        result_file = os.path.join(output_dir, f"{name}_results.json")
        with open(result_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"✅ Saved results to {result_file}")
        
        # Clean up
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Save all results
    all_results_file = os.path.join(output_dir, "all_results.json")
    with open(all_results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✅ All results saved to {all_results_file}")
    
    return all_results


def plot_generalization_curves(results_dict, train_max_length, output_path, 
                               title="Length Generalization: Addition Task"):
    """
    Plot length generalization curves for all models
    
    Args:
        results_dict: Dict of {model_name: {length: accuracy}}
        train_max_length: Maximum training length (for vertical line)
        output_path: Path to save the plot
        title: Plot title
    """
    plt.figure(figsize=(14, 8))
    
    # Color palette for different model types
    colors_1d = sns.color_palette("Blues", 4)
    colors_2d = sns.color_palette("Reds", 6)
    
    # Separate 1D and 2D models for legend organization
    models_1d = []
    models_2d = []
    
    for model_name in results_dict.keys():
        if "1D" in model_name:
            models_1d.append(model_name)
        else:
            models_2d.append(model_name)
    
    # Plot 1D models
    for idx, model_name in enumerate(models_1d):
        results = results_dict[model_name]
        lengths = sorted([int(k) for k in results.keys()])
        accuracies = [results[l] * 100 for l in lengths]  # Convert to percentage
        
        plt.plot(lengths, accuracies, marker='o', linewidth=2, 
                markersize=4, label=model_name, color=colors_1d[idx % len(colors_1d)],
                linestyle='-', alpha=0.8)
    
    # Plot 2D models
    for idx, model_name in enumerate(models_2d):
        results = results_dict[model_name]
        lengths = sorted([int(k) for k in results.keys()])
        accuracies = [results[l] * 100 for l in lengths]
        
        plt.plot(lengths, accuracies, marker='s', linewidth=2.5, 
                markersize=5, label=model_name, color=colors_2d[idx % len(colors_2d)],
                linestyle='--', alpha=0.9)
    
    # Add vertical line at training max
    plt.axvline(x=train_max_length, color='black', linestyle=':', linewidth=2, 
                label=f'Training Max (L={train_max_length})', alpha=0.7)
    
    # Add shaded region for training distribution
    plt.axvspan(0, train_max_length, alpha=0.1, color='green')
    
    # Formatting
    plt.xlabel('Number of Digits (L)', fontsize=14, fontweight='bold')
    plt.ylabel('Sequence Accuracy (%)', fontsize=14, fontweight='bold')
    plt.title(title, fontsize=16, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(loc='best', fontsize=10, framealpha=0.9)
    plt.ylim(-5, 105)
    
    max_length = max([int(max(results_dict[m].keys())) for m in results_dict])
    plt.xlim(0, max_length + 2)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Plot saved to {output_path}")
    plt.close()


def create_summary_table(results_dict, train_max_length, output_path):
    """
    Create a summary table with key metrics
    
    Args:
        results_dict: Dict of {model_name: {length: accuracy}}
        train_max_length: Maximum training length
        output_path: Path to save the table
    """
    summary_data = []
    
    for model_name, results in results_dict.items():
        # Convert string keys to int
        results_int = {int(k): v for k, v in results.items()}
        
        # In-distribution accuracy (average over training lengths)
        in_dist_acc = np.mean([results_int[l] for l in results_int if l <= train_max_length])
        
        # Generalization accuracy (average over unseen lengths)
        gen_lengths = [l for l in results_int if l > train_max_length]
        gen_acc = np.mean([results_int[l] for l in gen_lengths]) if gen_lengths else 0
        
        # Find breakdown point (first length where accuracy < 0.9)
        breakdown_point = None
        for l in sorted(results_int.keys()):
            if results_int[l] < 0.9:
                breakdown_point = l
                break
        
        summary_data.append({
            'Model': model_name,
            'In-Dist Acc': f"{in_dist_acc*100:.1f}%",
            'Gen Acc': f"{gen_acc*100:.1f}%",
            'Breakdown Point': breakdown_point if breakdown_point else f">{max(results_int.keys())}"
        })
    
    # Save as CSV
    import pandas as pd
    df = pd.DataFrame(summary_data)
    df.to_csv(output_path, index=False)
    print(f"✅ Summary table saved to {output_path}")
    print("\n" + df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Batch testing for addition models")
    parser.add_argument("--config", type=str, required=True, 
                       help="Path to JSON config file with model specifications")
    parser.add_argument("--output_dir", type=str, default="batch_test_results",
                       help="Directory to save results")
    parser.add_argument("--min_length", type=int, default=1,
                       help="Minimum digit length to test")
    parser.add_argument("--max_length", type=int, default=60,
                       help="Maximum digit length to test")
    parser.add_argument("--num_samples", type=int, default=100,
                       help="Number of samples per length")
    parser.add_argument("--train_max", type=int, default=7,
                       help="Maximum training length (for plotting)")
    args = parser.parse_args()
    
    # Device selection
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    
    # Load model configurations
    with open(args.config, 'r') as f:
        model_configs = json.load(f)
    
    print(f"\nLoaded {len(model_configs)} model configurations")
    
    # Run all experiments
    all_results = run_all_experiments(
        model_configs,
        args.output_dir,
        min_length=args.min_length,
        max_length=args.max_length,
        num_samples=args.num_samples,
        device=device
    )
    
    # Plot results
    plot_path = os.path.join(args.output_dir, "length_generalization_curves.png")
    plot_generalization_curves(all_results, args.train_max, plot_path)
    
    # Create summary table
    table_path = os.path.join(args.output_dir, "summary_table.csv")
    create_summary_table(all_results, args.train_max, table_path)
    
    print("\n" + "="*80)
    print("✅ Batch testing completed!")
    print(f"📁 Results saved in: {args.output_dir}")
    print("="*80)


if __name__ == "__main__":
    main()

# python batch_test.py --config test_configs.json --output_dir batch_test_results --min_length 1 --max_length 60 --num_samples 100 --train_max 10