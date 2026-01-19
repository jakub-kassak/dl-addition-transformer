import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import argparse


def load_data(experiments_root="experiments"):
    results = []

    # Find all val_results.csv
    csv_files = glob.glob(os.path.join(experiments_root, "*", "val_results.csv"))

    print(f"Found {len(csv_files)} validation result files.")

    for csv_file in csv_files:
        exp_name = os.path.basename(os.path.dirname(csv_file))
        try:
            df = pd.read_csv(csv_file)

            # Check for necessary columns
            required_cols = {"L", "N", "val_acc_seq", "config_name"}
            if not required_cols.issubset(df.columns):
                pass

            # Filter for Two Operand (N=2)
            if "N" in df.columns:
                df = df[df["N"] == 2]

            if df.empty:
                continue

            # We might have duplicates if validation was run multiple times.
            # We want the LATEST validation result for each Length (L).
            df_latest = df.drop_duplicates(subset=["L"], keep="last")

            # Sort by Length for plotting
            df_latest = df_latest.sort_values("L")

            results.append((exp_name, df_latest))

        except Exception as e:
            print(f"Error reading {csv_file}: {e}")

    return results


def plot_accuracy_curves(results, output_file="validation_two_operand.png"):
    plt.figure(figsize=(12, 8))

    for exp_name, df in results:
        plt.plot(df["L"], df["val_acc_seq"], marker="o", label=exp_name)

    plt.xlabel("Length (Digits)", fontsize=12)
    plt.ylabel("Sequence Accuracy", fontsize=12)
    plt.title("Validation Accuracy vs Length (2 Operands)", fontsize=14)
    # Put legend outside to avoid blocking lines
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", borderaxespad=0.0)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.ylim(-0.05, 1.05)

    # Add training range shading
    plt.axvspan(0, 10, color="gray", alpha=0.1, label="Training Range (0-10)")

    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", borderaxespad=0.0)
    plt.tight_layout()

    plt.savefig(output_file, dpi=300)
    print(f"Curve plot saved to {output_file}")
    plt.close()


def plot_max_len_bar(results, output_file="validation_max_len_90.png", log_x=False):
    plt.figure(figsize=(12, 8))

    data = []
    for exp_name, df in results:
        # Filter where accuracy > 0.9
        high_acc = df[df["val_acc_seq"] > 0.90]
        if not high_acc.empty:
            max_len = high_acc["L"].max()
        else:
            max_len = 0
        data.append({"Experiment": exp_name, "Max Length": max_len})

    if not data:
        print("No data suitable for bar plot.")
        return

    df_bar = pd.DataFrame(data)
    # Sort for better visualization
    df_bar = df_bar.sort_values("Max Length", ascending=True)

    plt.barh(df_bar["Experiment"], df_bar["Max Length"], color="skyblue")

    # Add training range shading
    # For log scale, start from 0.1 since 0 is not valid
    span_start = 0.1 if log_x else 0
    plt.axvspan(span_start, 10, color="gray", alpha=0.1, label="Training Range (0-10)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", borderaxespad=0.0)

    if log_x:
        plt.xscale("log")

    plt.xlabel("Max Length with >90% Sequence Accuracy", fontsize=12)
    plt.ylabel("Experiment", fontsize=12)
    plt.title("Generalization Performance (2 Operands)", fontsize=14)
    plt.grid(axis="x", linestyle="--", linewidth=0.5)
    plt.tight_layout()

    plt.savefig(output_file, dpi=300)
    print(f"Bar plot saved to {output_file}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot validation results.")
    parser.add_argument(
        "--root", type=str, default="experiments", help="Experiments root directory."
    )
    parser.add_argument(
        "--log_x", action="store_true", help="Use log scale for x-axis in bar plot."
    )
    args = parser.parse_args()

    results = load_data(args.root)
    if not results:
        print("No results found.")
        return

    plot_accuracy_curves(results)
    plot_max_len_bar(results, log_x=args.log_x)


if __name__ == "__main__":
    main()
