import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_log(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-log", required=True)
    parser.add_argument("--meta-log", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    runs = {
        "Baseline LSNet-T": load_log(args.baseline_log),
        "Meta-stage34": load_log(args.meta_log),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=160)
    colors = {"Baseline LSNet-T": "#4C78A8", "Meta-stage34": "#E45756"}
    plots = [
        ("test_acc1", "Top-1 Accuracy (%)", "Validation Top-1"),
        ("test_acc5", "Top-5 Accuracy (%)", "Validation Top-5"),
        ("test_loss", "Validation Loss", "Validation Loss"),
        ("train_loss", "Training Loss", "Training Loss"),
    ]

    for ax, (key, ylabel, title) in zip(axes.ravel(), plots):
        for name, rows in runs.items():
            epochs = [row["epoch"] + 1 for row in rows]
            values = [row[key] for row in rows]
            ax.plot(epochs, values, label=name, linewidth=2.0, color=colors[name])
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_xlim(1, 100)
        ax.legend(frameon=True, fontsize=9)

    fig.suptitle(
        "ImageNet-100 Training Curves: Baseline LSNet-T vs Meta-stage34",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])

    png_path = output_dir / "baseline_vs_meta_stage34_training_curves.png"
    pdf_path = output_dir / "baseline_vs_meta_stage34_training_curves.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")

    csv_path = output_dir / "baseline_vs_meta_stage34_metrics.csv"
    with csv_path.open("w") as f:
        f.write("model,epoch,train_loss,test_loss,test_acc1,test_acc5,n_parameters\n")
        for name, rows in runs.items():
            for row in rows:
                f.write(
                    f"{name},{row['epoch'] + 1},{row['train_loss']},"
                    f"{row['test_loss']},{row['test_acc1']},{row['test_acc5']},"
                    f"{row['n_parameters']}\n"
                )

    print(png_path)
    print(pdf_path)
    print(csv_path)


if __name__ == "__main__":
    main()
