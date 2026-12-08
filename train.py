"""CLI entry point for training and evaluating CED-ViT across seeds."""

from __future__ import annotations

import argparse

import numpy as np

from model import train_and_evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Calibrated Evidential Dynamic Vision Transformer"
    )
    parser.add_argument("--data_dir", type=str, required=True, help="Path to class folders")
    parser.add_argument("--num_classes", type=int, required=True, help="Number of defect classes")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--reg_weight", type=float, default=0.01)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    accuracies, eces, uncertainties = [], [], []

    for seed in args.seeds:
        print(f"=== Seed {seed} ===")
        metrics = train_and_evaluate(
            data_dir=args.data_dir,
            num_classes=args.num_classes,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            reg_weight=args.reg_weight,
            seed=seed,
        )
        accuracies.append(metrics["accuracy"])
        eces.append(metrics["ece"])
        uncertainties.append(metrics["mean_uncertainty"])

    if len(args.seeds) > 1:
        print(
            f"\nSummary ({len(args.seeds)} runs): "
            f"Acc = {np.mean(accuracies):.2f} +/- {np.std(accuracies):.2f}% | "
            f"ECE = {np.mean(eces):.4f} +/- {np.std(eces):.4f} | "
            f"u = {np.mean(uncertainties):.4f} +/- {np.std(uncertainties):.4f}"
        )


if __name__ == "__main__":
    main()
