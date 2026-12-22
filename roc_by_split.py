"""ROC curves of one trained model on the train, val and test splits.

Draws one panel per split. All images, including the training ones, are scored
with the evaluation transforms (no augmentation), so the splits are comparable.
Existing <name>_<split>_predictions.csv files in --out are reused.

Usage:
    python roc_by_split.py --checkpoint runs/resnet50/best.pt --name resnet50 --out runs/resnet50
    python roc_by_split.py --name resnet50 --out results/models/resnet50   # redraw only
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

SPLIT_TITLES = {"train": "Training set", "val": "Validation set", "test": "Test set"}


def score_split(checkpoint: Path, split: str, data_root, batch_size: int,
                workers: int) -> pd.DataFrame:
    from torch.utils.data import DataLoader

    from common import get_device
    from data import DEFAULT_DATA_ROOT, build_transforms, make_loaders
    from evaluate import load_checkpoint, predict

    device = get_device()
    model, probs_fn, cfg, _ = load_checkpoint(checkpoint, device)
    loaders, _ = make_loaders(cfg["img_size"], batch_size, cfg["variant"], cfg["subset"],
                              cfg["seed"], workers, data_root=data_root or DEFAULT_DATA_ROOT,
                              splits=(split,))
    dataset = loaders[split].dataset
    dataset.transform = build_transforms(cfg["img_size"], train=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    y_true, y_prob, _, _ = predict(model, loader, probs_fn, device)
    return pd.DataFrame({"y_true": y_true, "p_diseased": y_prob})


def plot_splits(frames: dict, title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, len(frames), figsize=(5 * len(frames), 5.4), squeeze=False)
    for ax, (split, df) in zip(axes[0], frames.items()):
        auc = roc_auc_score(df["y_true"], df["p_diseased"])
        fpr, tpr, _ = roc_curve(df["y_true"], df["p_diseased"], drop_intermediate=False)
        shown = "> 0.999999" if auc > 0.999999 else f"= {auc:.6f}"
        ax.plot([0, 1], [0, 1], "--", color="0.5", lw=1)
        ax.plot(fpr, tpr, color="#1f5fa8", lw=2)
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), aspect="equal",
               xlabel="False positive rate", ylabel="True positive rate")
        ax.set_title(f"{SPLIT_TITLES[split]} ({len(df):,} images)\nAUC {shown}")
        ax.grid(alpha=0.25)
        zoom = ax.inset_axes([0.42, 0.17, 0.5, 0.5])
        zoom.plot(fpr, tpr, color="#1f5fa8", lw=2)
        zoom.set(xlim=(-0.001, 0.05), ylim=(0.95, 1.001))
        zoom.set_title("Zoom: top-left corner", fontsize=9)
        zoom.tick_params(labelsize=8)
        zoom.grid(alpha=0.25)
        print(f"{split}: n={len(df)} ROC-AUC={auc:.8f}")
    fig.suptitle(f"{title}: ROC curves", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, help="needed only for splits not scored yet")
    p.add_argument("--name", required=True, help="prefix for the output files")
    p.add_argument("--title", help="chart title (default: --name)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--splits", nargs="+", choices=list(SPLIT_TITLES), default=list(SPLIT_TITLES))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    frames = {}
    for split in args.splits:
        csv = args.out / f"{args.name}_{split}_predictions.csv"
        if not csv.exists():
            if args.checkpoint is None:
                p.error(f"{csv} not found; pass --checkpoint to create it")
            score_split(args.checkpoint, split, args.data_root, args.batch_size,
                        args.workers).to_csv(csv, index=False)
        frames[split] = pd.read_csv(csv)
    plot_splits(frames, args.title or args.name, args.out / f"{args.name}_roc_by_split.png")


if __name__ == "__main__":
    main()
