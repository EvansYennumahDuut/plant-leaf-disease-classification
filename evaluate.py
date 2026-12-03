"""Evaluate a trained model on the test set.

Metrics (Group 22 brief): Accuracy, Macro-F1, Precision, Recall,
Confusion Matrix and ROC-AUC. "diseased" is the positive class for ROC-AUC
and for the per-class precision/recall.

Usage:
    python evaluate.py --checkpoint runs/resnet50/best.pt
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

from common import count_parameters, get_device
from data import CLASS_NAMES, make_loaders
from models import build_model


@torch.no_grad()
def predict(model, loader, probs_fn, device, criterion=None):
    """Return (y_true, p_diseased, seconds_per_image, mean_loss_or_None)."""
    model.eval()
    y_true, y_prob, total_loss = [], [], 0.0
    start = time.perf_counter()
    for images, labels in loader:
        outputs = model(images.to(device, non_blocking=True))
        if criterion is not None:
            total_loss += criterion(outputs, labels.to(device)).item() * labels.size(0)
        y_prob.append(probs_fn(outputs)[:, 1].cpu())
        y_true.append(labels)
    elapsed = time.perf_counter() - start
    y_true = torch.cat(y_true).numpy()
    n = max(1, len(y_true))
    loss = total_loss / n if criterion is not None else None
    return y_true, torch.cat(y_prob).numpy(), elapsed / n, loss


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:  # only one class present (tiny subset)
        auc = float("nan")
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_precision": prec.mean(),
        "macro_recall": rec.mean(),
        "roc_auc": auc,
        "per_class": {
            name: {"precision": prec[i], "recall": rec[i], "f1": f1[i], "support": int(support[i])}
            for i, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def plot_confusion_matrix(cm, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    cm = np.array(cm)
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
        ax=axes[0], cmap="Blues", colorbar=False, values_format="d")
    axes[0].set_title("Counts")
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    ConfusionMatrixDisplay(norm, display_labels=CLASS_NAMES).plot(
        ax=axes[1], cmap="Blues", colorbar=False, values_format=".2%")
    axes[1].set_title("Normalised by true class")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(y_true, y_prob, auc, title, path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (diseased)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def evaluate_on_test(model, probs_fn, loader, device, out_dir: Path,
                     model_name: str, extra: dict | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true, y_prob, sec_per_img, _ = predict(model, loader, probs_fn, device)
    metrics = compute_metrics(y_true, y_prob)

    total, trainable = count_parameters(model)
    metrics.update({
        "model": model_name,
        "num_test_images": int(len(y_true)),
        "total_params": total,
        "trainable_params": trainable,
        "inference_ms_per_image": sec_per_img * 1000,
        "device": str(device),
        **(extra or {}),
    })

    y_pred = (y_prob >= 0.5).astype(int)
    report = classification_report(y_true, y_pred, labels=[0, 1],
                                   target_names=CLASS_NAMES, digits=4, zero_division=0)
    (out_dir / "classification_report.txt").write_text(report)
    pd.DataFrame({"y_true": y_true, "p_diseased": y_prob}).to_csv(
        out_dir / "test_predictions.csv", index=False)
    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump(_to_jsonable(metrics), f, indent=2)

    plot_confusion_matrix(metrics["confusion_matrix"], f"{model_name} - test set",
                          out_dir / "confusion_matrix.png")
    if not np.isnan(metrics["roc_auc"]):
        plot_roc(y_true, y_prob, metrics["roc_auc"], f"{model_name} - ROC (test)",
                 out_dir / "roc_curve.png")

    print(f"\n=== {model_name} test results ({len(y_true)} images) ===")
    print(report)
    print(f"Accuracy   {metrics['accuracy']:.4f}")
    print(f"Macro-F1   {metrics['macro_f1']:.4f}")
    print(f"Macro-P    {metrics['macro_precision']:.4f}")
    print(f"Macro-R    {metrics['macro_recall']:.4f}")
    print(f"ROC-AUC    {metrics['roc_auc']:.4f}")
    print(f"Confusion matrix [rows=true, cols=pred] {metrics['confusion_matrix']}")
    print(f"Saved results to {out_dir}")
    return metrics


def load_checkpoint(path: Path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model, _, probs_fn = build_model(cfg["model"], pretrained=False,
                                     freeze_backbone=cfg["freeze_backbone"],
                                     img_size=cfg["img_size"])
    model.load_state_dict(ckpt["model_state"])
    return model.to(device), probs_fn, cfg, ckpt


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    device = get_device()
    model, probs_fn, cfg, ckpt = load_checkpoint(args.checkpoint, device)
    loaders, _ = make_loaders(cfg["img_size"], args.batch_size, cfg["variant"],
                              cfg["subset"], cfg["seed"], args.workers, splits=("test",))
    extra = {"best_epoch": ckpt["epoch"], "train_seconds": ckpt.get("train_seconds"),
             "img_size": cfg["img_size"], "freeze_backbone": cfg["freeze_backbone"],
             "pretrained": not cfg["no_pretrained"], "subset": cfg["subset"]}
    history_file = args.checkpoint.parent / "history.json"
    if history_file.exists():
        hist = json.loads(history_file.read_text())
        extra.update(train_seconds=hist["train_seconds"], epochs_run=len(hist["history"]))
    evaluate_on_test(model, probs_fn, loaders["test"], device, args.checkpoint.parent,
                     cfg["model"], extra=extra)


if __name__ == "__main__":
    main()
