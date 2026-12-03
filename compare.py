"""Compare all trained models side by side.

Reads runs/<model>/test_metrics.json and test_predictions.csv for every model
that has been trained and writes to runs/comparison/:
    comparison.csv / comparison.md   metrics table
    roc_comparison.png               all ROC curves on one plot
    metrics_comparison.png           grouped bar chart of the metrics
    confusion_matrices.png           normalised confusion matrices side by side

Usage:
    python compare.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

from data import CLASS_NAMES
from models import MODEL_NAMES

DISPLAY = {"capsnet": "Capsule Network", "mobilenetv2": "MobileNetV2", "resnet50": "ResNet50"}
METRICS = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"),
           ("macro_precision", "Precision (macro)"), ("macro_recall", "Recall (macro)"),
           ("roc_auc", "ROC-AUC")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    results = {}
    for name in MODEL_NAMES:
        f = args.runs_dir / name / "test_metrics.json"
        if f.exists():
            results[name] = json.loads(f.read_text())
    if not results:
        raise SystemExit(f"No test_metrics.json found under {args.runs_dir}/<model>/. Train first.")
    missing = [m for m in MODEL_NAMES if m not in results]
    if missing:
        print(f"Note: no results yet for {', '.join(missing)}")

    out = args.runs_dir / "comparison"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, r in results.items():
        cm = np.array(r["confusion_matrix"])
        rows.append({
            "Model": DISPLAY[name],
            **{label: r[key] for key, label in METRICS},
            "Diseased recall": r["per_class"]["diseased"]["recall"],
            "Healthy recall": r["per_class"]["healthy"]["recall"],
            "FN (diseased missed)": int(cm[1, 0]),
            "FP (healthy flagged)": int(cm[0, 1]),
            "Params (M)": r["total_params"] / 1e6,
            "Inference (ms/img)": r["inference_ms_per_image"],
            "Train time (min)": (r.get("train_seconds") or float("nan")) / 60,
            "Input size": r.get("img_size"),
            "Test images": r["num_test_images"],
        })
    table = pd.DataFrame(rows)
    table.to_csv(out / "comparison.csv", index=False)
    md = table.to_markdown(index=False, floatfmt=".4f") if _has_tabulate() else table.to_string(index=False)
    (out / "comparison.md").write_text(md)
    with pd.option_context("display.width", 200, "display.max_columns", None,
                           "display.float_format", "{:.4f}".format):
        print(table.to_string(index=False))

    # ROC curves
    fig, ax = plt.subplots(figsize=(6, 6))
    for name, r in results.items():
        preds = args.runs_dir / name / "test_predictions.csv"
        if preds.exists():
            p = pd.read_csv(preds)
            fpr, tpr, _ = roc_curve(p["y_true"], p["p_diseased"])
            ax.plot(fpr, tpr, label=f"{DISPLAY[name]} (AUC = {r['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (diseased)")
    ax.set_title("ROC curves - test set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "roc_comparison.png", dpi=150)
    plt.close(fig)

    # Grouped bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.8 / len(results)
    x = np.arange(len(METRICS))
    for i, (name, r) in enumerate(results.items()):
        vals = [r[key] for key, _ in METRICS]
        bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=DISPLAY[name])
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(x, [label for _, label in METRICS])
    lowest = min(r[key] for r in results.values() for key, _ in METRICS
                 if not np.isnan(r[key]))
    ax.set_ylim(max(0.0, lowest - 0.05), 1.005)
    ax.set_ylabel("Score")
    ax.set_title("Test-set metrics by model")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(results), frameon=False)
    fig.tight_layout()
    fig.savefig(out / "metrics_comparison.png", dpi=150)
    plt.close(fig)

    # Confusion matrices
    fig, axes = plt.subplots(1, len(results), figsize=(4.5 * len(results), 4), squeeze=False)
    for ax, (name, r) in zip(axes[0], results.items()):
        cm = np.array(r["confusion_matrix"])
        norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        ConfusionMatrixDisplay(norm, display_labels=CLASS_NAMES).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format=".2%")
        ax.set_title(DISPLAY[name])
    fig.suptitle("Confusion matrices (normalised by true class)")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved comparison outputs to {out}")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
