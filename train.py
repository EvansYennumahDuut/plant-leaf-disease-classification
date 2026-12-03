"""Train one model for healthy-vs-diseased leaf classification, then test it.

Usage examples:
    python train.py --model capsnet
    python train.py --model mobilenetv2 --epochs 10
    python train.py --model resnet50 --epochs 10
    # quick CPU run on 10% of the data with smaller images:
    python train.py --model resnet50 --subset 0.1 --img-size 128 --epochs 3

Outputs go to runs/<model>/: best.pt, history.json, training_curves.png,
plus the test-set results written by evaluate.py.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import count_parameters, get_device, set_seed
from data import describe_split, make_loaders
from evaluate import compute_metrics, evaluate_on_test, predict
from models import DEFAULT_IMG_SIZE, MODEL_NAMES, build_model


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=MODEL_NAMES)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None,
                   help="default: 1e-3 for capsnet / frozen backbones, 1e-4 for fine-tuning")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--img-size", type=int, default=None,
                   help="default: 64 for capsnet, 224 for the CNNs")
    p.add_argument("--variant", default="color", choices=["color", "grayscale", "segmented"])
    p.add_argument("--subset", type=float, default=1.0,
                   help="fraction of each split to use (e.g. 0.1 for quick CPU runs)")
    p.add_argument("--freeze-backbone", action="store_true",
                   help="train only the new classifier head (much faster on CPU)")
    p.add_argument("--no-pretrained", action="store_true",
                   help="do not load ImageNet weights for MobileNetV2/ResNet50")
    p.add_argument("--patience", type=int, default=3,
                   help="early-stop after this many epochs without val Macro-F1 improvement")
    p.add_argument("--no-amp", action="store_true",
                   help="disable mixed precision on GPU (always off for capsnet and on CPU)")
    p.add_argument("--workers", type=int, default=2,
                   help="data-loading processes; use 0 if you run out of memory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=50, help="batches between progress lines")
    p.add_argument("--out-dir", type=Path, default=Path("runs"))
    args = p.parse_args()

    args.img_size = args.img_size or DEFAULT_IMG_SIZE[args.model]
    if args.lr is None:
        args.lr = 1e-3 if (args.model == "capsnet" or args.freeze_backbone) else 1e-4
    return args


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, log_every,
                    scaler=None):
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    start = time.perf_counter()
    for i, (images, labels) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler is not None):
            outputs = model(images)
            loss = criterion(outputs, labels)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        seen += labels.size(0)
        if i % log_every == 0 or i == len(loader):
            rate = seen / (time.perf_counter() - start)
            eta = (len(loader.dataset) - seen) / max(rate, 1e-9)
            print(f"  epoch {epoch} [{i}/{len(loader)}] loss {total_loss / seen:.4f} "
                  f"acc {correct / seen:.4f} | {rate:.1f} img/s, epoch ETA {eta / 60:.1f} min",
                  flush=True)
    return total_loss / seen, correct / seen


def validate(model, loader, criterion, probs_fn, device):
    y_true, y_prob, _, loss = predict(model, loader, probs_fn, device, criterion)
    return loss, compute_metrics(y_true, y_prob)


def plot_history(history, title, path):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], "o-", label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], "o-", label="val")
    axes[0].set_title("Loss")
    axes[1].plot(epochs, [h["train_acc"] for h in history], "o-", label="train acc")
    axes[1].plot(epochs, [h["val_acc"] for h in history], "o-", label="val acc")
    axes[1].plot(epochs, [h["val_macro_f1"] for h in history], "o-", label="val Macro-F1")
    axes[1].set_title("Accuracy / Macro-F1")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    out_dir = args.out_dir / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    loaders, df = make_loaders(args.img_size, args.batch_size, args.variant,
                               args.subset, args.seed, args.workers)
    print(f"Device: {device}\nImages per split:\n{describe_split(df)}\n")

    model, criterion, probs_fn = build_model(
        args.model, pretrained=not args.no_pretrained,
        freeze_backbone=args.freeze_backbone, img_size=args.img_size)
    model = model.to(device)
    total, trainable = count_parameters(model)
    print(f"{args.model}: {total:,} parameters ({trainable:,} trainable), "
          f"input {args.img_size}x{args.img_size}, lr {args.lr}")

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = device.type == "cuda" and args.model != "capsnet" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    if use_amp:
        print("Mixed precision (AMP) enabled")

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    history, best_f1, best_epoch, stale = [], -1.0, 0, 0
    train_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, loaders["train"], criterion, optimizer,
                                          device, epoch, args.log_every, scaler)
        val_loss, vm = validate(model, loaders["val"], criterion, probs_fn, device)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": val_loss, "val_acc": vm["accuracy"],
                        "val_macro_f1": vm["macro_f1"], "val_roc_auc": vm["roc_auc"]})
        print(f"Epoch {epoch}/{args.epochs}: train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {vm['accuracy']:.4f} "
              f"Macro-F1 {vm['macro_f1']:.4f} AUC {vm['roc_auc']:.4f}")

        if vm["macro_f1"] > best_f1:
            best_f1, best_epoch, stale = vm["macro_f1"], epoch, 0
            torch.save({"model_state": model.state_dict(), "config": config,
                        "epoch": epoch, "val_macro_f1": best_f1,
                        "train_seconds": time.perf_counter() - train_start},
                       out_dir / "best.pt")
            print(f"  saved new best model (val Macro-F1 {best_f1:.4f})")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping: no improvement for {args.patience} epochs.")
                break

    train_seconds = time.perf_counter() - train_start
    with open(out_dir / "history.json", "w") as f:
        json.dump({"config": config, "history": history, "best_epoch": best_epoch,
                   "train_seconds": train_seconds}, f, indent=2)
    plot_history(history, f"{args.model} training", out_dir / "training_curves.png")

    # Test the best checkpoint, not the last epoch.
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    evaluate_on_test(model, probs_fn, loaders["test"], device, out_dir, args.model,
                     extra={"best_epoch": best_epoch, "train_seconds": train_seconds,
                            "epochs_run": len(history), "img_size": args.img_size,
                            "freeze_backbone": args.freeze_backbone,
                            "pretrained": not args.no_pretrained,
                            "subset": args.subset})


if __name__ == "__main__":
    main()
