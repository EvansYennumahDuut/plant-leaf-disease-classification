"""Count PlantVillage images per class and per healthy/diseased label.

Usage:
    python countimages.py                 # color variant
    python countimages.py --variant segmented
"""
import argparse

from data import CLASS_NAMES, DEFAULT_DATA_ROOT, scan_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="color", choices=["color", "grayscale", "segmented"])
    args = parser.parse_args()

    df = scan_dataset(DEFAULT_DATA_ROOT / args.variant)
    per_class = df.groupby(["source_class", "label"]).size().reset_index(name="images")
    per_class["label"] = per_class["label"].map(dict(enumerate(CLASS_NAMES)))

    print(f"PlantVillage ({args.variant}) - {len(per_class)} classes\n")
    print(per_class.to_string(index=False))

    counts = df["label"].value_counts().sort_index()
    print(f"\nTotal images: {len(df):,}")
    for label, n in counts.items():
        print(f"  {CLASS_NAMES[label]:<9} {n:>6,}  ({n / len(df):.1%})")
    print(f"  diseased:healthy ratio = {counts.get(1, 0) / max(counts.get(0, 1), 1):.2f}:1")


if __name__ == "__main__":
    main()
