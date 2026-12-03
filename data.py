"""PlantVillage data handling for binary healthy-vs-diseased classification.

The raw dataset has 38 "<Crop>___<Condition>" folders. Every folder ending in
"___healthy" is mapped to label 0 (healthy); every other folder to label 1
(diseased).

The train/val/test split (~70/15/15):
  * is grouped by physical leaf: PlantVillage contains several photos of the
    same leaf, and leaf-map.json says which. All photos of one leaf go to the
    same split, otherwise the test set would contain near-copies of training
    images and overstate accuracy (the dataset authors' own splits do this too);
  * is stratified on the original 38 classes, so every crop/disease appears
    proportionally in each split;
  * is saved to a CSV so all three models use exactly the same images.
"""
import json
import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "PlantVillage-Dataset" / "raw"
# Override with PLANT_SPLITS_DIR (the Colab notebook points it at Google Drive).
SPLITS_DIR = Path(os.environ.get("PLANT_SPLITS_DIR", PROJECT_ROOT / "splits"))

CLASS_NAMES = ["healthy", "diseased"]
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def label_for_class(class_name: str) -> int:
    return 0 if class_name.lower().endswith("___healthy") else 1


def leaf_id_for(file_name: str, class_name: str, leaf_map: dict) -> str:
    """Same lookup as the dataset's own loader (PlantVillage-Dataset/plant_village.py)."""
    ident = file_name.replace("_final_masked", "")
    if "___" in ident:
        ident = ident.split("___")[-1]
    ident = ident.split("copy")[0]
    for ext in (".jpg", ".JPG", ".png", ".PNG"):
        ident = ident.replace(ext, "")
    ident = ident.strip()
    suggestions = leaf_map.get(ident.lower().strip())
    if suggestions:
        if len(suggestions) == 1:
            return suggestions[0]
        for s in suggestions:
            if class_name in s:
                return s
    # Not in the map: treat the image as its own leaf.
    return f"{class_name}:::{ident}"


def scan_dataset(image_dir: Path, leaf_map_file: Path | None = None) -> pd.DataFrame:
    leaf_map = {}
    if leaf_map_file and Path(leaf_map_file).exists():
        leaf_map = json.loads(Path(leaf_map_file).read_text())
    rows = []
    for class_dir in sorted(p for p in image_dir.iterdir() if p.is_dir()):
        label = label_for_class(class_dir.name)
        for img in sorted(class_dir.iterdir()):
            if img.suffix.lower() in IMG_EXTENSIONS:
                rows.append({
                    "path": f"{class_dir.name}/{img.name}",
                    "label": label,
                    "source_class": class_dir.name,
                    "leaf_id": leaf_id_for(img.name, class_dir.name, leaf_map),
                })
    if not rows:
        raise FileNotFoundError(f"No images found under {image_dir}")
    return pd.DataFrame(rows)


def _group_split(df: pd.DataFrame, frac: float, seed: int):
    """Hold out ~frac of df, keeping leaves together and classes balanced."""
    n_splits = max(2, round(1 / frac))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    keep_idx, hold_idx = next(sgkf.split(df, df["source_class"], groups=df["leaf_id"]))
    return df.iloc[keep_idx], df.iloc[hold_idx]


def get_split(data_root: Path = DEFAULT_DATA_ROOT, variant: str = "color",
              val_frac: float = 0.15, test_frac: float = 0.15,
              seed: int = 42) -> pd.DataFrame:
    """Load the saved split for this variant, creating it on first use."""
    split_file = SPLITS_DIR / f"split_{variant}_seed{seed}.csv"
    if split_file.exists():
        return pd.read_csv(split_file)

    data_root = Path(data_root)
    leaf_map_file = data_root.parent / "leaf-map.json"
    if not leaf_map_file.exists():
        print(f"WARNING: {leaf_map_file} not found; splitting without leaf grouping.")
    df = scan_dataset(data_root / variant, leaf_map_file)
    train_val, test = _group_split(df, test_frac, seed)
    train, val = _group_split(train_val, val_frac / (1 - test_frac), seed)
    df = pd.concat([train.assign(split="train"), val.assign(split="val"),
                    test.assign(split="test")]).reset_index(drop=True)
    assert df.groupby("leaf_id")["split"].nunique().max() == 1, "leaf leaked across splits"

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(split_file, index=False)
    print(f"Created split file {split_file}")
    return df


def subsample(df: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Deterministic stratified subset (keeps >= 1 image per class per split)."""
    if frac >= 1.0:
        return df
    parts = []
    for _, group in df.groupby(["split", "source_class"]):
        n = max(1, round(len(group) * frac))
        parts.append(group.sample(n=n, random_state=seed))
    return pd.concat(parts).reset_index(drop=True)


def build_transforms(img_size: int, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class PlantLeafDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_dir: Path, transform):
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_dir / self.paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


def _worker_init(_):
    torch.set_num_threads(1)


def make_loaders(img_size: int, batch_size: int, variant: str = "color",
                 subset: float = 1.0, seed: int = 42, workers: int = 2,
                 data_root: Path = DEFAULT_DATA_ROOT,
                 splits: tuple[str, ...] = ("train", "val", "test")):
    df = subsample(get_split(data_root, variant, seed=seed), subset, seed)
    image_dir = Path(data_root) / variant
    if workers > 0:
        # Each worker is a separate process that loads torch; keep their
        # thread pools (and memory) small. Set before workers are spawned.
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
    loaders = {}
    for split in splits:
        part = df[df["split"] == split]
        ds = PlantLeafDataset(part, image_dir, build_transforms(img_size, split == "train"))
        # Non-persistent workers: only the loader currently in use holds
        # worker processes, which matters on machines with little RAM.
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=workers, pin_memory=torch.cuda.is_available(),
            worker_init_fn=_worker_init if workers > 0 else None)
    return loaders, df


def describe_split(df: pd.DataFrame) -> str:
    table = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    table.columns = [CLASS_NAMES[c] for c in table.columns]
    table["total"] = table.sum(axis=1)
    return table.reindex(["train", "val", "test"]).to_string()
