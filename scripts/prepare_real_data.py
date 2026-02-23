from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import yaml
from sklearn.model_selection import train_test_split


VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare ImageFolder dataset from CSV and update config class_names/num_classes. "
            "CSV must contain: image,label and optionally split."
        )
    )
    parser.add_argument("--csv", required=True, help="Path to metadata CSV.")
    parser.add_argument("--images-root", default=".", help="Base folder for relative image paths in CSV.")
    parser.add_argument("--data-root", default="data", help="Output dataset root.")
    parser.add_argument("--config", default="configs/default.yaml", help="Config file to update.")
    parser.add_argument("--image-col", default="image", help="CSV column name for image path.")
    parser.add_argument("--label-col", default="label", help="CSV column name for class label.")
    parser.add_argument("--split-col", default="split", help="CSV column name for split if already present.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation ratio if split column is missing.")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test ratio if split column is missing.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split.")
    parser.add_argument(
        "--clear-data-root",
        action="store_true",
        help="Delete existing train/val/test folders under data-root before preparing.",
    )
    return parser.parse_args()


def normalize_split(split: str) -> str:
    split_map = {
        "train": "train",
        "tr": "train",
        "val": "val",
        "valid": "val",
        "validation": "val",
        "dev": "val",
        "test": "test",
        "te": "test",
    }
    key = split.strip().lower()
    if key not in split_map:
        raise ValueError(f"Invalid split value: '{split}'. Use train/val/test.")
    return split_map[key]


def safe_label(label: str) -> str:
    value = " ".join(label.strip().split())
    if not value:
        raise ValueError("Empty label found in CSV.")
    for ch in ['<', '>', ':', '"', "/", "\\", "|", "?", "*"]:
        value = value.replace(ch, "_")
    return value


def read_rows(args: argparse.Namespace) -> list[dict]:
    csv_path = Path(args.csv)
    images_root = Path(args.images_root)
    rows: list[dict] = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {args.image_col, args.label_col}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")

        has_split_col = args.split_col in (reader.fieldnames or [])

        for i, raw in enumerate(reader, start=2):
            img_raw = (raw.get(args.image_col) or "").strip()
            label_raw = (raw.get(args.label_col) or "").strip()
            if not img_raw or not label_raw:
                raise ValueError(f"Row {i}: empty image or label.")

            src = Path(img_raw)
            if not src.is_absolute():
                src = images_root / src
            if not src.exists():
                raise FileNotFoundError(f"Row {i}: image not found: {src}")
            if src.suffix.lower() not in VALID_EXTS:
                raise ValueError(f"Row {i}: unsupported image extension: {src.suffix}")

            row = {"src": src, "label": safe_label(label_raw)}
            if has_split_col and (raw.get(args.split_col) or "").strip():
                row["split"] = normalize_split(raw[args.split_col])
            rows.append(row)

    if not rows:
        raise ValueError("CSV has no data rows.")
    return rows


def assign_splits(rows: list[dict], val_ratio: float, test_ratio: float, seed: int) -> list[dict]:
    if any("split" in r for r in rows):
        if not all("split" in r for r in rows):
            raise ValueError("Some rows have split values and others do not. Fill all or remove split column.")
        return rows

    if val_ratio <= 0 or test_ratio <= 0 or val_ratio + test_ratio >= 1:
        raise ValueError("val-ratio and test-ratio must be >0 and sum to <1.")

    idx = list(range(len(rows)))
    y = [r["label"] for r in rows]

    train_idx, temp_idx = train_test_split(
        idx,
        test_size=(val_ratio + test_ratio),
        stratify=y,
        random_state=seed,
    )
    temp_y = [y[i] for i in temp_idx]
    test_share = test_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=test_share,
        stratify=temp_y,
        random_state=seed,
    )

    for i in train_idx:
        rows[i]["split"] = "train"
    for i in val_idx:
        rows[i]["split"] = "val"
    for i in test_idx:
        rows[i]["split"] = "test"
    return rows


def copy_to_imagefolder(rows: list[dict], data_root: Path, clear_data_root: bool) -> list[str]:
    if clear_data_root:
        for split in ("train", "val", "test"):
            d = data_root / split
            if d.exists():
                shutil.rmtree(d)

    class_names = sorted({r["label"] for r in rows})
    counters: dict[tuple[str, str], int] = {}

    for r in rows:
        split = r["split"]
        label = r["label"]
        src: Path = r["src"]
        dst_dir = data_root / split / label
        dst_dir.mkdir(parents=True, exist_ok=True)

        key = (split, label)
        idx = counters.get(key, 0)
        counters[key] = idx + 1

        stem = src.stem.replace(" ", "_")
        dst = dst_dir / f"{stem}_{idx:06d}{src.suffix.lower()}"
        shutil.copy2(src, dst)

    return class_names


def update_config(config_path: Path, class_names: list[str]) -> None:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["num_classes"] = len(class_names)
    cfg["class_names"] = class_names

    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def main() -> None:
    args = parse_args()
    rows = read_rows(args)
    rows = assign_splits(rows, args.val_ratio, args.test_ratio, args.seed)

    data_root = Path(args.data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    class_names = copy_to_imagefolder(rows, data_root, args.clear_data_root)

    update_config(Path(args.config), class_names)

    counts = {"train": 0, "val": 0, "test": 0}
    for r in rows:
        counts[r["split"]] += 1

    print("Dataset prepared successfully.")
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Counts -> train: {counts['train']}, val: {counts['val']}, test: {counts['test']}")
    print(f"Updated config: {args.config}")


if __name__ == "__main__":
    main()
