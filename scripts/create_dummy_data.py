from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def main():
    root = Path("data")
    splits = {"train": 20, "val": 8, "test": 8}
    classes = ["class_0", "class_1", "class_2", "class_3"]
    h, w = 256, 256

    rng = np.random.default_rng(42)
    for split, count in splits.items():
        for cls in classes:
            out_dir = root / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                base = np.zeros((h, w, 3), dtype=np.uint8)
                noise = rng.integers(0, 50, size=(h, w, 3), dtype=np.uint8)
                color_idx = int(cls.split("_")[1]) % 3
                base[..., color_idx] = rng.integers(80, 220)
                img = np.clip(base + noise, 0, 255).astype(np.uint8)
                Image.fromarray(img).save(out_dir / f"{split}_{cls}_{i:03d}.jpg", quality=90)

    print("Dummy dataset created under data/{train,val,test}/class_0..class_3")


if __name__ == "__main__":
    main()
