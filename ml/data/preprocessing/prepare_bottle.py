"""
MVTec AD Bottle Split Manifest Builder
======================================
Creates a deterministic, leak-free train / val / test split manifest
from configs/bottle_data.yaml.

- train: normal images from train/good (1 - val_ratio)
- val  : normal images held out from train/good (val_ratio)
- test : untouched official MVTec AD test split (good + defective)

All image/mask paths in the CSV are relative to the bottle dataset root
using POSIX forward slashes so the manifest works on Windows, Docker,
and Google Colab.

Usage:
    python ml/data/preprocessing/prepare_bottle.py
"""

from collections import Counter
import csv
import json
from pathlib import Path
import random

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PROJECT_ROOT / "configs" / "bottle_data.yaml"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def rel_posix(path: Path, base: Path) -> str:
    """Return POSIX-style relative path."""
    return path.relative_to(base).as_posix()


def main() -> None:
    print("=" * 60)
    print("DEFECTRA - Prepare Bottle Split Manifest")
    print("=" * 60)

    if not CONFIG_PATH.exists():
        print(f"ERROR: Config not found at {CONFIG_PATH}")
        return

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = PROJECT_ROOT / cfg["dataset"]["raw_dir"]
    manifest_path = PROJECT_ROOT / cfg["dataset"]["manifest_path"]
    summary_path = PROJECT_ROOT / cfg["dataset"]["summary_path"]
    seed = int(cfg["split"]["seed"])
    val_ratio = float(cfg["split"]["val_ratio"])

    if not raw_dir.exists():
        print(f"ERROR: Raw dataset directory not found at {raw_dir}")
        return

    # 1. Split train/good deterministically into train + val (normal only)
    train_good_dir = raw_dir / "train" / "good"
    train_good_images = sorted(
        p for p in train_good_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS
    )
    if not train_good_images:
        print(f"ERROR: No images found in {train_good_dir}")
        return

    rng = random.Random(seed)
    shuffled = list(train_good_images)
    rng.shuffle(shuffled)

    val_count = round(len(shuffled) * val_ratio)
    val_images = sorted(shuffled[:val_count])
    train_images = sorted(shuffled[val_count:])

    rows: list[dict[str, str | int]] = []

    for img_path in train_images:
        rows.append(
            {
                "split": "train",
                "label": 0,
                "defect_type": "good",
                "image_path": rel_posix(img_path, raw_dir),
                "mask_path": "",
            }
        )

    for img_path in val_images:
        rows.append(
            {
                "split": "val",
                "label": 0,
                "defect_type": "good",
                "image_path": rel_posix(img_path, raw_dir),
                "mask_path": "",
            }
        )

    # 2. Keep official test split completely untouched
    test_dir = raw_dir / "test"
    gt_dir = raw_dir / "ground_truth"

    for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        defect_name = defect_dir.name
        label = 0 if defect_name == "good" else 1
        images = sorted(
            p for p in defect_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS
        )

        for img_path in images:
            mask_rel = ""
            if label == 1:
                mask_path = gt_dir / defect_name / f"{img_path.stem}_mask.png"
                if not mask_path.exists():
                    raise FileNotFoundError(
                        f"Missing ground-truth mask for {img_path}: {mask_path}"
                    )
                mask_rel = rel_posix(mask_path, raw_dir)

            rows.append(
                {
                    "split": "test",
                    "label": label,
                    "defect_type": defect_name,
                    "image_path": rel_posix(img_path, raw_dir),
                    "mask_path": mask_rel,
                }
            )

    # 3. Leakage check: ensure zero overlap across train / val / test
    by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for row in rows:
        by_split[str(row["split"])].add(str(row["image_path"]))

    assert by_split["train"].isdisjoint(by_split["val"]), "Overlap: train & val!"
    assert by_split["train"].isdisjoint(by_split["test"]), "Overlap: train & test!"
    assert by_split["val"].isdisjoint(by_split["test"]), "Overlap: val & test!"

    # 4. Write CSV manifest
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["split", "label", "defect_type", "image_path", "mask_path"]
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # 5. Write reproducible JSON summary (safe to commit to Git)
    split_counts = Counter(row["split"] for row in rows)
    detail_counts = Counter(f"{row['split']}/{row['defect_type']}" for row in rows)

    summary = {
        "dataset": cfg["dataset"]["name"],
        "category": cfg["dataset"]["category"],
        "seed": seed,
        "val_ratio": val_ratio,
        "protocol": (
            "Normal-only train/val split from official train/good; "
            "official test split kept untouched for final evaluation."
        ),
        "totals": {
            "train": split_counts["train"],
            "val": split_counts["val"],
            "test": split_counts["test"],
            "all": len(rows),
        },
        "breakdown": dict(sorted(detail_counts.items())),
        "leakage_check": "PASS (disjoint train/val/test sets verified)",
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Seed            : {seed}")
    print(f"Val ratio       : {val_ratio}")
    print(f"Train images    : {split_counts['train']} (normal only)")
    print(f"Val images      : {split_counts['val']} (normal only)")
    print(f"Test images     : {split_counts['test']} (20 good / 63 defective)")
    print(f"Leakage check   : PASS")
    print("\nBreakdown:")
    for key, val in sorted(detail_counts.items()):
        print(f"  - {key:<24} {val}")
    print(f"\nManifest saved  : {manifest_path}")
    print(f"Summary saved   : {summary_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()