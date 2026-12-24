"""
MVTec AD Bottle Dataset Auditor & Validator
===========================================
Checks image integrity, dimensions, color modes, train/test duplicates
(data leakage), and image-to-mask alignment. Saves a JSON report to
docs/dataset/bottle_audit_report.json.

Usage:
    python ml/data/validation/validate_bottle.py
"""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = PROJECT_ROOT / "ml" / "data" / "raw" / "bottle"
REPORT_PATH = PROJECT_ROOT / "docs" / "dataset" / "bottle_audit_report.json"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hash of a file to detect exact duplicates."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(path: Path) -> tuple[tuple[int, int] | None, str | None, str | None]:
    """Return ((width, height), mode, error_message)."""
    try:
        with Image.open(path) as img:
            img.load()
            return img.size, img.mode, None
    except Exception as exc:
        return None, None, str(exc)


def main() -> None:
    print("=" * 60)
    print("DEFECTRA - MVTec AD Bottle Dataset Audit")
    print("=" * 60)
    print(f"Dataset dir: {DATASET_DIR}\n")

    if not DATASET_DIR.exists():
        print(f"ERROR: Dataset directory not found at {DATASET_DIR}")
        return

    counts: dict[str, int] = {}
    size_counter: Counter[str] = Counter()
    mode_counter: Counter[str] = Counter()
    corrupt_files: list[dict[str, str]] = []
    missing_masks: list[str] = []
    mask_mismatches: list[dict[str, str]] = []
    mask_unique_values: set[int] = set()
    defect_area_ratios: list[float] = []

    train_hashes: dict[str, str] = {}
    test_hashes: dict[str, list[str]] = {}
    within_train_duplicates: list[tuple[str, str]] = []

    # 1. Scan train images
    train_good_dir = DATASET_DIR / "train" / "good"
    train_images = sorted(
        p for p in train_good_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS
    )
    counts["train/good"] = len(train_images)

    for img_path in train_images:
        size, mode, err = inspect_image(img_path)
        if err is not None:
            corrupt_files.append({"file": str(img_path.relative_to(DATASET_DIR)), "error": err})
            continue
        size_counter[f"{size[0]}x{size[1]}"] += 1
        mode_counter[mode] += 1

        digest = sha256_file(img_path)
        rel = str(img_path.relative_to(DATASET_DIR)).replace("\\", "/")
        if digest in train_hashes:
            within_train_duplicates.append((train_hashes[digest], rel))
        else:
            train_hashes[digest] = rel

    # 2. Scan test images & corresponding masks
    test_dir = DATASET_DIR / "test"
    gt_dir = DATASET_DIR / "ground_truth"

    for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        defect_name = defect_dir.name
        images = sorted(p for p in defect_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        counts[f"test/{defect_name}"] = len(images)

        for img_path in images:
            rel_img = str(img_path.relative_to(DATASET_DIR)).replace("\\", "/")
            size, mode, err = inspect_image(img_path)
            if err is not None:
                corrupt_files.append({"file": rel_img, "error": err})
                continue
            size_counter[f"{size[0]}x{size[1]}"] += 1
            mode_counter[mode] += 1

            digest = sha256_file(img_path)
            test_hashes.setdefault(digest, []).append(rel_img)

            # Non-good test images must have a matching ground-truth mask
            if defect_name != "good":
                mask_path = gt_dir / defect_name / f"{img_path.stem}_mask.png"
                if not mask_path.exists():
                    missing_masks.append(rel_img)
                    continue

                try:
                    with Image.open(mask_path) as m_img:
                        m_size = m_img.size
                        m_arr = np.asarray(m_img)
                except Exception as exc:
                    corrupt_files.append(
                        {"file": str(mask_path.relative_to(DATASET_DIR)), "error": str(exc)}
                    )
                    continue

                if m_size != size:
                    mask_mismatches.append(
                        {
                            "image": rel_img,
                            "image_size": f"{size[0]}x{size[1]}",
                            "mask_size": f"{m_size[0]}x{m_size[1]}",
                        }
                    )

                mask_unique_values.update(int(v) for v in np.unique(m_arr))
                defect_ratio = float((m_arr > 0).mean())
                defect_area_ratios.append(defect_ratio)

    # 3. Check exact train/test leakage
    leakage_pairs = [
        {"train": train_hashes[h], "test": paths}
        for h, paths in test_hashes.items()
        if h in train_hashes
    ]

    total_images = sum(counts.values())
    total_test_defective = sum(
        v for k, v in counts.items() if k.startswith("test/") and k != "test/good"
    )
    total_test = counts.get("test/good", 0) + total_test_defective

    status = "PASS"
    if corrupt_files or missing_masks or mask_mismatches or leakage_pairs:
        status = "ISSUES_FOUND"

    report = {
        "dataset": "MVTec AD",
        "category": "bottle",
        "license": "CC BY-NC-SA 4.0 (non-commercial research only)",
        "status": status,
        "counts": counts,
        "totals": {
            "all_images": total_images,
            "train_normal": counts.get("train/good", 0),
            "test_total": total_test,
            "test_normal": counts.get("test/good", 0),
            "test_defective": total_test_defective,
            "defective_ratio_in_test": round(total_test_defective / total_test, 4)
            if total_test
            else 0.0,
        },
        "image_sizes": dict(size_counter),
        "image_modes": dict(mode_counter),
        "mask_unique_values": sorted(mask_unique_values),
        "defect_area_ratio_stats": {
            "min": round(min(defect_area_ratios), 5) if defect_area_ratios else 0.0,
            "median": round(float(np.median(defect_area_ratios)), 5)
            if defect_area_ratios
            else 0.0,
            "max": round(max(defect_area_ratios), 5) if defect_area_ratios else 0.0,
        },
        "checks": {
            "corrupt_files": corrupt_files,
            "missing_masks": missing_masks,
            "mask_size_mismatches": mask_mismatches,
            "train_test_exact_duplicates": leakage_pairs,
            "within_train_exact_duplicates": within_train_duplicates,
        },
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Print summary
    print(f"Status                : {status}")
    print(f"Total images          : {total_images} (train={report['totals']['train_normal']}, test={total_test})")
    print(f"Test split balance    : {report['totals']['test_normal']} good / {total_test_defective} defective")
    print(f"Image sizes           : {dict(size_counter)}")
    print(f"Image modes           : {dict(mode_counter)}")
    print(f"Mask unique values    : {sorted(mask_unique_values)}")
    print(f"Defect area % (med)   : {report['defect_area_ratio_stats']['median'] * 100:.2f}% "
          f"(min={report['defect_area_ratio_stats']['min'] * 100:.2f}%, "
          f"max={report['defect_area_ratio_stats']['max'] * 100:.2f}%)")
    print(f"Corrupt files         : {len(corrupt_files)}")
    print(f"Missing masks         : {len(missing_masks)}")
    print(f"Mask size mismatches  : {len(mask_mismatches)}")
    print(f"Train/test duplicates : {len(leakage_pairs)}")
    print(f"Within-train dupes    : {len(within_train_duplicates)}")
    print(f"\nReport saved to       : {REPORT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()