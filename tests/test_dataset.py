"""
Automated tests for Defectra's MVTec AD Bottle data pipeline.

Pure unit tests always run (including in CI). Data-dependent tests
automatically skip when the raw dataset or manifest is not present.
"""

import csv
from pathlib import Path

import pytest
import torch

from ml.data.preprocessing.dataset import MVTecBottleDataset, denormalize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "ml" / "data" / "raw" / "bottle"
MANIFEST_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "bottle" / "split_manifest.csv"
DATA_AVAILABLE = RAW_DIR.exists() and MANIFEST_PATH.exists()


def test_denormalize_bounds() -> None:
    """Denormalize must map ImageNet-normalized tensors back into [0, 1]."""
    sample_3d = torch.randn(3, 16, 16) * 5.0
    out_3d = denormalize(sample_3d)
    assert out_3d.shape == (3, 16, 16)
    assert out_3d.min().item() >= 0.0
    assert out_3d.max().item() <= 1.0

    sample_4d = torch.randn(2, 3, 16, 16) * 5.0
    out_4d = denormalize(sample_4d)
    assert out_4d.shape == (2, 3, 16, 16)
    assert out_4d.min().item() >= 0.0
    assert out_4d.max().item() <= 1.0


def test_invalid_split_raises() -> None:
    """Invalid split names must raise ValueError immediately."""
    with pytest.raises(ValueError, match="Invalid split"):
        MVTecBottleDataset(MANIFEST_PATH, RAW_DIR, split="unknown")


@pytest.mark.skipif(not DATA_AVAILABLE, reason="MVTec AD bottle data not available locally")
def test_split_counts_and_no_leakage() -> None:
    """Verify exact split sizes, normal-only train/val, and zero overlap."""
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_split: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    for row in rows:
        by_split[row["split"]].append(row)

    assert len(by_split["train"]) == 178
    assert len(by_split["val"]) == 31
    assert len(by_split["test"]) == 83

    assert all(r["label"] == "0" for r in by_split["train"])
    assert all(r["label"] == "0" for r in by_split["val"])

    test_good = sum(1 for r in by_split["test"] if r["label"] == "0")
    test_defect = sum(1 for r in by_split["test"] if r["label"] == "1")
    assert test_good == 20
    assert test_defect == 63

    train_paths = {r["image_path"] for r in by_split["train"]}
    val_paths = {r["image_path"] for r in by_split["val"]}
    test_paths = {r["image_path"] for r in by_split["test"]}
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)


@pytest.mark.skipif(not DATA_AVAILABLE, reason="MVTec AD bottle data not available locally")
def test_unnormalized_image_and_normal_mask() -> None:
    """Autoencoder mode (normalize=False) must return [0, 1] images and empty masks."""
    ds = MVTecBottleDataset(MANIFEST_PATH, RAW_DIR, split="train", image_size=256, normalize=False)
    sample = ds[0]

    assert sample["image"].shape == (3, 256, 256)
    assert sample["image"].min().item() >= 0.0
    assert sample["image"].max().item() <= 1.0
    assert sample["mask"].shape == (1, 256, 256)
    assert sample["mask"].sum().item() == 0.0
    assert sample["label"].item() == 0


@pytest.mark.skipif(not DATA_AVAILABLE, reason="MVTec AD bottle data not available locally")
def test_defective_mask_is_binary_and_nonempty() -> None:
    """Defective test items must carry non-empty binary masks after resizing."""
    ds = MVTecBottleDataset(MANIFEST_PATH, RAW_DIR, split="test", image_size=256, normalize=True)
    defective = next(item for item in ds if item["label"].item() == 1)

    unique_vals = set(torch.unique(defective["mask"]).tolist())
    assert unique_vals.issubset({0.0, 1.0})
    assert defective["mask"].sum().item() > 0.0


@pytest.mark.skipif(not DATA_AVAILABLE, reason="MVTec AD bottle data not available locally")
def test_dinov2_resize_and_denormalize() -> None:
    """DINOv2 size (224x224) and normalized tensors must round-trip cleanly."""
    ds = MVTecBottleDataset(MANIFEST_PATH, RAW_DIR, split="val", image_size=224, normalize=True)
    sample = ds[0]

    assert sample["image"].shape == (3, 224, 224)
    restored = denormalize(sample["image"])
    assert restored.min().item() >= 0.0
    assert restored.max().item() <= 1.0