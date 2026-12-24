"""
MVTec AD Bottle Category Extractor
==================================
Extracts only the 'bottle' category from the downloaded Kaggle MVTec AD
archive.zip into ml/data/raw/bottle/.

Usage:
    python ml/data/ingestion/extract_bottle.py
"""

from collections import Counter
from pathlib import Path
import shutil
import zipfile

# Paths
ARCHIVE_PATH = Path.home() / "Downloads" / "archive.zip"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DATA_DIR = PROJECT_ROOT / "ml" / "data" / "raw"
TARGET_CATEGORY = "bottle"
VALID_SUBDIRS = {"train", "test", "ground_truth"}


def find_category_rel_path(member_name: str, category: str) -> Path | None:
    """Find the relative path starting from '<category>/' if valid."""
    parts = [p for p in member_name.replace("\\", "/").split("/") if p]
    if not parts:
        return None

    # Find '<category>/(train|test|ground_truth)/...' or '<category>/(license|readme).txt'
    for idx, part in enumerate(parts[:-1]):
        if part.lower() != category.lower():
            continue
        next_part = parts[idx + 1].lower()
        if next_part in VALID_SUBDIRS or next_part in {"license.txt", "readme.txt"}:
            return Path(category, *parts[idx + 1 :])

    return None


def main() -> None:
    print("=" * 60)
    print("DEFECTRA - MVTec AD Bottle Category Extractor")
    print("=" * 60)
    print(f"Archive path : {ARCHIVE_PATH}")
    print(f"Output dir   : {RAW_DATA_DIR / TARGET_CATEGORY}")
    print()

    if not ARCHIVE_PATH.exists():
        print(f"ERROR: Archive not found at {ARCHIVE_PATH}")
        return

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_dir_resolved = RAW_DATA_DIR.resolve()

    extracted_count = 0
    skipped_count = 0
    split_counts: Counter[str] = Counter()

    with zipfile.ZipFile(ARCHIVE_PATH, "r") as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        print(f"Total files inside archive.zip: {len(members)}")

        # Check if bottle files exist
        bottle_entries: list[tuple[zipfile.ZipInfo, Path]] = []
        for info in members:
            rel_path = find_category_rel_path(info.filename, TARGET_CATEGORY)
            if rel_path is not None:
                bottle_entries.append((info, rel_path))

        if not bottle_entries:
            print("\nNo standard 'bottle/' image folders found.")
            print("First 20 entries inside archive.zip:")
            for info in members[:20]:
                print(f"  - {info.filename}")
            return

        print(f"Matched '{TARGET_CATEGORY}' files: {len(bottle_entries)}")
        print("Extracting...\n")

        for info, rel_path in bottle_entries:
            dest_path = (RAW_DATA_DIR / rel_path).resolve()

            # Security check: prevent zip-slip (writing outside raw/)
            try:
                dest_path.relative_to(raw_dir_resolved)
            except ValueError:
                print(f"SKIPPED unsafe path: {info.filename}")
                skipped_count += 1
                continue

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(dest_path, "wb") as dst:
                shutil.copyfileobj(src, dst)

            extracted_count += 1
            if len(rel_path.parts) >= 3:
                split_key = f"{rel_path.parts[1]}/{rel_path.parts[2]}"
                split_counts[split_key] += 1

    print("=" * 60)
    print(f"DONE! Extracted: {extracted_count} files | Skipped: {skipped_count}")
    print("\nBreakdown by split/defect:")
    for key in sorted(split_counts):
        print(f"  - {key:<30} {split_counts[key]} files")
    print("=" * 60)


if __name__ == "__main__":
    main()