"""
Download the solar panel dust detection dataset from Kaggle.

Dataset: hemanthsai7/solar-panel-dust-detection
  ~2,562 images · Clean (1,069) / Dusty (1,493) · CC0 license

Usage:
    python download_data.py
"""

import os
import sys
import shutil
import zipfile
from pathlib import Path


KAGGLE_DATASET = "hemanthsai7/solar-panel-dust-detection"
RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/solar_panels")
CLASS_NAMES = ["Clean", "Dusty"]


def check_kaggle_credentials():
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        return True

    print("\n" + "=" * 60)
    print("  Kaggle credentials not found.")
    print("=" * 60)
    print("""
To download the dataset you need a free Kaggle account and API token:

  1. Go to https://www.kaggle.com/settings
  2. Scroll to the "API" section → click "Create New Token"
  3. This downloads a file called kaggle.json
  4. Run the following commands:

       mkdir -p ~/.kaggle
       mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
       chmod 600 ~/.kaggle/kaggle.json

  5. Then re-run:  python download_data.py
""")
    return False


def download_dataset():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset '{KAGGLE_DATASET}' ...")
    ret = os.system(
        f"kaggle datasets download -d {KAGGLE_DATASET} -p {RAW_DIR} --unzip"
    )
    if ret != 0:
        print("\nERROR: kaggle download failed. Check your credentials and internet connection.")
        sys.exit(1)
    print("Download complete.\n")


def find_class_dirs(search_root: Path, class_names: list) -> dict:
    """Recursively find the first directory whose name matches each class."""
    found = {}
    for dirpath in search_root.rglob("*"):
        if dirpath.is_dir() and dirpath.name in class_names and dirpath.name not in found:
            found[dirpath.name] = dirpath
        if len(found) == len(class_names):
            break
    return found


def normalise_structure():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    class_dirs = find_class_dirs(RAW_DIR, CLASS_NAMES)

    # Some versions of the dataset use lowercase names
    if not class_dirs:
        lower_map = {c.lower(): c for c in CLASS_NAMES}
        for dirpath in RAW_DIR.rglob("*"):
            if dirpath.is_dir() and dirpath.name.lower() in lower_map:
                canonical = lower_map[dirpath.name.lower()]
                if canonical not in class_dirs:
                    class_dirs[canonical] = dirpath

    if not class_dirs:
        print("ERROR: Could not find 'Clean' or 'Dusty' folders in the downloaded archive.")
        print(f"Contents of {RAW_DIR}:")
        for p in RAW_DIR.rglob("*"):
            print(f"  {p}")
        sys.exit(1)

    total = 0
    for class_name, src_dir in class_dirs.items():
        dst_dir = OUT_DIR / class_name
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(src_dir, dst_dir)
        count = sum(1 for _ in dst_dir.rglob("*") if _.is_file())
        print(f"  {class_name}: {count} images → {dst_dir}")
        total += count

    missing = [c for c in CLASS_NAMES if c not in class_dirs]
    if missing:
        print(f"\nWARNING: Could not find folders for: {missing}")

    print(f"\nTotal images: {total}")
    print(f"Dataset ready at: {OUT_DIR}\n")


def main():
    print("Solar Panel Dataset Setup")
    print("-" * 40)

    if not check_kaggle_credentials():
        sys.exit(1)

    # Skip download if already done
    if OUT_DIR.exists() and all((OUT_DIR / c).exists() for c in CLASS_NAMES):
        counts = {c: sum(1 for _ in (OUT_DIR / c).rglob("*") if _.is_file()) for c in CLASS_NAMES}
        if all(v > 0 for v in counts.values()):
            print("Dataset already present:")
            for c, n in counts.items():
                print(f"  {c}: {n} images")
            print("Skipping download. Delete data/ to re-download.")
            return

    download_dataset()
    normalise_structure()


if __name__ == "__main__":
    main()
