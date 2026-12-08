"""Reproducible downloader for COCO 2017 val2017 images and instances_val2017.json.

Downloads:
  - http://images.cocodataset.org/zips/val2017.zip (~815 MB, 5,000 images)
  - http://images.cocodataset.org/annotations/annotations_trainval2017.zip (~241 MB)
Extracts only val2017/ and annotations/instances_val2017.json into data/coco/.
"""

from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

VAL_IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Already downloaded: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        with (
            tmp.open("wb") as f,
            tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as pbar,
        ):
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                pbar.update(len(chunk))
    tmp.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download COCO val2017 dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/coco"))
    parser.add_argument("--keep-zips", action="store_true")
    args = parser.parse_args()

    data_dir: Path = args.data_dir
    val_dir = data_dir / "val2017"
    ann_file = data_dir / "annotations" / "instances_val2017.json"

    if val_dir.exists() and len(list(val_dir.glob("*.jpg"))) == 5000:
        print(f"COCO val2017 images already ready ({val_dir}, 5000 images).")
    else:
        val_zip = data_dir / "val2017.zip"
        _download_file(VAL_IMAGES_URL, val_zip)
        print(f"Extracting {val_zip}...")
        with zipfile.ZipFile(val_zip, "r") as zf:
            zf.extractall(data_dir)
        if not args.keep_zips:
            val_zip.unlink(missing_ok=True)

    if ann_file.exists():
        print(f"COCO instances_val2017.json already ready ({ann_file}).")
    else:
        ann_zip = data_dir / "annotations_trainval2017.zip"
        _download_file(ANNOTATIONS_URL, ann_zip)
        print("Extracting annotations/instances_val2017.json...")
        with zipfile.ZipFile(ann_zip, "r") as zf:
            zf.extract("annotations/instances_val2017.json", path=data_dir)
        if not args.keep_zips:
            ann_zip.unlink(missing_ok=True)

    num_imgs = len(list(val_dir.glob("*.jpg")))
    print(f"\nCOCO val2017 verified: {num_imgs} images, annotations={ann_file.exists()}")
    if num_imgs != 5000 or not ann_file.exists():
        raise RuntimeError(f"COCO verification failed: found {num_imgs} images.")


if __name__ == "__main__":
    main()
