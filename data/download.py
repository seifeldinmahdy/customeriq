"""Download Olist Brazilian E-Commerce dataset from Kaggle or verify local files."""

from __future__ import annotations

import logging
import shutil
import zipfile
from pathlib import Path

from pipeline import DATA_RAW

logger = logging.getLogger(__name__)

KAGGLE_DATASET = "olistbr/brazilian-ecommerce"
REQUIRED_FILES = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "product_category_name_translation.csv",
]


def _all_files_present(raw_dir: Path) -> bool:
    """Return True if all required CSV files exist in raw_dir."""
    return all((raw_dir / name).exists() for name in REQUIRED_FILES)


def download_from_kaggle(raw_dir: Path) -> bool:
    """
    Attempt to download the dataset via Kaggle API.

    Returns True on success, False if Kaggle is unavailable.
    """
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        raw_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading Olist dataset from Kaggle (%s)...", KAGGLE_DATASET)
        api.dataset_download_files(KAGGLE_DATASET, path=str(raw_dir), unzip=True)
        return _all_files_present(raw_dir)
    except Exception as exc:
        logger.warning("Kaggle download failed: %s", exc)
        return False


def extract_local_zip(raw_dir: Path) -> bool:
    """Extract olist zip files from raw_dir if present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for zip_path in raw_dir.glob("*.zip"):
        logger.info("Extracting %s", zip_path.name)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)
    return _all_files_present(raw_dir)


def verify_or_download() -> Path:
    """
    Ensure all 9 CSV files exist in data/raw/.

    Tries Kaggle API first, then checks for local zip/CSV files.
    Raises FileNotFoundError with manual instructions if data is missing.
    """
    raw_dir = DATA_RAW
    raw_dir.mkdir(parents=True, exist_ok=True)

    if _all_files_present(raw_dir):
        logger.info("All %d CSV files found in %s", len(REQUIRED_FILES), raw_dir)
        return raw_dir

    if download_from_kaggle(raw_dir) or extract_local_zip(raw_dir):
        if _all_files_present(raw_dir):
            logger.info("Dataset ready at %s", raw_dir)
            return raw_dir

    missing = [f for f in REQUIRED_FILES if not (raw_dir / f).exists()]
    manual = f"""
Olist dataset not found. Missing files: {', '.join(missing)}

Manual setup:
1. Download from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
2. Place all 9 CSV files in: {raw_dir}

Required files:
{chr(10).join('  - ' + f for f in REQUIRED_FILES)}
"""
    raise FileNotFoundError(manual.strip())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    verify_or_download()
