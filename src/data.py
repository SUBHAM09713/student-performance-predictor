"""Download and load the UCI Student Performance dataset.

Dataset: P. Cortez and A. Silva, "Using Data Mining to Predict Secondary
School Student Performance" (2008). UCI Machine Learning Repository, id 320.
It has two files: student-mat.csv (Maths) and student-por.csv (Portuguese).
"""

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FILES = {"math": "student-mat.csv", "portuguese": "student-por.csv"}


def _extract_csvs(zip_bytes: bytes, out_dir: Path) -> None:
    """The UCI zip contains another zip inside it, so we look one level deep."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            if name.endswith(".csv"):
                (out_dir / Path(name).name).write_bytes(zf.read(name))
            elif name.endswith(".zip"):
                _extract_csvs(zf.read(name), out_dir)


def download(force: bool = False) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    if not force and all((DATA_DIR / f).exists() for f in FILES.values()):
        print("Data already downloaded.")
        return
    print(f"Downloading {DATA_URL} ...")
    with urlopen(DATA_URL, timeout=60) as resp:
        _extract_csvs(resp.read(), DATA_DIR)
    print(f"Saved CSV files to {DATA_DIR}")


def load(subject: str = "math") -> pd.DataFrame:
    """Load one subject's data. The CSVs use ';' as the separator."""
    path = DATA_DIR / FILES[subject]
    if not path.exists():
        download()
    return pd.read_csv(path, sep=";")


if __name__ == "__main__":
    download()
    df = load("math")
    print(df.shape)
    print(df.head())
