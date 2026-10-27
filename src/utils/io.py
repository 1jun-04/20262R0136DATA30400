"""Dataset loaders. Keep paths relative to repo root."""
import json
from pathlib import Path
from typing import Any

DATA_DIR = Path("data/project_release")


def load_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_catalog(data_dir: Path = DATA_DIR) -> list[dict]:
    return load_json(Path(data_dir) / "catalog.json")


def load_train(data_dir: Path = DATA_DIR) -> list[dict]:
    return load_json(Path(data_dir) / "train_gold.json")


def load_test(data_dir: Path = DATA_DIR) -> list[dict]:
    return load_json(Path(data_dir) / "test_queries.json")


def load_taxonomy(data_dir: Path = DATA_DIR) -> list[str]:
    with (Path(data_dir) / "category_taxonomy.txt").open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]
