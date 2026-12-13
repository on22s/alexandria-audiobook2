"""Resolve a tracked dataset ID only at the local ZIP lookup."""
from pathlib import Path


def get_local_dataset_stem(root, dataset):
    if not dataset.startswith("local_dataset_"):
        return dataset
    with (Path(root) / ".local_books.tsv").open(encoding="utf-8") as mapping:
        for line in mapping:
            key, _, value = line.rstrip("\r\n").partition("\t")
            if key == dataset and value.endswith(".zip"):
                return value[:-4]
    raise ValueError(f"Missing ZIP for {dataset} in .local_books.tsv")
