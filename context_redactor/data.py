import json
from collections import defaultdict


def load_rows(path: str) -> list[dict]:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    for row in rows:
        if set(row) != {"id", "language", "family", "context", "label"} or row["label"] not in {"credential", "benign"}:
            raise ValueError("invalid candidate row")
    return rows


def split_by_family(rows: list[dict]) -> dict[str, list[dict]]:
    families = sorted({row["family"] for row in rows})
    buckets = {"train": set(families[::3]), "dev": set(families[1::3]), "test": set(families[2::3])}
    return {name: [row for row in rows if row["family"] in selected] for name, selected in buckets.items()}
