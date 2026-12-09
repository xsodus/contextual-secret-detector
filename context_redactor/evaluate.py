import argparse
from .data import load_rows, split_by_family
from .embed import ollama_embed
from .head import LinearHead


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--data", required=True); parser.add_argument("--weights", required=True); parser.add_argument("--embed-model", default="paraphrase-multilingual-MiniLM-L12-v2"); args = parser.parse_args()
    rows = split_by_family(load_rows(args.data))["test"]; head = LinearHead.load(args.weights); vectors = ollama_embed([row["context"] for row in rows], args.embed_model)
    counts = {"total": len(rows), "leaks": 0, "missed": 0, "benign_false_positives": 0}
    for row, vector in zip(rows, vectors):
        predicted = head.predict(vector)
        if row["label"] == "credential" and not predicted: counts["missed"] += 1
        if row["label"] == "benign" and predicted: counts["benign_false_positives"] += 1
    print(counts)


if __name__ == "__main__": main()
