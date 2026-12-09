import argparse
from .data import load_rows, split_by_family
from .embed import ollama_embed
from .head import fit_linear


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--data", required=True); parser.add_argument("--out", required=True); parser.add_argument("--embed-model", default="paraphrase-multilingual-MiniLM-L12-v2"); args = parser.parse_args()
    rows = split_by_family(load_rows(args.data))["train"]
    vectors = ollama_embed([row["context"] for row in rows], args.embed_model)
    fit_linear(vectors, [row["label"] == "credential" for row in rows]).save(args.out)
    print(f"trained synthetic train split ({len(rows)} rows); model id contextual-secret-detector-v0")


if __name__ == "__main__": main()
