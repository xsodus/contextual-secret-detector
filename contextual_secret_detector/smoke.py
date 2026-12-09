from .data import split_by_family
from .embed import ollama_embed
from .head import fit_linear

ROWS = [
    {"id": "en-1", "language": "en", "family": "alpha", "context": "support ticket token=<MASKED> rotate", "label": "credential"},
    {"id": "th-1", "language": "th", "family": "beta", "context": "บันทึกทั่วไป ไม่มีข้อมูลลับ", "label": "benign"},
    {"id": "mixed-1", "language": "mixed", "family": "gamma", "context": "review credential=<MASKED> กรุณาตรวจสอบ", "label": "credential"},
    {"id": "en-2", "language": "en", "family": "delta", "context": "normal support conversation", "label": "benign"},
]


def fake_transport(_url, payload):
    return {"embeddings": [[float(len(text)), float(text.count("MASKED")), float(text.count("credential"))] for text in payload["input"]]}


def main() -> None:
    splits = split_by_family(ROWS); train = splits["train"] + splits["dev"]; vectors = ollama_embed([r["context"] for r in train], transport=fake_transport); head = fit_linear(vectors, [r["label"] == "credential" for r in train]); test = splits["test"]; predictions = [head.predict(v) for v in ollama_embed([r["context"] for r in test], transport=fake_transport)]
    print({"fixture_only": True, "model_accuracy": False, "test_rows": len(test), "predictions": predictions, "note": "fake embedding transport; no real model numbers"})


if __name__ == "__main__": main()
