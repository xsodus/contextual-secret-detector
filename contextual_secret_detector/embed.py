import json
import urllib.request
from typing import Callable, Sequence

EMBED_URL = "http://127.0.0.1:11434/api/embed"
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

EmbedTransport = Callable[[str, dict], dict]


def ollama_embed(texts: Sequence[str], model: str = EMBED_MODEL, transport: EmbedTransport | None = None) -> list[list[float]]:
    if not texts or len(texts) > 256 or any(len(t) > 8192 for t in texts):
        raise ValueError("embedding input exceeds bounds")
    payload = {"model": model, "input": list(texts)}
    if transport is None:
        request = urllib.request.Request(EMBED_URL, data=json.dumps(payload).encode(), headers={"content-type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310 - fixed loopback URL
            result = json.loads(response.read(2_000_000))
    else:
        result = transport(EMBED_URL, payload)
    embeddings = result.get("embeddings") if isinstance(result, dict) else None
    if not isinstance(embeddings, list) or len(embeddings) != len(texts) or any(not isinstance(row, list) or not row for row in embeddings):
        raise ValueError("invalid embedding response")
    if any(any(not isinstance(value, (int, float)) for value in row) for row in embeddings):
        raise ValueError("invalid embedding values")
    return [[float(value) for value in row] for row in embeddings]
