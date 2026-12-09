import json
import math
from dataclasses import dataclass


@dataclass
class LinearHead:
    weights: list[float]
    bias: float
    threshold: float = 0.0

    def score(self, vector: list[float]) -> float:
        if len(vector) != len(self.weights):
            raise ValueError("embedding dimension mismatch")
        return sum(a * b for a, b in zip(self.weights, vector)) + self.bias

    def predict(self, vector: list[float]) -> bool:
        return self.score(vector) >= self.threshold

    def save(self, path: str) -> None:
        with open(path, "x", encoding="utf-8") as handle:
            json.dump({"version": 1, "model_id": "contextual-secret-detector-v0", "weights": self.weights, "bias": self.bias, "threshold": self.threshold}, handle, indent=2)

    @classmethod
    def load(cls, path: str) -> "LinearHead":
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle)
        if value.get("version") != 1 or value.get("model_id") != "contextual-secret-detector-v0":
            raise ValueError("unsupported weights")
        return cls([float(x) for x in value["weights"]], float(value["bias"]), float(value["threshold"]))


def fit_linear(vectors: list[list[float]], labels: list[bool], epochs: int = 20, learning_rate: float = 0.05) -> LinearHead:
    if not vectors or len(vectors) != len(labels):
        raise ValueError("empty or mismatched training data")
    weights = [0.0] * len(vectors[0]); bias = 0.0
    for _ in range(epochs):
        for vector, label in zip(vectors, labels):
            margin = (1.0 if label else -1.0) * (sum(a * b for a, b in zip(weights, vector)) + bias)
            if margin < 1.0:
                sign = 1.0 if label else -1.0
                weights = [w + learning_rate * sign * x for w, x in zip(weights, vector)]
                bias += learning_rate * sign
    norm = math.sqrt(sum(x * x for x in weights)) or 1.0
    return LinearHead([x / norm for x in weights], bias / norm)
