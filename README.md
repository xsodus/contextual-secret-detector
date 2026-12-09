# Context Redactor

Context Redactor is a small, generic candidate-context judge for logs,
support tickets, and chat. Candidate discovery and actual redaction remain
caller responsibilities. No model is released or qualified by this repo.

The training/evaluation path uses an Ollama-compatible embedding endpoint and
a portable JSON linear binary head. The intended local embedding model is the
frozen `paraphrase-multilingual-MiniLM-L12-v2` GGUF selected by the operator;
the default endpoint is fixed to `http://127.0.0.1:11434/api/embed`. This
bootstrap does not download models or make cloud calls.

## Synthetic data and splits

`data/candidates.jsonl` contains only synthetic masked values in English, Thai,
and mixed-language context. Train/dev/test splits are disjoint by family, not
by near-duplicate row. Labels are `credential` or `benign`; callers provide
candidate spans separately.

## Smoke test

```sh
python3 -m context_redactor.smoke
```

The smoke test injects a deterministic fake embedding transport and is clearly
labelled fixture-only. It does not report model accuracy or real latency.

## Train and evaluate

```sh
python3 -m context_redactor.train --data data/candidates.jsonl --out weights/context-redactor-v0.json --embed-model paraphrase-multilingual-MiniLM-L12-v2
python3 -m context_redactor.evaluate --data data/candidates.jsonl --weights weights/context-redactor-v0.json --embed-model paraphrase-multilingual-MiniLM-L12-v2
```

Training is deliberately not run during repository bootstrap. Reports include
leaks/missed candidate labels and benign false positives; they never include
raw candidate values. Real Ollama evaluation requires an operator-installed
local daemon and is not performed here.
