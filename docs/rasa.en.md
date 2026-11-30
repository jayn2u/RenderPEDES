# Run the RaSa comparison

[한국어](rasa.md)

Install the dependencies with `uv sync --extra train --extra rasa`. Check out [the original RaSa repository](https://github.com/Flame-Chasers/RaSa) at the commit in [the RaSa recipe](../configs/rasa.json). You need the corresponding upstream dependencies, [ALBEF initialization](https://storage.googleapis.com/sfr-pcl-data-research/ALBEF/ALBEF.pth), and a local BERT tokenizer and model snapshot matching the pinned SHA-256 values.

```bash
uv run --extra train --extra rasa python scripts/rasa.py \
  --rasa /path/to/RaSa --albef /path/to/ALBEF.pth --bert /path/to/bert-base-uncased \
  --annotations data/mixed/diverse.json --image-root data/mixed/images \
  --data-root datasets/benchmarks --out runs/rasa --check
```

Remove `--check` to train on one CUDA GPU. The runner selects the earliest best synthetic validation epoch. It reports both the full embedding ranking and top-128 matching-head reranking in `runs/rasa/results.json`. It uses the same checkpoint for both rankings and for every real benchmark test.
