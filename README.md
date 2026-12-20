# Position and Context in Finnish–English Translation

How does a Transformer represent word order? The encoder–decoder in [code/](code/) supports rotary position embeddings (RoPE) and learned relative attention biases. The two runs share the aligned EUbookshop corpus.

## Run a small comparison

From the repository root, install the locked environment with `uv sync`. Each line of [the Finnish text](data/EUbookshop.fi) corresponds to the same line in [the English text](data/EUbookshop.en). Keep that alignment when sampling.

```bash
uv run python code/train.py --data-src data/EUbookshop.fi --data-tgt data/EUbookshop.en --posenc rope --epochs 1
```

Repeat with `--posenc relbias` and a separate checkpoint directory. Use the same split, tokenizer and decoding settings for both runs.

## Inspect the results

[Evaluation](code/test.py) supports greedy decoding, beam search and top-k sampling. Compare corpus BLEU on a fixed test split. The [training logs](log/) include runs with early stopping. The [RoPE](run_rope.sh), [relative bias](run_rel.sh) and [evaluation](run_eval.sh) launchers contain cluster defaults. Set your paths and scheduler options before submitting a job.
