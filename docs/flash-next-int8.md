# Flash-Next INT8 (W8) checkpoints

This page is for users of Qwen3.8-Flash-Next: what the INT8 checkpoint format is and
how to convert a checkpoint to it.


## The format

The converter (`tools/quant_int8.py`) writes a self-contained checkpoint directory with manifest schema
`qfn-int8-v2`:

- `model-00001-of-000NN.safetensors` body shards, each at most 20 GiB, grouped by transformer layer;
- converted matrices carry `.weight_packed` (offset-binary INT8 codes), `.weight_scale` (BF16, one scale
  per 128-wide group) and `.weight_shape`; every other tensor is stored byte-identical to the source;
- `qfn-int8-manifest.json` maps every tensor to its shard, records the source digests, and carries the
  n-gram table identity with a `sha256`;
- the INT8 n-gram table is copied into the checkpoint (`ngram_int8.safetensors`) by default; `--link-ngram`
  hard-links it instead, and `--external-ngram` records the identity only and expects the table to be
  mounted with `FLASH_NGRAM_PATH`.

The runtime detects the format from the checkpoint itself (manifest present, tensor shapes); nothing in the
image or the binary selects INT8, and INT4 checkpoints keep loading exactly as before.

## Converting

    python3 tools/quant_int8.py --src <bf16 checkpoint dir> --out <int8 dir> \
        --ngram-from <ngram_int8 dir> --kv-from <kv template dir>

Optional: `--link-ngram`, `--external-ngram`, `--max-shard-bytes`, `--search`, `--dev`. Afterwards verify
the output:

    python3 tools/quant_int8.py --check <int8 dir>            # shards, manifest, n-gram identity
    python3 tools/quant_int8.py --check <int8 dir> --src <dir>  # also re-quantizes and compares codes/scales

`--check` is the acceptance gate: a directory it rejects is not served.
