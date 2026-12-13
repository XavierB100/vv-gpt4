# Compare two Transformer decoders on a laptop

Does a change to the decoder help when both models see the same batches? Run this from the repository root after [installing dependencies](../README.md#run-it). The benchmark uses a temporary workspace. It does not launch a server, download a vocabulary or need an existing studio database.

```sh
python -m vvgpt.benchmark --output comparison.html
```

Open the file locally. Expand **Inspect each evaluation** for exact train and validation losses. The second section contains the full JSON. Existing output files are protected. Temporary weights are deleted on exit. Use the studio for checkpoints you want to keep.

![Recorded comparison on Apple Silicon CPU](benchmark.png)

## Change one variable

```sh
python -m vvgpt.benchmark --steps 100 --seed 7 --output seed7.json
python -m vvgpt.benchmark --steps 100 --seed 8 --output seed8.json
python -m vvgpt.benchmark --text examples/shakespeare.txt --device auto --output accelerated.html
```

CPU is the default. Auto selects MPS, CUDA or CPU in that order. Without an output path, stdout contains JSON and stderr carries progress. Use UTF-8 plain text with enough variety for each partition to exceed 65 tokens. The CLI normalizes line endings and strips a leading BOM. It skips the studio's chat parsing and deduplication. Only use data you have permission to process. Reports contain fingerprints and system details, without source passages or paths.

## Read the result

1. The runner splits the input approximately 80/10/10 in source order, preferring line boundaries. It fits a byte-level BPE vocabulary only on training text.
2. Classic uses learned positions and LayerNorm. Revised uses rotary positions, RMSNorm and SwiGLU. Both use three layers, three heads, width 144, context 64, batch two and no dropout. The worker resets the batch generator to the same seed. Equal updates do not guarantee equal parameter counts or time.
3. The lowest sampled validation loss selects each checkpoint. Only then does the worker score up to 8,000 characters of the same held-out text. Bits per byte divides total negative log likelihood in bits by UTF-8 byte count. Lower is better. A positive `revised_minus_classic_bpb` favours Classic.
4. Compare dataset, split, tokenizer and test text hashes before comparing scores across runs. Exact floating-point results can differ across machines. Training time excludes evaluation and setup.

In the [recorded 25-step run](../examples/benchmark.json), Classic scored 3.8723 and Revised 3.8825 bits per byte. Both selected step 25. This small gap is one observation on one seed. The [longer historical studies](RESULTS.md) used different conditions. Do not infer general model quality from this exercise or repeatedly tune against its test text.

For a portability report, include the command, platform, package versions, fingerprints and whether both runs completed. Use public input and remove personal details. [Report an issue](https://github.com/XavierB100/vv-gpt4/issues/new/choose).
