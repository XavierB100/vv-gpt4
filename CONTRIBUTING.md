# Contributing to VV-GPT

A useful first contribution is to reproduce the [CPU comparison](docs/BENCHMARK.md) on a machine you already have. Check [open issues](https://github.com/XavierB100/vv-gpt4/issues) for existing reports. If a run fails, include the command, OS and architecture, Python and PyTorch versions, expected behaviour and the smallest public input that reproduces it. A negative result is useful.

## Working on a change

1. Fork and clone the repository. Create a branch from current main.
2. Follow [environment setup](docs/DEVELOPMENT.md). Use an empty workspace and the bundled corpus. Keep personal checkpoints, chat exports and local configuration out of commits and reports.
3. Add a regression test for a bug or a minimal example for a feature. Run `python -m pytest -q` and `git diff --check`. For UI or lifecycle changes, also run the [browser workflow](docs/DEVELOPMENT.md#real-browser-workflow).
4. Open a focused pull request explaining the observable change, commands run, and untested platforms. Link any related issue. For UI changes include a screenshot with public data.

For model changes, keep the input split, tokenizer, seed and update budget fixed where possible. Report parameter counts, time and held-out scores separately. Keep unsuccessful runs and describe differences in compute. Avoid selecting settings against the test slice.

By contributing code you agree to provide it under the [MIT license](LICENSE). Identify adapted code and include upstream notices. Discuss new dependencies, datasets or model files before submitting them.

Use [private reporting](SECURITY.md) for vulnerabilities.
