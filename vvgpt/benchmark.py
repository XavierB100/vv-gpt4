"""Compare two Nano decoders on the same text, without a server or model download."""
import argparse
import json
import platform
import sys
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .data import split_text
from .lab import add_partitioned_dataset, run_summary, start_run
from .store import Store
from .worker import work

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "shakespeare.txt"


def compare(text, steps, seed, device):
    results = []

    def train(store, rid):
        (store.root / "runs" / rid).mkdir()
        work(store.root, rid, device=None if device == "auto" else device)

    with TemporaryDirectory(prefix="vvgpt-benchmark-") as root:
        store = Store(root)
        dataset = add_partitioned_dataset(
            store, "Benchmark", split_text(text), {"split": "chronological"}, compact=True
        )
        for architecture in ("classic", "revised"):
            payload = dict(dataset=dataset, architecture=architecture, tokenizer="compact",
                           size="nano", steps=steps, seed=seed, batch=2, context=64,
                           eval_every=(steps + 4) // 5, patience=100, dropout=0)
            with redirect_stdout(sys.stderr):
                rid = start_run(store, payload, runner=train)
            summary = run_summary(store, rid)
            config = json.loads(store.rows("SELECT config FROM runs WHERE id=?", (rid,))[0]["config"])
            del config["dataset"]  # Temporary database key
            curve = store.rows("SELECT step,train,val,lr FROM metrics WHERE run=? ORDER BY step", (rid,))
            if summary["step"] != steps or "test" not in summary:
                raise RuntimeError("Incomplete run. No comparison generated.")
            results.append(dict(config=config, summary=summary, curve=curve))

    first, second = results
    for key in ("codec_sha256", "split_sha256", "dataset_sha256"):
        if first["config"][key] != second["config"][key]:
            raise RuntimeError(f"Cannot compare runs with different {key}.")
    a, b = (result["summary"]["test"] for result in results)
    if a["text_sha256"] != b["text_sha256"]:
        raise RuntimeError("Held-out text differs.")
    return dict(schema=1, python=platform.python_version(), torch=version("torch"),
                tokenizers=version("tokenizers"), platform=platform.system(),
                machine=platform.machine(), runs=results,
                revised_minus_classic_bpb=b["bits_per_byte"] - a["bits_per_byte"])


def render_report(report):
    """Render a portable report using only numeric results and environment metadata."""
    env = Environment(loader=FileSystemLoader(EXAMPLE.parent.parent / "templates"),
                      autoescape=True, undefined=StrictUndefined)
    losses = [row[key] for run in report["runs"] for row in run["curve"]
              for key in ("train", "val")]
    padding = max(0.01, (max(losses) - min(losses)) * 0.08)
    return env.get_template("benchmark.html").render(
        report=report, low=min(losses) - padding, high=max(losses) + padding
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, default=EXAMPLE, help="UTF-8 corpus (default: bundled Shakespeare)")
    parser.add_argument("--steps", type=int, default=25, help="Updates per model (2–5000)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "auto"], default="cpu")
    parser.add_argument("--output", type=Path, help="New .html or .json report (default: JSON on stdout)")
    args = parser.parse_args()
    if not 2 <= args.steps <= 5000 or not 0 <= args.seed <= 2147483647:
        parser.error("Use 2–5000 steps and a seed between 0 and 2147483647.")
    if args.output and args.output.suffix.lower() not in {".json", ".html"}:
        parser.error("Choose a .json or .html output file.")
    if args.output and args.output.exists():
        parser.error("Output already exists. Choose a new file.")
    try:
        report = compare(args.text.read_text(encoding="utf-8-sig"), args.steps, args.seed, args.device)
        data = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            if args.output.suffix.lower() == ".html":
                data = render_report(report)
            with args.output.open("x", encoding="utf-8") as target:
                target.write(data)
        else:
            sys.stdout.write(data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for run in report["runs"]:
        result = run["summary"]
        print(f"{result['architecture']:7}  {result['test']['bits_per_byte']:.4f} bits/byte"
              f"  best step {result['best_step']}  {result['device']}", file=sys.stderr)
    print("Lower is better on this slice. A short run cannot establish language quality.", file=sys.stderr)


if __name__ == "__main__":
    main()
