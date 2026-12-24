"""Run or resume a saved batch without the browser:

    .\\.venv\\Scripts\\python.exe -m biocrrl.experiments.batch_cli --spec "artifacts/batch_runs/<name>/batch_spec.json"

Finished trials are skipped, so the same command resumes an interrupted batch.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from biocrrl.experiments.benchmark_data import TMP_DIR, WORKSPACE_ROOT


def _print_table(rows: list[dict], columns: list[str]) -> None:
    widths = [max(len(c), *(len(_cell(r.get(c))) for r in rows)) for c in columns]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True)))
    for row in rows:
        print("  ".join(_cell(row.get(c)).ljust(w) for c, w in zip(columns, widths, strict=True)))


def _cell(value: object) -> str:
    return f"{value:.4f}" if isinstance(value, float) else "" if value is None else str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run or resume a Bio-CR-RL batch saved from the workbench.")
    parser.add_argument("--spec", required=True, type=Path, help="Path to batch_spec.json.")
    args = parser.parse_args(argv)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TEMP", str(TMP_DIR))
    os.environ.setdefault("TMP", str(TMP_DIR))
    from biocrrl.experiments import batch_report
    from biocrrl.experiments.batch_runner import BatchRunner, TrialStore
    from biocrrl.experiments.batch_spec import BatchSpec

    path = args.spec if args.spec.is_absolute() else WORKSPACE_ROOT / args.spec
    if not path.is_file():
        print(f"No batch specification at {path}.", file=sys.stderr)
        return 2
    spec = BatchSpec.load(path)
    print(f"Batch '{spec.name}': {len(spec.datasets)} dataset entries, {len(spec.configs())} configurations, "
          f"{len(spec.seeds)} seeds, {spec.mode}. Results: {path.parent / 'trials'}")
    runner = BatchRunner(spec, TrialStore(path.parent),
                         on_progress=lambda done, total, label: print(f"[{done}/{total}] {label}", flush=True))
    try:
        records = runner.run()
    except KeyboardInterrupt:
        print("\nStopped. Finished trials are saved; run the same command to resume.", file=sys.stderr)
        return 130
    failed = [r for r in records if r.get("error")]
    summary = batch_report.across_datasets(batch_report.per_dataset(records, spec.metric), spec.metric)
    if summary:
        print(f"\nAcross datasets ({spec.metric}):")
        _print_table(summary, list(summary[0]))
    print(f"\n{len(records) - len(failed)} trials finished, {len(failed)} failed.")
    for r in failed:
        print(f"  {r['dataset']} | {r['config_label']} | seed {r['seed']}: {r['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
