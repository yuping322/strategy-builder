"""Private sandbox entry. Only this process imports the generated code."""

from __future__ import annotations

import json
import resource
import sys
from pathlib import Path


def main() -> None:
    for kind, value in [
        (resource.RLIMIT_CPU, 600),
        (resource.RLIMIT_FSIZE, 128 * 1024**2),
        (resource.RLIMIT_NOFILE, 128),
        (resource.RLIMIT_CORE, 0),
    ]:
        hard = resource.getrlimit(kind)[1]
        if hard != resource.RLIM_INFINITY:
            value = min(value, hard)
        resource.setrlimit(kind, (value, value))
    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3, 8 * 1024**3))
        resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.append(str(Path.cwd()))
    if sys.argv[1] == "evaluate":
        from strategy_evaluation.cli import main as evaluate

        rc = evaluate(sys.argv[2:])
        if rc not in (0, 2) or not list(Path("output").glob("*_passport.json")):
            raise RuntimeError(f"SE failed ({rc})")
        return

    import candidate  # type: ignore[import-not-found]
    import pandas as pd
    import pyarrow.parquet as pq

    from strategy_builder.contract import StrategyContext, load_strategy_card

    card = load_strategy_card(Path("card.yaml"))
    # RLIMIT_NPROC includes the runner's other threads on Linux. Avoid Arrow's
    # dataset scanner and background I/O pool for this single, local file.
    with pq.ParquetFile("panel.parquet", pre_buffer=False) as source:
        panel = source.read(use_threads=False).to_pandas(use_threads=False)
    probes = json.loads(Path("probes.json").read_bytes())
    for i, preset in enumerate(card.presets):
        for j, probe in enumerate(probes):
            block = panel.copy()
            cutoff = block.date.max()
            if probe == "full":
                cutoff = None
            elif probe == "shuffle":
                block = block.sample(frac=1, random_state=7).reset_index(drop=True)
            elif probe == "prefix":
                days = sorted(block.date.unique())
                cutoff = days[(len(days) - 1) * 2 // 3]
                block = block.loc[block.date <= cutoff].copy()
            elif probe.startswith("factor:"):
                col = probe[7:]
                block[col] = block.groupby("date")[col].transform(lambda x: x.iloc[::-1].to_numpy())
            elif probe.startswith("zero:"):
                block[probe[5:]] = 0.0
            ctx = StrategyContext(block, cutoff, dict(preset.params), card, 0)
            result = candidate.build_weights(ctx)
            if not isinstance(result, pd.DataFrame) or set(result.columns) != {
                "date",
                "symbol",
                "weight",
            }:
                raise ValueError("expected DataFrame(date,symbol,weight)")
            if result.columns.has_duplicates or len(result) > len(block):
                raise ValueError("invalid weight dimensions")
            if result.weight.isna().any() or not pd.api.types.is_numeric_dtype(result.weight):
                raise ValueError("weights must be numeric and complete")
            result.to_json(
                f"output/{i}-{j}.json", orient="records", date_format="iso", double_precision=15
            )


if __name__ == "__main__":
    main()
