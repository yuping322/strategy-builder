"""Deterministic synthetic qdata v3.6 lake, factor_manifest/1.0, and live_reference_bundle fixtures.

STRICTLY for unit tests, CI smoke invariants, and integration testing — NEVER return evidence.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def make_synthetic_market_panel(
    *,
    n_days: int = 120,
    n_symbols: int = 20,
    start_date: str = "2024-01-02",
    seed: int = 42,
    alpha_spread: float = 0.00025,
    vol_spread: float = 0.0,
    base_price: float = 15.0,
) -> pd.DataFrame:
    """Create a deterministic, PIT-clean A-share market panel compatible with qdata v3.6 & strategy-evaluation."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start_date, periods=n_days)
    industries = ("Tech", "Finance", "Consumer", "Healthcare", "Industrial")
    rows: list[dict[str, object]] = []

    for i in range(n_symbols):
        sym = f"{600000 + i:06d}.SH" if i % 2 == 0 else f"{1 + i:06d}.SZ"
        ind = industries[(i // 5) % len(industries)]
        tier = i % 5
        drift = 0.0004 + tier * alpha_spread
        vol = max(0.006, 0.016 - (tier - 2) * (vol_spread / 2.0))
        rets = rng.normal(drift, vol, size=n_days)
        close = base_price * np.cumprod(1.0 + rets)
        open_p = close * (1.0 + rng.normal(0.0, 0.003, size=n_days))
        high_p = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.005, size=n_days)))
        low_p = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.005, size=n_days)))
        vwap = (open_p + high_p + low_p + close) / 4.0
        amount = rng.uniform(5e7, 3e8, size=n_days)
        volume = amount / np.maximum(vwap, 1e-6)
        adv20 = pd.Series(amount).rolling(20, min_periods=1).mean().to_numpy()

        for j, dt in enumerate(dates):
            rows.append(
                {
                    "date": dt,
                    "symbol": sym,
                    "open": float(open_p[j]),
                    "high": float(high_p[j]),
                    "low": float(low_p[j]),
                    "close": float(close[j]),
                    "vwap": float(vwap[j]),
                    "volume": float(volume[j]),
                    "amount": float(amount[j]),
                    "adj_factor": 1.0,
                    "adv20": float(adv20[j]),
                    "is_suspended": False,
                    "is_limit_up": False,
                    "is_limit_down": False,
                    "industry": ind,
                }
            )
    return pd.DataFrame(rows)


def write_synthetic_qdata_lake(
    root: Path,
    *,
    n_days: int = 260,
    n_symbols: int = 24,
    seed: int = 42,
    alpha_spread: float = 0.00025,
    vol_spread: float = 0.0,
    base_price: float = 15.0,
) -> Path:
    """Write a qdata v3.6 compliant ZSTD Parquet lake partitioned by year (date32[day])."""
    panel = make_synthetic_market_panel(
        n_days=n_days,
        n_symbols=n_symbols,
        start_date="2023-01-03",
        seed=seed,
        alpha_spread=alpha_spread,
        vol_spread=vol_spread,
        base_price=base_price,
    )
    daily_dir = root / "market_data" / "daily" / "stock_daily"
    daily_dir.mkdir(parents=True, exist_ok=True)

    panel["year"] = pd.to_datetime(panel["date"]).dt.year
    for yr, grp in panel.groupby("year"):
        out_df = grp.drop(columns=["year"]).copy()
        out_df["date"] = pd.to_datetime(out_df["date"]).dt.date
        table = pa.Table.from_pandas(out_df, preserve_index=False)
        # Ensure date column is strictly pa.date32()
        idx = table.schema.get_field_index("date")
        table = table.set_column(idx, "date", table.column("date").cast(pa.date32()))
        pq.write_table(table, daily_dir / f"{yr}.parquet", compression="zstd")
    return root


def write_synthetic_factor_manifest(path: Path) -> Path:
    """Write a valid factor_manifest/1.0 JSON covering MAIN_POOL and GATE_ONLY factors."""
    payload = {
        "schema_version": "factor_manifest/1.0",
        "factor_compute_commit": "2d3e3dd_test",
        "factor_evaluation_commit": "8f0fbed_test",
        "generated_at": "2026-12-22T00:00:00Z",
        "factors": {
            "fc_quality_stability_60d": {
                "route": "MAIN_POOL",
                "direction": 1,
                "best_horizon": 20,
                "gate6_pass": True,
            },
            "fc_crowding_vol_gate_20d": {
                "route": "GATE_ONLY",
                "direction": -1,
                "best_horizon": 20,
                "gate6_pass": True,
            },
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def write_synthetic_reference_bundle(bundle_dir: Path, *, dates: pd.DatetimeIndex, seed: int = 7) -> Path:
    """Write a minimal live_reference_bundle directory compatible with strategy-evaluation v0.3.2."""
    rng = np.random.default_rng(seed)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    ret_df = pd.DataFrame(
        {
            "date": dates,
            "live_core_engine": rng.normal(0.0003, 0.011, size=len(dates)),
        }
    )
    ret_df.to_parquet(bundle_dir / "live_engine_returns.parquet", index=False)

    f5_df = pd.DataFrame(
        {
            "date": dates,
            "mkt": rng.normal(0.0002, 0.012, size=len(dates)),
            "smb": rng.normal(0.0, 0.006, size=len(dates)),
            "hml": rng.normal(0.0, 0.005, size=len(dates)),
            "mom": rng.normal(0.0, 0.007, size=len(dates)),
            "liq": rng.normal(0.0, 0.004, size=len(dates)),
        }
    )
    f5_df.to_parquet(bundle_dir / "pit_factors_5f.parquet", index=False)

    feeds = {
        "schema_version": "production_feeds_catalog/1.0",
        "feeds": ["fulla_daily", "etf_daily", "ah_daily"],
    }
    (bundle_dir / "production_feeds_catalog.json").write_text(json.dumps(feeds, indent=2), encoding="utf-8")
    meta = {
        "schema_version": "live_reference_bundle/1.0",
        "generated_at": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (bundle_dir / "bundle_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return bundle_dir


def write_synthetic_strategy_fixture(
    root: Path,
    *,
    strategy_id: str = "demo_quality_v1",
    signal_origin: str = "factor",
    preset_name: str = "standard_20",
) -> tuple[Path, Path]:
    """Write a minimal zero-dep synthetic strategy.py and card.yaml inside a temp test directory.

    STRICTLY for unit/integration tests of strategy-builder infrastructure — never production code.
    """
    root.mkdir(parents=True, exist_ok=True)
    strategy_py = root / "strategy.py"
    strategy_py.write_text(
        (
            '"""Synthetic test-only strategy fixture for infrastructure verification."""\n\n'
            "from __future__ import annotations\n\n"
            "import numpy as np\n"
            "import pandas as pd\n\n\n"
            "def build_weights(ctx):\n"
            "    df = ctx.market_data.copy()\n"
            "    if df.empty:\n"
            "        return pd.DataFrame(columns=['date', 'symbol', 'weight'])\n"
            "    df['date'] = pd.to_datetime(df['date'])\n"
            "    if ctx.as_of is not None:\n"
            "        df = df[df['date'] <= pd.Timestamp(ctx.as_of)]\n"
            "    if df.empty:\n"
            "        return pd.DataFrame(columns=['date', 'symbol', 'weight'])\n"
            "    top_k = int(ctx.preset_params.get('top_k', 5))\n"
            "    rows = []\n"
            "    for dt, grp in df.groupby('date', sort=True):\n"
            "        elig = grp[~grp.get('is_suspended', pd.Series(False, index=grp.index)).astype(bool)]\n"
            "        elig = elig[np.isfinite(pd.to_numeric(elig['close'], errors='coerce'))]\n"
            "        picked = elig.sort_values('symbol').head(max(1, top_k))\n"
            "        if picked.empty:\n"
            "            continue\n"
            "        w = 1.0 / float(len(picked))\n"
            "        for sym in picked['symbol']:\n"
            "            rows.append({'date': dt, 'symbol': str(sym), 'weight': w})\n"
            "    return pd.DataFrame(rows, columns=['date', 'symbol', 'weight'])\n"
        ),
        encoding="utf-8",
    )

    factor_block = ""
    if signal_origin == "factor":
        factor_block = (
            "factor_deps:\n"
            "  - factor_id: fc_quality_stability_60d\n"
            "    usage: primary\n"
            "  - factor_id: fc_crowding_vol_gate_20d\n"
            "    usage: gate\n"
        )
    card_yaml = root / "card.yaml"
    card_yaml.write_text(
        (
            f"strategy_id: {strategy_id}\n"
            f"family_id: {strategy_id}_family\n"
            "version: '1.0.0'\n"
            "track: low_freq\n"
            "rebalance_type: periodic\n"
            "execution_timing: t_close_to_t1_vwap\n"
            "required_data_feeds:\n"
            "  - fulla_daily\n"
            "max_portfolio_weight: 0.25\n"
            "max_single_stock_weight: 0.20\n"
            f"signal_origin: {signal_origin}\n"
            f"{factor_block}"
            "presets:\n"
            f"  {preset_name}:\n"
            "    tranche_divisor: 2\n"
            "    params:\n"
            "      top_k: 5\n"
        ),
        encoding="utf-8",
    )
    return strategy_py, card_yaml


def write_weights_evidence(directory: Path) -> dict[str, str]:
    from strategy_builder.contract import compute_weights_sha256

    weights = pd.DataFrame({"date": ["2026-01-05"], "symbol": ["600000.SH"], "weight": [0.1]})
    path = directory / "weights.parquet"
    weights.to_parquet(path, index=False)
    return {"weights_path": path.name, "weights_sha256": compute_weights_sha256(weights)}
