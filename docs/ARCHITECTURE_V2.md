> Historical v2 architecture. Use the [3.0 model development guide](MODEL_DEVELOPMENT_GUIDE.md) for current work.

# strategy-builder v2.4.0 Architecture — Frozen Zero-Strategy Infrastructure

## Positioning

`strategy-builder` is the frozen L2a factor-to-strategy construction and export infrastructure layer:

```text
quant-data-platform (qdata v3.6/v3.7) + factor-compute + factor-evaluation (admitted_factors_manifest.json)
        │
        ▼
strategy-builder (Frozen Zero-Strategy Infra: contract, qdata/factor bridges, primitives, weight/eval/SAA export)
        │  strategy-builder submit -> strategy-evaluation (Gate 1-4, TrialLedger, PASS passport)
        │  strategy-builder export-saa -> SAA Extension Package
        ▼
short-alpha-admission/extensions/src/short_alpha_admission_extensions/
```

## Freeze & Zero-Strategy Invariants

- **Zero strategies in repository**: `research/`, `templates/`, and `strategies/` are prohibited and actively blocked by `scripts/check_docs.py`, `scripts/check_infra_redlines.py`, and `strategy-builder doctor`.
- **Single export target**: All admitted strategies are exported as zero-dependency 3-file bundles directly into the SAA extension package (`extensions/src/short_alpha_admission_extensions/strategies/`, `extensions/src/short_alpha_admission_extensions/profiles/`, and `docs/evidence/admissions/`).
- **No further code growth**: `src/strategy_builder/` is feature-frozen at v2.4.0.
