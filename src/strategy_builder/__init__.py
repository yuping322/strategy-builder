"""L2a Strategy Construction Layer (`strategy_builder`)."""

from strategy_builder.contract import (
    ALLOWED_EXECUTION_TIMINGS,
    ALLOWED_FACTOR_USAGES,
    ALLOWED_REBALANCE_TYPES,
    ALLOWED_SIGNAL_ORIGINS,
    ALLOWED_SIGNAL_SEMANTICS,
    ALLOWED_TRACKS,
    MAX_PRESETS,
    FactorDependency,
    PresetSpec,
    StrategyCard,
    StrategyContext,
    compute_weights_sha256,
    load_strategy_card,
    validate_target_weights_frame,
)
from strategy_builder.manifest_loader import (
    ALLOWED_ROUTES,
    ALLOWED_SCHEMA_VERSIONS,
    AdmittedFactorEntry,
    FactorManifest,
    ManifestValidationResult,
    compute_manifest_sha256,
    load_factor_manifest,
    validate_card_against_manifest,
)
from strategy_builder.qdata_bridge import (
    ENV_QDATA_ROOT,
    QDataLakeError,
    canonicalize_a_share_symbol,
    load_qdata_market_panel,
    load_qdata_table,
)
from strategy_builder.weight_exporter import (
    ExportedWeightsArtifact,
    export_target_weights,
)

__version__ = "2.3.1"

__all__ = [
    "ALLOWED_EXECUTION_TIMINGS",
    "ALLOWED_FACTOR_USAGES",
    "ALLOWED_REBALANCE_TYPES",
    "ALLOWED_ROUTES",
    "ALLOWED_SCHEMA_VERSIONS",
    "ALLOWED_SIGNAL_ORIGINS",
    "ALLOWED_SIGNAL_SEMANTICS",
    "ALLOWED_TRACKS",
    "ENV_QDATA_ROOT",
    "MAX_PRESETS",
    "AdmittedFactorEntry",
    "ExportedWeightsArtifact",
    "FactorDependency",
    "FactorManifest",
    "ManifestValidationResult",
    "PresetSpec",
    "QDataLakeError",
    "StrategyCard",
    "StrategyContext",
    "__version__",
    "canonicalize_a_share_symbol",
    "compute_manifest_sha256",
    "compute_weights_sha256",
    "export_target_weights",
    "load_factor_manifest",
    "load_qdata_market_panel",
    "load_qdata_table",
    "load_strategy_card",
    "validate_card_against_manifest",
    "validate_target_weights_frame",
]
