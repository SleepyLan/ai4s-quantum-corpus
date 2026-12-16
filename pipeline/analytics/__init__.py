"""Fine-grained read-only corpus distribution analytics package for AI4S corpora."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from .aggregators import (
    ContextWindowSimulator,
    CorpusDistributionAnalyzer,
    ExactMetricAccumulator,
    build_funnel_report,
    compute_concentration_profile,
    compute_gini,
    compute_hhi_and_neff,
    compute_jsd_and_tvd,
    compute_lorenz_curve,
)
from .exporters import export_report_and_tables
from .extractors import (
    QasmFeatures,
    RecordFeatures,
    compute_cjk_metrics,
    compute_code_comment_density,
    compute_latex_math_density,
    extract_record_features,
    split_language_tags,
)
from .schema import (
    ALIGNMENT_DIMENSIONS,
    ANALYTICS_SCHEMA_VERSION,
    CONTEXT_WINDOW_LABELS,
    CONTEXT_WINDOW_TARGETS,
    CSV_TABLE_FILENAMES,
    FUNCTIONAL_CATEGORY_LABELS,
    FUNCTIONAL_CATEGORY_ORDER,
    GATE_FAMILY_ORDER,
    LENGTH_BUCKET_LABELS,
    LENGTH_BUCKETS,
    QUBIT_BUCKET_LABELS,
    QUBIT_BUCKETS,
    SEMANTIC_SLICE_LABELS,
    SEMANTIC_SLICE_ORDER,
    assign_length_bucket,
    assign_qubit_bucket,
    classify_gate_family,
    classify_semantic_slice,
    normalize_algorithm_family,
    parse_functional_category_code,
)
from .tokenizer_calib import (
    BaseTokenizerBackend,
    CallableTokenizerBackend,
    HAS_TOKENIZERS_PY,
    InProcessTokenizerBackend,
    StreamingTokenizerCalibrator,
    SubprocessTokenizerBackend,
    TokenizerCalibrationSuite,
    open_tokenizer_backend,
    parse_tokenizer_spec,
)


def render_charts(report: Dict[str, Any], output_dir: Path) -> List[Path]:
    """Lazily invoke ``pipeline.analytics.charts.render_charts``."""
    from .charts import render_charts as _render_charts

    return _render_charts(report, output_dir)


def render_dashboard(report: Dict[str, Any], output_dir: Path) -> Optional[Path]:
    """Lazily invoke ``pipeline.analytics.dashboard.render_dashboard``."""
    from .dashboard import render_dashboard as _render_dashboard

    return _render_dashboard(report, output_dir)


__all__ = [
    "ALIGNMENT_DIMENSIONS",
    "ANALYTICS_SCHEMA_VERSION",
    "BaseTokenizerBackend",
    "CONTEXT_WINDOW_LABELS",
    "CONTEXT_WINDOW_TARGETS",
    "CSV_TABLE_FILENAMES",
    "CallableTokenizerBackend",
    "ContextWindowSimulator",
    "CorpusDistributionAnalyzer",
    "ExactMetricAccumulator",
    "FUNCTIONAL_CATEGORY_LABELS",
    "FUNCTIONAL_CATEGORY_ORDER",
    "GATE_FAMILY_ORDER",
    "HAS_TOKENIZERS_PY",
    "InProcessTokenizerBackend",
    "LENGTH_BUCKETS",
    "LENGTH_BUCKET_LABELS",
    "QUBIT_BUCKETS",
    "QUBIT_BUCKET_LABELS",
    "QasmFeatures",
    "RecordFeatures",
    "SEMANTIC_SLICE_LABELS",
    "SEMANTIC_SLICE_ORDER",
    "StreamingTokenizerCalibrator",
    "SubprocessTokenizerBackend",
    "TokenizerCalibrationSuite",
    "assign_length_bucket",
    "assign_qubit_bucket",
    "build_funnel_report",
    "classify_gate_family",
    "classify_semantic_slice",
    "compute_cjk_metrics",
    "compute_code_comment_density",
    "compute_concentration_profile",
    "compute_gini",
    "compute_hhi_and_neff",
    "compute_jsd_and_tvd",
    "compute_latex_math_density",
    "compute_lorenz_curve",
    "export_report_and_tables",
    "extract_record_features",
    "normalize_algorithm_family",
    "open_tokenizer_backend",
    "parse_functional_category_code",
    "parse_tokenizer_spec",
    "render_charts",
    "render_dashboard",
    "split_language_tags",
]
