"""Dataset ingestion, schema validation, EDA diagnostics, and stratified splitting."""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

EXPECTED_PC_COLS = [f"PC{i}" for i in range(1, 161)]
EXPECTED_FACTOR_COLS = [f"FACTOR{i}" for i in range(1, 19)]
TREATMENT_COL = "t"
OUTCOME_COL = "y"
EXPECTED_ALL_COLS = EXPECTED_PC_COLS + EXPECTED_FACTOR_COLS + [OUTCOME_COL, TREATMENT_COL]
CONSTANT_COLS_KNOWN = ["PC160", "FACTOR3"]


class DatasetValidationError(ValueError):
    """Raised when the dataset fails schema or integrity validation."""


@dataclass
class DatasetValidationReport:
    row_count: int
    column_count: int
    feature_count: int
    active_feature_count: int
    missing_total: int
    missing_by_column: dict[str, int]
    duplicate_rows: int
    constant_columns: list[str]
    treatment_counts: dict[str, int]
    outcome_counts: dict[str, int]
    contingency: dict[str, int]
    treatment_rate: float
    churn_rate: float
    control_churn_rate: float
    treated_churn_rate: float
    naive_ate_churn: float
    naive_retention_uplift: float
    first_half_treatment_rate: float
    second_half_treatment_rate: float
    extreme_outlier_rows: int
    valid: bool
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_dataframe_schema(df: pd.DataFrame) -> DatasetValidationReport:
    """Validate schema, types, missing values, duplicates, and treatment/outcome invariants."""
    missing_cols = [c for c in EXPECTED_ALL_COLS if c not in df.columns]
    if missing_cols:
        raise DatasetValidationError(f"Missing required columns: {missing_cols[:10]}")

    if len(df) == 0:
        raise DatasetValidationError("Dataset is empty.")

    # Verify treatment and outcome columns are strictly binary {0, 1}
    t_vals = set(df[TREATMENT_COL].dropna().unique().tolist())
    y_vals = set(df[OUTCOME_COL].dropna().unique().tolist())
    if not t_vals.issubset({0, 1}) or df[TREATMENT_COL].isna().any():
        raise DatasetValidationError(f"Treatment column '{TREATMENT_COL}' must be binary {{0, 1}}, got {t_vals}")
    if not y_vals.issubset({0, 1}) or df[OUTCOME_COL].isna().any():
        raise DatasetValidationError(f"Outcome column '{OUTCOME_COL}' must be binary {{0, 1}}, got {y_vals}")

    # Verify PC columns are numeric
    non_numeric_pc = [c for c in EXPECTED_PC_COLS if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric_pc:
        raise DatasetValidationError(f"Non-numeric PC columns detected: {non_numeric_pc}")

    missing_series = df[EXPECTED_ALL_COLS].isna().sum()
    missing_by_col = {col: int(cnt) for col, cnt in missing_series.items() if cnt > 0}
    missing_total = int(missing_series.sum())
    duplicate_rows = int(df.duplicated().sum())

    # Identify zero-variance or near-zero-variance columns
    constant_cols: list[str] = []
    for c in EXPECTED_PC_COLS:
        if float(df[c].std(ddof=0)) < 1e-12:
            constant_cols.append(c)
    for c in EXPECTED_FACTOR_COLS:
        if df[c].nunique(dropna=False) <= 1:
            constant_cols.append(c)

    t_counts = {str(int(k)): int(v) for k, v in df[TREATMENT_COL].value_counts().to_dict().items()}
    y_counts = {str(int(k)): int(v) for k, v in df[OUTCOME_COL].value_counts().to_dict().items()}

    n_00 = int(((df[TREATMENT_COL] == 0) & (df[OUTCOME_COL] == 0)).sum())
    n_01 = int(((df[TREATMENT_COL] == 0) & (df[OUTCOME_COL] == 1)).sum())
    n_10 = int(((df[TREATMENT_COL] == 1) & (df[OUTCOME_COL] == 0)).sum())
    n_11 = int(((df[TREATMENT_COL] == 1) & (df[OUTCOME_COL] == 1)).sum())

    n_ctrl = n_00 + n_01
    n_trt = n_10 + n_11
    ctrl_churn = n_01 / n_ctrl if n_ctrl > 0 else 0.0
    trt_churn = n_11 / n_trt if n_trt > 0 else 0.0
    naive_ate = trt_churn - ctrl_churn

    mid = len(df) // 2
    first_half_t = float(df[TREATMENT_COL].iloc[:mid].mean())
    second_half_t = float(df[TREATMENT_COL].iloc[mid:].mean())

    # Count rows with extreme |z| > 8 on active PC features
    active_pc = [c for c in EXPECTED_PC_COLS if c not in constant_cols]
    pc_vals = df[active_pc].to_numpy(dtype=np.float64)
    stds = np.std(pc_vals, axis=0)
    stds[stds < 1e-12] = 1.0
    z_scores = np.abs((pc_vals - np.mean(pc_vals, axis=0)) / stds)
    extreme_outlier_rows = int((z_scores.max(axis=1) > 8.0).sum())

    warnings: list[str] = []
    if constant_cols:
        warnings.append(f"Zero/near-zero variance columns excluded from modeling: {constant_cols}")
    if abs(first_half_t - second_half_t) > 0.05:
        warnings.append(
            f"Row-order wave drift detected in treatment rate ({first_half_t:.3f} vs {second_half_t:.3f}); "
            "shuffled joint (t, y) stratification enforced."
        )
    if extreme_outlier_rows > 0:
        warnings.append(f"{extreme_outlier_rows} records have extreme PC outliers (|z| > 8); RobustScaler recommended.")

    return DatasetValidationReport(
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        feature_count=len(EXPECTED_PC_COLS) + len(EXPECTED_FACTOR_COLS),
        active_feature_count=len(EXPECTED_PC_COLS) + len(EXPECTED_FACTOR_COLS) - len(constant_cols),
        missing_total=missing_total,
        missing_by_column=missing_by_col,
        duplicate_rows=duplicate_rows,
        constant_columns=constant_cols,
        treatment_counts=t_counts,
        outcome_counts=y_counts,
        contingency={"t0_y0": n_00, "t0_y1": n_01, "t1_y0": n_10, "t1_y1": n_11},
        treatment_rate=float(df[TREATMENT_COL].mean()),
        churn_rate=float(df[OUTCOME_COL].mean()),
        control_churn_rate=float(ctrl_churn),
        treated_churn_rate=float(trt_churn),
        naive_ate_churn=float(naive_ate),
        naive_retention_uplift=float(-naive_ate),
        first_half_treatment_rate=first_half_t,
        second_half_treatment_rate=second_half_t,
        extreme_outlier_rows=extreme_outlier_rows,
        valid=True,
        warnings=warnings,
    )


def assign_stratified_splits(
    df: pd.DataFrame,
    test_size: float = 0.20,
    val_size_of_dev: float = 0.25,
    random_state: int = 42,
) -> pd.Series:
    """Assign 'train' (60%), 'val' (20%), and 'test' (20%) via shuffled joint (t, y) stratification."""
    strata = df[TREATMENT_COL].astype(int) * 2 + df[OUTCOME_COL].astype(int)
    splitter_outer = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    dev_idx, test_idx = next(splitter_outer.split(df, strata))

    dev_strata = strata.iloc[dev_idx]
    splitter_inner = StratifiedShuffleSplit(n_splits=1, test_size=val_size_of_dev, random_state=random_state)
    train_rel, val_rel = next(splitter_inner.split(df.iloc[dev_idx], dev_strata))

    splits = pd.Series("train", index=df.index, dtype="object")
    splits.iloc[dev_idx[val_rel]] = "val"
    splits.iloc[test_idx] = "test"
    return splits


def load_and_prepare_dataset(
    csv_path: str | Path | None = None,
    force_reload: bool = False,
) -> tuple[pd.DataFrame, DatasetValidationReport]:
    """Load dataset, validate schema, assign reproducible splits, and cache to Parquet."""
    settings = get_settings()
    src = Path(csv_path or settings.raw_dataset_path)
    processed_dir = Path(settings.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = processed_dir / "dataset_validated.parquet"
    report_path = processed_dir / "validation_report.json"

    if not force_reload and parquet_path.exists() and report_path.exists():
        df = pd.read_parquet(parquet_path)
        with open(report_path, "r", encoding="utf-8") as f:
            rep_dict = json.load(f)
        report = DatasetValidationReport(**rep_dict)
        return df, report

    if not src.exists():
        raise FileNotFoundError(f"Dataset file not found at {src}")

    logger.info("Loading raw CSV dataset", extra={"extra_fields": {"path": str(src)}})
    df = pd.read_csv(src)

    # Normalize factor columns to clean string
    for col in EXPECTED_FACTOR_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    report = validate_dataframe_schema(df)

    df = df.copy()
    df["customer_index"] = np.arange(1, len(df) + 1, dtype=np.int64)
    df["split"] = assign_stratified_splits(
        df,
        test_size=settings.test_size,
        val_size_of_dev=0.25,
        random_state=settings.random_state,
    )

    df.to_parquet(parquet_path, index=False)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2)

    logger.info(
        "Validated and cached dataset",
        extra={"extra_fields": {"rows": len(df), "parquet": str(parquet_path)}},
    )
    return df, report


def get_active_feature_columns(constant_columns: list[str] | None = None) -> tuple[list[str], list[str]]:
    """Return active PC and FACTOR feature lists after dropping constant columns."""
    const = set(constant_columns if constant_columns is not None else CONSTANT_COLS_KNOWN)
    pc_cols = [c for c in EXPECTED_PC_COLS if c not in const]
    factor_cols = [c for c in EXPECTED_FACTOR_COLS if c not in const]
    return pc_cols, factor_cols
