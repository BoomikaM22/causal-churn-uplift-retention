"""Tests for dataset ingestion, schema validation, and stratified splitting."""

import numpy as np
import pandas as pd
import pytest

from app.ml.data_loader import (
    EXPECTED_FACTOR_COLS,
    EXPECTED_PC_COLS,
    DatasetValidationError,
    assign_stratified_splits,
    load_and_prepare_dataset,
    validate_dataframe_schema,
)


def test_real_dataset_loads_and_validates():
    df, report = load_and_prepare_dataset()
    assert report.valid is True
    assert report.row_count == 11896
    assert report.feature_count == 178
    assert report.missing_total == 0
    assert report.duplicate_rows == 0
    assert set(report.constant_columns) == {"PC160", "FACTOR3"}
    assert report.treatment_counts == {"0": 2886, "1": 9010}
    assert report.outcome_counts == {"0": 11488, "1": 408}
    assert set(df["split"].unique()) == {"train", "val", "test"}

    # Verify joint stratification preserved treatment & churn rates across splits
    for split_name in ["train", "val", "test"]:
        sub = df[df["split"] == split_name]
        assert abs(sub["t"].mean() - report.treatment_rate) < 0.01
        assert abs(sub["y"].mean() - report.churn_rate) < 0.005


def test_schema_validation_rejects_invalid_treatment():
    cols = {c: [0.0, 1.0, 2.0, 3.0] for c in EXPECTED_PC_COLS}
    for c in EXPECTED_FACTOR_COLS:
        cols[c] = ["V1", "V2", "V1", "V2"]
    cols["y"] = [0, 1, 0, 0]
    cols["t"] = [0, 1, 2, 0]  # Invalid value 2
    df_bad = pd.DataFrame(cols)
    with pytest.raises(DatasetValidationError):
        validate_dataframe_schema(df_bad)


def test_schema_validation_rejects_missing_columns():
    df_bad = pd.DataFrame({"PC1": [0.1, 0.2], "t": [0, 1], "y": [0, 1]})
    with pytest.raises(DatasetValidationError):
        validate_dataframe_schema(df_bad)
