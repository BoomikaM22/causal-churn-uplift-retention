"""Leakage-free preprocessing pipelines for Orange Belgium telecom features."""

import inspect
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler

from app.ml.data_loader import get_active_feature_columns


def _make_ohe() -> OneHotEncoder:
    """Create OneHotEncoder compatible across scikit-learn 1.1+ and 1.2+."""
    sig = inspect.signature(OneHotEncoder.__init__)
    if "sparse_output" in sig.parameters:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(
    pc_cols: list[str] | None = None,
    factor_cols: list[str] | None = None,
    encode_mode: Literal["onehot", "ordinal"] = "onehot",
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer fit only on training data."""
    if pc_cols is None or factor_cols is None:
        default_pc, default_fac = get_active_feature_columns()
        pc_cols = pc_cols if pc_cols is not None else default_pc
        factor_cols = factor_cols if factor_cols is not None else default_fac

    num_steps: list = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        # RobustScaler resists extreme PCA outliers (e.g. PC1=220, PC2=-244)
        num_steps.append(("scaler", RobustScaler()))
    num_pipe = Pipeline(num_steps)

    if encode_mode == "onehot":
        cat_encoder = _make_ohe()
    else:
        cat_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", cat_encoder),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, pc_cols),
            ("cat", cat_pipe, factor_cols),
        ],
        remainder="drop",
    )


def extract_feature_names(preprocessor: ColumnTransformer, pc_cols: list[str], factor_cols: list[str]) -> list[str]:
    """Extract ordered human-readable feature names after fitting ColumnTransformer."""
    names: list[str] = list(pc_cols)
    cat_pipe = preprocessor.named_transformers_["cat"]
    encoder = cat_pipe.named_steps["encoder"]
    if isinstance(encoder, OneHotEncoder):
        for col, cats in zip(factor_cols, encoder.categories_):
            for c in cats:
                names.append(f"{col}={c}")
    else:
        names.extend(factor_cols)
    return names


def prepare_inference_frame(
    records: list[dict],
    pc_cols: list[str],
    factor_cols: list[str],
) -> pd.DataFrame:
    """Coerce unseen customer dicts into a clean DataFrame matching training feature columns."""
    rows = []
    for rec in records:
        row: dict = {}
        for col in pc_cols:
            val = rec.get(col, np.nan)
            try:
                row[col] = float(val) if val is not None and val != "" else np.nan
            except (TypeError, ValueError):
                row[col] = np.nan
        for col in factor_cols:
            val = rec.get(col, None)
            row[col] = str(val).strip() if val is not None and str(val).strip() != "" else np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=pc_cols + factor_cols)
