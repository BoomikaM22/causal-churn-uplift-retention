"""Standalone Exploratory Data Analysis (EDA) report generator for Orange Belgium dataset."""

import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.ml.data_loader import get_active_feature_columns, load_and_prepare_dataset


def main() -> None:
    df, report = load_and_prepare_dataset()
    pc_cols, factor_cols = get_active_feature_columns(report.constant_columns)

    eda_summary = {
        "validation": report.to_dict(),
        "split_counts": df["split"].value_counts().to_dict(),
        "top_10_pc_summary": df[pc_cols[:10]].describe().T[["mean", "std", "min", "50%", "max"]].round(4).to_dict(orient="index"),
        "factor_cardinality": {c: int(df[c].nunique()) for c in factor_cols},
    }
    out_path = Path(get_settings().processed_dir) / "eda_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    print(f"EDA report written to {out_path}")


if __name__ == "__main__":
    main()
