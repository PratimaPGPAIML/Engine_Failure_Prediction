import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

EXPECTED_COLUMNS = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
    "Engine Condition",
]
TARGET = "Engine Condition"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/engine_data.csv")
    parser.add_argument("--output", default="workflow_data")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    df = pd.read_csv(input_path)
    df.columns = df.columns.str.strip()

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    df = df[EXPECTED_COLUMNS].copy()

    if df.isna().any().any():
        raise ValueError("Dataset contains missing values.")
    if df.duplicated().any():
        raise ValueError("Dataset contains duplicate rows.")
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Engine Condition must contain only 0 and 1.")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    X_train.to_csv(output_dir / "X_train.csv", index=False)
    X_test.to_csv(output_dir / "X_test.csv", index=False)
    y_train.to_csv(output_dir / "y_train.csv", index=False)
    y_test.to_csv(output_dir / "y_test.csv", index=False)

    summary = pd.DataFrame([{
        "rows": len(df),
        "columns": len(df.columns),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "target_0": int((y == 0).sum()),
        "target_1": int((y == 1).sum()),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum())
    }])
    summary.to_csv(output_dir / "data_validation_summary.csv", index=False)

    print("Data preparation completed.")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()