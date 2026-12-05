"""
Build the drift reference from the bundled sample data.

    python scripts/build_drift_reference.py

Writes backend/app/ml/reference/amount_reference.json. Re-run it only when the reference
data changes; the JSON is committed so the app does not need the sample at runtime.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.drift import REFERENCE_PATH, build_reference  # noqa: E402
from app.ml.preprocessing import preprocess  # noqa: E402


def main() -> None:
    raw = pd.read_csv(ROOT / "data" / "sample_transactions.csv")
    df, _ = preprocess(raw)
    reference = build_reference(df.loc[df["amount"] > 0, "amount"])
    REFERENCE_PATH.write_text(json.dumps(reference, indent=2), encoding="utf-8")
    print(f"wrote {REFERENCE_PATH} from {reference['sample_size']} expense rows")


if __name__ == "__main__":
    main()
