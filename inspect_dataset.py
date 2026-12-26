
import pandas as pd
from pathlib import Path

file_path = Path.home() / "Downloads" / "HiSeqV2.gz"

if not file_path.exists():
    print("Dataset not found:", file_path)
else:
    df = pd.read_csv(
        file_path,
        sep="\t",
        compression="gzip",
        index_col=0,
        low_memory=False
    )

    print("DATASET SIZE:", df.shape)

    print("\nFIRST 5 GENES:")
    print(df.head())

    print("\nFIRST 10 SAMPLE IDs:")
    print(df.columns[:10].tolist())

    print("\nDUPLICATE GENES:", df.index.duplicated().sum())
    print("DUPLICATE SAMPLES:", df.columns.duplicated().sum())

    numeric = df.apply(pd.to_numeric, errors="coerce")

    print("\nMISSING VALUES:", numeric.isna().sum().sum())
    print("NON-NUMERIC VALUES:", df.size - numeric.notna().sum().sum())

    sample_types = {}
    for sample in df.columns:
        parts = str(sample).split("-")
        if len(parts) >= 4 and len(parts[3]) >= 2:
            code = parts[3][:2]
            sample_types[code] = sample_types.get(code, 0) + 1

    print("\nTCGA SAMPLE TYPES:", sample_types)
#just for checking our data set good or not 

print("\nEXPRESSION VALUE ANALYSIS")

print("\nStatistical Summary:")
print(numeric.describe().round(3))

print("\nPercentiles:")
print(numeric.quantile([0, 0.25, 0.50, 0.75, 0.95, 0.99, 1]).round(3))

print("\nMinimum value:", numeric.min().min())
print("Maximum value:", numeric.max().max())
print("Zero values:", (numeric == 0).sum().sum())
print("Negative values:", (numeric < 0).sum().sum())
