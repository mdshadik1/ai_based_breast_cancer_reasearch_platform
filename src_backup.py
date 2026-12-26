
import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import DATA_PATH


def load_expression_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(
        DATA_PATH,
        sep="\t",
        compression="gzip",
        index_col=0,
        low_memory=False
    )

    df = df.apply(pd.to_numeric, errors="coerce")

    print("Dataset loaded successfully!")
    print("Genes:", df.shape[0])
    print("Samples:", df.shape[1])

    return df


if __name__ == "__main__":
    expression = load_expression_data()
    print(expression.head())
