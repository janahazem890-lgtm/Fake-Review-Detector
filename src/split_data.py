from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
SPLITS_DIR = PROJECT_DIR / "data" / "splits"

SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def split_dataset(language):
    input_path = PROCESSED_DIR / f"{language}_reviews.csv"
    if not input_path.exists():
        print(f"File not found: {input_path}")
        return

    df = pd.read_csv(input_path)

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    train_path = SPLITS_DIR / f"{language}_train.csv"
    test_path = SPLITS_DIR / f"{language}_test.csv"

    train_df.to_csv(train_path, index=False, encoding="utf-8-sig")
    test_df.to_csv(test_path, index=False, encoding="utf-8-sig")

    print(f"\n{language.upper()} split completed")
    print(f"Train rows: {len(train_df)}")
    print(f"Test rows:  {len(test_df)}")
    print("\nTrain label counts:")
    print(train_df["label"].value_counts().sort_index().to_string())
    print("\nTest label counts:")
    print(test_df["label"].value_counts().sort_index().to_string())


def main():
    print("Starting train/test split (80/20 stratified, random_state=42)...")
    split_dataset("english")
    split_dataset("arabic")
    print("\nTrain/test splitting completed!")


if __name__ == "__main__":
    main()
