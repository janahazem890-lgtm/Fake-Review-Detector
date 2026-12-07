from pathlib import Path
import pandas as pd

# Project folders
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def normalize_label(value):
    """
    Convert known fake/genuine labels to:
    fake = 1
    genuine = 0

    Return None for labels that are not recognized.
    """
    if pd.isna(value):
        return None

    label = str(value).strip().lower()
    if label.endswith(".0"):
        label = label[:-2]

    fake_labels = {"fake", "cg", "1"}
    genuine_labels = {"truthful", "genuine", "or", "0"}

    if label in fake_labels:
        return 1
    if label in genuine_labels:
        return 0
    return None


def clean_text(value):
    """Clean whitespace while preserving punctuation and stylistic cues."""
    if pd.isna(value):
        return ""
    text = str(value)
    return " ".join(text.split()).strip()


def load_english():
    """Load English CSV and Parquet datasets and standardize to (text, label)."""
    english_folder = RAW_DIR / "English"
    frames = []

    csv_path = english_folder / "fake reviews dataset.csv"
    if csv_path.exists():
        df_csv = pd.read_csv(csv_path).rename(columns={"text_": "text"})
        if {"text", "label"}.issubset(df_csv.columns):
            df_csv = df_csv[["text", "label"]].copy()
            df_csv["text"] = df_csv["text"].apply(clean_text)
            df_csv["label"] = df_csv["label"].apply(normalize_label)
            df_csv = df_csv[(df_csv["text"] != "") & (df_csv["label"].notna())].copy()
            df_csv["label"] = df_csv["label"].astype(int)
            print(f"Loaded {csv_path.name}: {len(df_csv)} reviews")
            frames.append(df_csv)

    parquet_path = english_folder / "train-00000-of-00001.parquet"
    if parquet_path.exists():
        df_pq = pd.read_parquet(parquet_path)
        if {"text", "label"}.issubset(df_pq.columns):
            df_pq = df_pq[["text", "label"]].copy()
            df_pq["text"] = df_pq["text"].apply(clean_text)
            df_pq["label"] = df_pq["label"].apply(normalize_label)
            df_pq = df_pq[(df_pq["text"] != "") & (df_pq["label"].notna())].copy()
            df_pq["label"] = df_pq["label"].astype(int)
            print(f"Loaded {parquet_path.name}: {len(df_pq)} reviews")
            frames.append(df_pq)

    if not frames:
        return pd.DataFrame(columns=["text", "label"])
    return pd.concat(frames, ignore_index=True)


def load_arabic_excel(file_path, workbook_label=None):
    """Load all non-empty sheets from an Arabic Excel workbook."""
    all_sheets = []
    excel_file = pd.ExcelFile(file_path)

    for sheet_name in excel_file.sheet_names:
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        if df.empty:
            continue

        text_column = None
        for possible_column in ["Text", "text", "Review", "review"]:
            if possible_column in df.columns:
                text_column = possible_column
                break

        if text_column is None:
            continue

        if "Class" in df.columns:
            labels = df["Class"].apply(normalize_label)
        elif workbook_label is not None:
            labels = pd.Series([workbook_label] * len(df), index=df.index)
        else:
            continue

        standardized = pd.DataFrame({
            "text": df[text_column].apply(clean_text),
            "label": labels,
        })
        standardized = standardized[
            (standardized["text"] != "") & (standardized["label"].notna())
        ].copy()

        if not standardized.empty:
            standardized["label"] = standardized["label"].astype(int)
            all_sheets.append(standardized)

    if not all_sheets:
        return pd.DataFrame(columns=["text", "label"])
    return pd.concat(all_sheets, ignore_index=True)


def load_arabic():
    """Load all verified Arabic AFRD Excel datasets."""
    arabic_folder = RAW_DIR / "Arabic"
    all_datasets = []

    for filename, wb_label in [
        ("Balanced_Data.xlsx", None),
        ("multi-domain.xlsx", None),
        ("Fake.xlsx", 1),
        ("Truthful.xlsx", 0),
    ]:
        path = arabic_folder / filename
        if path.exists():
            df = load_arabic_excel(path, workbook_label=wb_label)
            if not df.empty:
                all_datasets.append(df)
                print(f"Loaded {filename}: {len(df)} reviews")

    if not all_datasets:
        return pd.DataFrame(columns=["text", "label"])
    return pd.concat(all_datasets, ignore_index=True)


def remove_duplicates(df, language_name):
    """Remove duplicate texts and any texts with conflicting labels."""
    before = len(df)
    label_counts = df.groupby("text")["label"].nunique()
    conflicting_texts = label_counts[label_counts > 1]

    if len(conflicting_texts) > 0:
        print(
            f"Warning: {len(conflicting_texts)} reviews in {language_name} "
            "have conflicting labels. Removing those texts."
        )
        df = df[~df["text"].isin(conflicting_texts.index)].copy()

    df = df.drop_duplicates(subset=["text"]).copy()
    removed = before - len(df)
    print(f"{language_name}: removed {removed} duplicate/conflicting rows")
    return df


def save_dataset(df, output_path, language_name):
    """Save standardized (text, label) dataset and print class distribution."""
    df = remove_duplicates(df, language_name)
    df = df[["text", "label"]].reset_index(drop=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\nSaved {language_name} dataset to: {output_path}")
    print(f"Total reviews: {len(df)}")
    print("Label counts:")
    print(df["label"].value_counts().sort_index().to_string())


def main():
    print("Starting dataset preparation...")
    english_df = load_english()
    arabic_df = load_arabic()

    print("\n" + "=" * 50)
    print("Saving standardized datasets")
    print("=" * 50)

    save_dataset(english_df, PROCESSED_DIR / "english_reviews.csv", "English")
    save_dataset(arabic_df, PROCESSED_DIR / "arabic_reviews.csv", "Arabic")
    print("\nDataset preparation completed!")


if __name__ == "__main__":
    main()
